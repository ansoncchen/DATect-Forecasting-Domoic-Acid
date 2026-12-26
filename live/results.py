"""Public shellfish toxin results, parsed and joined to the committed DA history.

  Washington  WDFW beach pages (sample date and DA, back to 1999)
  Oregon      the Dept. of Agriculture's current sheet, a PDF covering about the last 13 months

A page whose layout changed raises: a wrong number is worse than a late one. Committed rows are
never changed; results dated from ``config.DATASET_END`` are appended (scripts/data/
add_state_results.py moves that date forward with the same functions).

Oregon's sheet differs from the older Oregon files in two ways:

* It prints non-detects as ``<5.5``. The files write theirs as 0, so 0 is their ``value`` here
  too, for the model and for the score.
* Its date is the report's, 1 to 6 days (mostly 1 to 3) after the sampling date in the files.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

import config
from forecasting.measurements import parse_da_values

ROOT = Path(__file__).resolve().parents[1]
WDFW_URL = "https://wdfw.wa.gov/fishing/basics/domoic-acid/{page}"
OREGON_URL = "https://www.oregon.gov/oda/Documents/Publications/FoodSafety/CurrentBiotoxinData.pdf"
# Page -> project beach. "Quinault" in this project is the Quinault Reservation beach, which has
# no page; Mocrocks, just south of it, is a different series.
WDFW_PAGES = {"kalaloch": "Kalaloch", "copalis": "Copalis", "twin-harbors": "Twin Harbors",
              "long-beach": "Long Beach"}
LIVE_START = pd.Timestamp(config.DATASET_END)
MAX_BYTES, TIMEOUT = 5_000_000, 45


def fetch(url: str, path: Path) -> None:
    """One attempt, capped in time and size."""
    request = urllib.request.Request(url, headers={"User-Agent": "datect-updater"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise RuntimeError(f"{url}: over {MAX_BYTES} bytes")
    path.write_bytes(body)


def fetch_all(folder: Path) -> None:
    folder.mkdir(parents=True)
    for page in WDFW_PAGES:
        fetch(WDFW_URL.format(page=page), folder / f"{page}.html")
    fetch(OREGON_URL, folder / "CurrentBiotoxinData.pdf")


# --- Washington -----------------------------------------------------------------------------

def parse_wdfw(html: str) -> pd.DataFrame:
    """(date, raw) for every sample charted on a beach page; same-day samples stay separate."""
    block = re.search(r'data-drupal-selector="drupal-settings-json"[^>]*>(.*?)</script>', html, re.S)
    chart = json.loads(block.group(1)).get("wdfwDataDomoic") if block else None
    if not chart:
        raise ValueError("no wdfwDataDomoic block: the page layout changed")
    dates, values = chart["labelsAll"], chart["dataAll"]
    if dates[0] != "x" or len(dates) != len(values):
        raise ValueError("wdfwDataDomoic is not two parallel columns with a header")
    return pd.DataFrame({"date": pd.to_datetime(dates[1:]), "raw": [str(v).strip() for v in values[1:]]})


# --- Oregon ---------------------------------------------------------------------------------

_DATE = re.compile(r"^\s*(\d{1,2}/\d{1,2}/\d{2})\b(.*)$")
_ROW = re.compile(r"^\s*(?P<place>\S.*?)\s{2,}(?P<zone>[A-L])\s+(?P<species>(?:[A-Z][a-z]+ )*"
                  r"(?:Mussels|Clams|Oysters|Cockles|Scallops))(?P<cells>\s.*)$")


def oregon_site(place: str) -> str | None:
    """The project beach a sheet location belongs to, as the committed files used them.

    From matching the committed 2016-2023 samples to archived sheets by date and value
    (research notes; not repeatable here, those sheets are gone). Seal Rock mussels are in the
    Newport file; Whiskey Run / Face Rock (Bandon) is not in the Coos Bay file.
    """
    p = place.lower()
    if "clatsop" in p or "south jetty columbia" in p:
        return "Clatsop Beach"
    if any(k in p for k in ("arcadia", "ecola", "cannon", "indian beach")):
        return "Cannon Beach"
    if p.startswith(("newport", "seal rock")):
        return "Newport"
    if "coos" in p or "bastendorf" in p:
        return "Coos Bay"
    return "Gold Beach" if "gold beach" in p else None


def parse_oregon(text: str) -> pd.DataFrame:
    """Rows of a ``pdftotext -layout`` sheet: report date, place, species, PST and DA as printed.

    A date is printed on the first row of its block. A row after a blank line without its own date
    has no known date, and a row that does not parse is a layout change: both raise.
    """
    rows, date, blank, da_end = [], None, False, None
    for line in text.split("\n"):
        new_page, line = "\f" in line, line.replace("\f", "")
        if not line.strip():
            blank = blank or not new_page
            continue
        if "Food Safety Program" in line:
            blank = False
            continue
        dated = _DATE.match(line)
        if dated:
            date = pd.to_datetime(dated.group(1), format="%m/%d/%y")
            line = " " * dated.start(2) + dated.group(2)
        row = _ROW.match(line)
        if row:
            if date is None or (blank and not dated and not new_page):
                raise ValueError(f"row without a date: {line.strip()}")
            cells = [(m.group(), row.start("cells") + m.end()) for m in re.finditer(r"\S+", row["cells"])]
            if len(cells) == 2:
                (pst, _), (da, da_end) = cells
            elif len(cells) == 1 and da_end is not None:  # one blank cell: tell the columns apart
                pst, da = (None, cells[0][0]) if abs(cells[0][1] - da_end) <= 4 else (cells[0][0], None)
            else:
                raise ValueError(f"unexpected cells: {line.strip()}")
            rows.append({"date": date, "place": re.sub(r"\s+", " ", row["place"]),
                         "species": row["species"], "pst": pst, "raw": da})
        elif dated or (date is not None and re.search(r"Mussels|Clams|Oysters", line)):
            raise ValueError(f"unparsed row: {line.strip()}")
        blank = False
    return pd.DataFrame(rows)


def oregon_text(folder: Path) -> str:
    pdf = folder / "CurrentBiotoxinData.pdf"
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout


# --- Collect, extend ------------------------------------------------------------------------

def values(rows: pd.DataFrame) -> pd.Series:
    """DA in ug/g from the printed results; NaN where no DA test was reported ("-", "TBD")."""
    raw = rows["raw"].str.replace(r"\.$", "", regex=True)  # "12." is printed for 12
    out = parse_da_values(raw)
    odd = out.isna() & ~rows["raw"].isin(["-", "--", "TBD", ""]) & rows["raw"].notna()
    if odd.any():
        raise ValueError(f"unknown DA values: {sorted(rows.loc[odd, 'raw'].unique())}")
    return out.mask((rows["source"] == "ODA") & raw.str.startswith("<", na=False), 0.0)


def collect(wdfw_dir: Path, oregon_dir: Path) -> pd.DataFrame:
    """Every sample on the pages. ``value`` is NaN where no DA test was reported ("-", "TBD")."""
    parts = []
    for page, site in WDFW_PAGES.items():
        d = parse_wdfw((wdfw_dir / f"{page}.html").read_text(errors="replace"))
        parts.append(d.assign(source="WDFW", place=page, site=site, species="Razor Clams"))
    d = parse_oregon(oregon_text(oregon_dir))
    parts.append(d.assign(source="ODA", site=d["place"].map(oregon_site)))
    x = pd.concat(parts, ignore_index=True)
    x["value"] = values(x)
    return x[["source", "site", "place", "species", "date", "raw", "value"]]


def write_extended_csvs(samples: pd.DataFrame, folder: Path, oregon_nd: str = "zero") -> dict[str, str]:
    """Copy the committed files byte for byte and append the live rows in each file's own columns.
    Returns a mapping to use as ``config.ORIGINAL_DA_FILES``."""
    folder.mkdir(parents=True, exist_ok=True)
    live = samples[samples["site"].notna() & samples["value"].notna() & (samples["date"] >= LIVE_START)]
    files = {}
    for key, committed in config.ORIGINAL_DA_FILES.items():
        body = (ROOT / committed).read_bytes().decode("utf-8")
        eol = "\r\n" if "\r\n" in body else "\n"
        added = []
        site = key.replace("-", " ").title()
        for r in live[live["site"] == site].sort_values("date", kind="stable").itertuples():
            raw = r.raw.rstrip(".")
            if r.source == "ODA":
                raw = "0" if oregon_nd == "zero" and raw.startswith("<") else raw
                added.append(f"{r.date:%B},{r.date.day},{r.date.year},{raw}")
            else:
                added.append(f"{r.date.month}/{r.date.day}/{r.date.year},{raw}")
        if added:
            body += ("" if body.endswith("\n") else eol) + eol.join(added) + eol
        path = folder / Path(committed).name
        path.write_bytes(body.encode("utf-8"))
        files[key] = str(path)
    return files


def weekly_da(files: dict[str, str], weeks: pd.DataFrame) -> pd.Series:
    """The dataset build's own weekly maximum and decay fill on ``weeks`` (columns Date, Site)."""
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    import dataset_creation as build

    no_pn = pd.DataFrame({"Year-Week": pd.Series(dtype=str), "Site": pd.Series(dtype=str),
                          "PN_Levels": pd.Series(dtype=float)})
    parquets = build.convert_files_to_parquet(files)
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the build prints its progress
            da = build.compile_da_pn(weeks, build.process_da(parquets), no_pn)
    finally:
        for path in parquets.values():
            Path(path).unlink(missing_ok=True)
    da = da.set_index(["Date", "Site"])["DA_Levels"]
    return da.reindex(pd.MultiIndex.from_frame(weeks[["Date", "Site"]]))


def extend_weekly_table(samples: pd.DataFrame, files: dict[str, str], today: pd.Timestamp,
                        refill: bool = False) -> pd.DataFrame:
    """The committed weekly table plus one row per week up to ``today``, for the beaches it still
    covers at its end and any with a newer sample. Only ``da`` is filled in the new rows.

    ``da`` is recomputed for all weeks and must equal the committed column on every committed row.
    ``refill`` (moving the committed end) allows changes from ``LIVE_START`` on, where decay fill
    gives way to samples, and adds no rows for a beach without new ones.
    """
    old = pd.read_parquet(ROOT / config.FINAL_OUTPUT_PATH)
    old_dates = pd.to_datetime(old["date"], format="%m/%d/%Y")
    live = samples[samples["site"].notna() & samples["value"].notna() & (samples["date"] >= LIVE_START)]
    at_end = set() if refill else set(old.loc[old_dates == old_dates.max(), "site"])
    sites = sorted({*at_end, *live["site"]})
    weeks = pd.date_range(old_dates.max() + pd.Timedelta(days=7), today, freq="7D")
    new = pd.DataFrame([(w, s) for s in sites for w in weeks], columns=["Date", "Site"])
    da = weekly_da(files, pd.concat([pd.DataFrame({"Date": old_dates, "Site": old["site"]}), new],
                                    ignore_index=True)).to_numpy()
    same = da[:len(old)] == old["da"].to_numpy()
    if refill:
        same |= (old_dates + pd.Timedelta(days=6) >= LIVE_START).to_numpy()
        old["da"] = da[:len(old)]
    if not same.all():
        raise AssertionError("the rebuilt da column differs from the committed one")
    added = new.rename(columns={"Date": "date", "Site": "site"}).assign(da=da[len(old):])
    for column in ("lat", "lon"):
        added[column] = added["site"].map(old.groupby("site")[column].first())
    added["date"] = added["date"].dt.strftime("%m/%d/%Y")
    out = pd.concat([old, added.reindex(columns=old.columns)], ignore_index=True)
    return out.astype({c: t for c, t in old.dtypes.items() if t.kind == "f"})
