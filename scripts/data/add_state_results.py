#!/usr/bin/env python3
"""Move the end of the committed dataset forward with the states' public results. Offline.

    python scripts/data/add_state_results.py --until 2026-11-30 --samples samples.csv \\
        [--oregon-archive DIR]

``samples.csv`` is the daily update's file (branch ``live-data``). ``--oregon-archive`` adds older
copies of Oregon's sheet, ``<YYYYMMDDhhmmss>.txt`` from ``pdftotext -layout``: the sheet covers
about 13 months, and copies the Internet Archive kept fill December 2023 to November 2025, before
the daily update existed.

It appends to data/raw/da-input (columns and formats of each file), recomputes ``da`` and adds
the new weekly rows in final_output.parquet, and records every row it used, with its source, in
data/raw/state-results/. Set ``config.DATASET_END`` to ``--until`` in the same commit, then
rebuild the store and re-run the evaluations.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from live import results  # noqa: E402

# The committed files end with these batches: WDFW by sampling date, Oregon by the sheet's
# report date (its 1 December 2023 batch was sampled on 26-28 November and is in the files)
RECORDS = "data/raw/state-results"
FILES_END = {"WDFW": pd.Timestamp("2023-11-30"), "ODA": pd.Timestamp("2023-12-01")}


def tidy(text: str) -> str:
    """Older sheets' cells that hold words, in the form ``results.parse_oregon`` reads.
    Every replacement keeps the column positions."""
    dash = lambda m: "-".ljust(len(m.group()))  # noqa: E731
    text = re.sub(r"^\s*Lost\s*\n", "", text, flags=re.M)  # second line of "Samples Lost"
    text = re.sub(r"Not Run|\b(Samples?|Next|Last)\b(?=\s*$|\s+\S+\s*$)", dash, text, flags=re.M)
    text = re.sub(r"([<>])\s+(?=\d)", r" \1", text)
    return re.sub(r"\b(oysters|mussels|cockles|clams)\b", lambda m: m.group().title(), text)


def archived_oregon(folder: Path) -> pd.DataFrame:
    """One row per result over all archived sheets; the newest sheet that covers a date wins."""
    sheets = []
    for path in sorted(folder.glob("*.txt")):
        rows, saved = results.parse_oregon(tidy(path.read_text())), pd.Timestamp(path.stem[:8])
        # A sheet cannot hold a later result than the day it was saved: a mistyped year
        # (15 March 2024 is printed as 2025 on three sheets and corrected on the next)
        rows.loc[rows["date"] > saved, "date"] -= pd.DateOffset(years=1)
        sheets.append(rows.assign(copy=path.stem))
    rows = pd.concat(sheets, ignore_index=True)
    return rows[rows["copy"] == rows.groupby("date")["copy"].transform("max")]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--until", type=pd.Timestamp, required=True, help="a Monday; the first day not added")
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--oregon-archive", type=Path)
    a = p.parse_args()
    if a.until.weekday() != 0:
        p.error("--until must be a Monday: weekly rows start on Mondays")
    a.samples = a.samples.resolve()

    rows = pd.read_csv(a.samples, parse_dates=["date"], dtype={"raw": str}, keep_default_na=False)
    rows = rows.assign(copy="live-data")[["source", "place", "species", "date", "raw", "copy"]]
    if a.oregon_archive:
        old = archived_oregon(a.oregon_archive).assign(source="ODA")
        rows = pd.concat([rows, old[old["date"] < rows.loc[rows["source"] == "ODA", "date"].min()][rows.columns]])
    rows["site"] = [results.WDFW_PAGES[r.place] if r.source == "WDFW" else results.oregon_site(r.place)
                    for r in rows.itertuples()]
    rows["value"] = results.values(rows)
    # What the committed files already hold: the first extension, or everything before DATASET_END
    first = not (ROOT / RECORDS).exists()
    held = rows["source"].map(FILES_END) if first else pd.Timestamp(config.DATASET_END) - pd.Timedelta(days=1)
    rows = rows[(rows["date"] > held) & (rows["date"] < a.until) & rows["site"].notna() & rows["value"].notna()]
    rows = rows.sort_values(["site", "date", "species", "raw"], kind="stable")

    results.LIVE_START = rows["date"].min()
    with tempfile.TemporaryDirectory() as tmp:
        files = results.write_extended_csvs(rows, Path(tmp))
        table = results.extend_weekly_table(rows, files, a.until - pd.Timedelta(days=7), refill=True)
        for key, path in files.items():
            (ROOT / config.ORIGINAL_DA_FILES[key]).write_bytes(Path(path).read_bytes())
    table.to_parquet(ROOT / config.FINAL_OUTPUT_PATH, index=False)
    record = ROOT / RECORDS / f"{rows['date'].min():%Y-%m}_{rows['date'].max():%Y-%m}.csv"
    record.parent.mkdir(exist_ok=True)
    rows[["source", "site", "place", "species", "date", "raw", "copy"]].to_csv(record, index=False)
    print(rows.groupby("site")["date"].agg(["size", "nunique", "min", "max"]))
    print(f"{len(table)} weekly rows to {a.until - pd.Timedelta(days=7):%Y-%m-%d}; wrote {record.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
