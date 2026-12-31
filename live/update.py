"""One daily update: collect new lab results, save today's forecasts, score the earlier ones.

    python -m live.update --state DIR                       # fetch, then update DIR
    python -m live.update --state DIR --pages DIR --today YYYY-MM-DD   # saved pages, for tests

DIR is a checkout of the ``live-data`` branch and holds everything the site shows:

  samples.csv     every result seen, with the day it was first seen (append-only in effect:
                  Oregon's sheet drops results after about 13 months, this file keeps them)
  forecasts.csv   one row per beach and day, written before the measurement it predicts exists
  latest.json     what the "This week" page shows
  weeks.json      the Past weeks after the committed dataset ends: results, and a forecast per
                  Monday and per result, each made from results up to a week before it

A forecast is issued every day for the day a week later, so a sample taken on day D is scored
against the forecast issued on D - 7, as in the retrospective evaluation. It is a harder test than
that evaluation: results appear days after sampling, and only what was posted counts as known.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
from backend.band import forecast_band
from backend.records import clean_for_json, encode
from forecasting.metrics import alert_parts, exceeds
from forecasting.raw_data_forecaster import load_raw_da_measurements
from forecasting.raw_forecast_engine import RawForecastEngine
from live import results

HORIZON = pd.Timedelta(days=config.FORECAST_HORIZON_DAYS)
SHEET_SPAN = pd.Timedelta(days=460)  # Oregon's sheet covers about 13 months
JOBS = 4  # GitHub's runners have four cores; results do not depend on it
MAX_LOST = 2  # rows an agency may withdraw from a page at once; more looks like a broken page
README = """# DATect live data

Written once a day by `.github/workflows/live-update.yml`; do not edit by hand.

- `samples.csv`: public lab results from the Washington Department of Fish and Wildlife (WDFW,
  https://wdfw.wa.gov/fishing/basics/domoic-acid) and the Oregon Department of Agriculture (ODA,
  https://www.oregon.gov/oda/food-safety/shellfish/pages/shellfish-closures.aspx)
- `forecasts.csv`: DATect's forecasts, saved before the results they are scored against
- `latest.json`, `weeks.json`: what the site shows

For information only, not for commercial use, and not safety advice: check the official closures
before harvesting. For the Washington results:

> This is a reproduction of a Washington Department of Fish and Wildlife document and is not the
> official document or regulations of the Washington Department of Fish and Wildlife. The accuracy
> of the reproduction cannot be guaranteed by WDFW.
"""
SAMPLE_COLUMNS = ["source", "site", "place", "species", "date", "raw", "value"]
SAMPLE_ORDER = ["source", "place", "date", "species", "raw"]
FORECAST_COLUMNS = ["issued", "target", "site", "forecast", "lo", "hi", "score", "alert", "level",
                    "last_value", "last_date", "commit"]


def plausible(fetched: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """The rows without those a mistyped date puts in the future or, on Oregon's 13-month sheet,
    years back. They are reported and left out until the agency corrects them."""
    wrong = (fetched["date"] > today) | ((fetched["source"] == "ODA") & (fetched["date"] < today - SHEET_SPAN))
    if wrong.any():
        dates = ", ".join(sorted(fetched.loc[wrong, "date"].dt.strftime("%Y-%m-%d").unique()))
        print(f"::warning::left out {int(wrong.sum())} results with an impossible date: {dates}")
    return fetched[~wrong]


def merge_samples(saved: pd.DataFrame | None, fetched: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """The pages' rows, plus saved Oregon rows the sheet no longer reaches back to.

    Within the dates a page covers the page wins, so an agency's correction is taken over. Its
    oldest date may be cut off part-way: with fewer rows than saved, the saved ones win there.
    A result already seen keeps its ``first_seen``. A page (each Washington beach, or Oregon's sheet) that lost results raises.
    """
    if saved is None or saved.empty:
        return fetched.assign(first_seen=pd.NaT).sort_values(SAMPLE_ORDER, kind="stable")
    page = lambda d: d["source"].where(d["source"] == "ODA", d["place"])  # noqa: E731
    parts = []
    for name in sorted({*page(saved), *page(fetched)}):
        old, new = saved[page(saved) == name], fetched[page(fetched) == name]
        start = new["date"].min()
        expected = old[old["date"] > start]
        lost = len(expected) - int((new["date"] > start).sum())
        if new.empty or lost > MAX_LOST or (lost > 0 and new["date"].max() < old["date"].max()):
            raise ValueError(f"{name}: the page has fewer results than before "
                             f"({len(new)} rows to {new['date'].max()}, saved to {old['date'].max()})")
        cut = (old["date"] == start).sum() > (new["date"] == start).sum()
        parts += [old[(old["date"] < start) | (cut & (old["date"] == start))],
                  new[(new["date"] > start) | (not cut)].assign(first_seen=today)]
    merged = pd.concat([p.astype({"first_seen": "datetime64[ns]"}) for p in parts if len(p)], ignore_index=True)
    # Same-day duplicates are real, so number them before matching rows to the saved ones
    key = ["source", "place", "species", "date", "raw"]
    numbered = lambda d: d.assign(n=d.groupby(key, dropna=False).cumcount())  # noqa: E731
    seen = numbered(saved).assign(known=True)[[*key, "n", "known", "first_seen"]]
    out = numbered(merged).merge(seen, on=[*key, "n"], how="left", suffixes=("", "_saved"))
    known = out["known"].eq(True)
    out["first_seen"] = out["first_seen"].where(~known, out["first_seen_saved"])
    return out[[*SAMPLE_COLUMNS, "first_seen"]].sort_values(SAMPLE_ORDER, kind="stable")


def warn_old_results(samples: pd.DataFrame) -> None:
    """Committed rows never change, so say in the job's log when a page now shows an older
    result differently, or one the files lack."""
    old = samples[samples["site"].notna() & samples["value"].notna()
                  & (samples["date"] >= "2023-12-01") & (samples["date"] < results.LIVE_START)]
    page = old.groupby(["site", "date"])["value"].max()
    committed = load_raw_da_measurements().set_index(["site", "date"])["da_raw"].reindex(page.index)
    changed = [f"{site} {date:%Y-%m-%d}" for site, date in page.index[page != committed]]
    if changed:
        print(f"::warning::results before {config.DATASET_END} differ from the committed files: {', '.join(changed)}")


def live_engine(samples: pd.DataFrame, today: pd.Timestamp, folder: Path) -> RawForecastEngine:
    """The served engine reading the committed history plus these results."""
    files = results.write_extended_csvs(samples, folder / "da-input")
    table = folder / "final_output.parquet"
    results.extend_weekly_table(samples, files, today).to_parquet(table, index=False)
    committed, config.ORIGINAL_DA_FILES = config.ORIGINAL_DA_FILES, files
    try:
        engine = RawForecastEngine(data_file=str(table))
        engine._load_feature_frame()
    finally:
        config.ORIGINAL_DA_FILES = committed
    return engine


def recent_enough(engine: RawForecastEngine, site: str, anchor: pd.Timestamp) -> bool:
    known = engine._observations_up_to(site, anchor)
    return not known.empty and (anchor - known["date"].iloc[-1]).days <= config.MAX_RESULT_AGE_DAYS


def past_weeks(engine: RawForecastEngine, samples: pd.DataFrame, today: pd.Timestamp) -> dict:
    """The weeks from the end of the committed dataset to this one, as the precomputed store and
    the evaluation hold the earlier ones. Recomputed daily, so late results are taken in; the
    forecasts that were really issued, and their score, are in forecasts.csv."""
    # shortcut: refits every week since DATASET_END daily; move DATASET_END (add_state_results.py)
    # about once a year, before this nears the job's 20-minute limit
    day = lambda d: pd.Timestamp(d).date().isoformat()  # noqa: E731
    new = samples[samples["site"].notna() & samples["value"].notna() & (samples["date"] >= results.LIVE_START)]
    daily = new.groupby(["site", "date"])["value"].max().reset_index()
    weeks = pd.date_range(results.LIVE_START, today, freq="7D")
    pairs = [(week, site) for week in weeks for site in config.SITES if recent_enough(engine, site, week - HORIZON)]
    points = [{"date": r.date, "site": r.site, "da_raw": r.value} for r in daily.itertuples()]
    run = Parallel(n_jobs=JOBS)
    made = run(delayed(engine.generate_single_forecast)(*pair, "regression", "ensemble") for pair in pairs)
    forecasts = [{"site": site, "date": day(week), "result": encode(result)}
                 for (week, site), result in zip(pairs, made)]
    history = []
    for r, out in zip(daily.itertuples(), run(delayed(engine._point_forecast)(p, engine._feature_frame_cache) for p in points)):
        band = forecast_band(out["predicted_da_rf"], out["anchor_date"]) or {}
        history.append({"date": day(r.date), "anchor_date": day(out["anchor_date"]), "site": r.site,
                        "actual_da": r.value, "predicted_da": out["predicted_da_rf"],
                        "naive_prediction": out["naive_prediction"], "spike_probability": out["spike_probability"],
                        "spike_alert": bool(out["spike_alert"]), "band_lo": band.get("lo"),
                        "band_hi": band.get("hi"), "p_exceed": band.get("p_exceed")})
    return {"dataset_end": config.DATASET_END, "latest_week": day(weeks[-1]), "forecasts": forecasts,
            "history": clean_for_json(history),
            "results": [{"site": r.site, "date": day(r.date), "value": r.value} for r in daily.itertuples()]}


def issue(engine: RawForecastEngine, today: pd.Timestamp, commit: str) -> pd.DataFrame:
    """Today's forecast for every beach with a recent enough result."""
    rows = []
    for site in config.SITES:
        if not recent_enough(engine, site, today):
            continue
        known = engine._observations_up_to(site, today)
        out = engine._point_forecast({"date": today + HORIZON, "site": site, "da_raw": np.nan},
                                     engine._feature_frame_cache)
        if out is None:
            raise RuntimeError(f"no forecast for {site} although it has a result from {known['date'].iloc[-1]:%Y-%m-%d}")
        value, last = out["predicted_da_rf"], float(known["da_raw"].iloc[-1])
        alert = alert_parts(out["spike_probability"], value, last,
                            prob_cutoff=config.SPIKE_ALERT_PROB_THRESHOLD,
                            regression_cutoff=config.SPIKE_REGRESSION_ALERT_THRESHOLD,
                            warning_cutoff=config.ALERT_WARNING_PROB_CUTOFF, threshold=config.SPIKE_THRESHOLD)
        band = forecast_band(value, today) or {"lo": np.nan, "hi": np.nan}
        rows.append({"issued": today, "target": today + HORIZON, "site": site, "forecast": value,
                     "lo": band["lo"], "hi": band["hi"], "score": out["spike_probability"],
                     "alert": alert["alert"], "level": alert["level"], "last_value": last,
                     "last_date": known["date"].iloc[-1], "commit": commit})
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def scored(forecasts: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Each sample with the forecast issued a week before it. Only forecasts saved before the result
    was first seen count, which rules out any added afterwards."""
    s = samples[samples["site"].notna() & samples["value"].notna() & samples["first_seen"].notna()]
    s = s.groupby(["site", "date"]).agg(actual=("value", "max"), first_seen=("first_seen", "min")).reset_index()
    both = forecasts.merge(s, left_on=["site", "target"], right_on=["site", "date"])
    return both[both["issued"] < both["first_seen"]].drop(columns="date")


def summary(done: pd.DataFrame) -> dict:
    """The live score against repeating the last result."""
    if done.empty:
        return {"n": 0}
    below = ~exceeds(done["last_value"], config.SPIKE_THRESHOLD)
    high, alert = exceeds(done["actual"], config.SPIKE_THRESHOLD), done["alert"].astype(bool)
    return {"n": len(done), "mae": float((done["forecast"] - done["actual"]).abs().mean()),
            "mae_last_value": float((done["last_value"] - done["actual"]).abs().mean()),
            "rises": int((below & high).sum()), "rises_caught": int((below & high & alert).sum()),
            "alarms": int((below & alert).sum()), "alarms_followed": int((below & high & alert).sum())}


def latest(samples: pd.DataFrame, forecasts: pd.DataFrame, today: pd.Timestamp) -> dict:
    day = lambda d: pd.Timestamp(d).date().isoformat()  # noqa: E731
    known = samples[samples["value"].notna() & samples["site"].notna()]
    # Shown as printed: Oregon's "<5.5" is a non-detect, not a zero
    daily = known.sort_values("value").groupby(["site", "date"]).last().reset_index()
    sites = []
    for site in sorted(config.SITES, key=lambda s: -config.SITES[s][0]):
        recent = daily[daily["site"] == site].sort_values("date").tail(6)
        now = forecasts[(forecasts["site"] == site) & (forecasts["issued"] == today)]
        row = None if now.empty else now.iloc[0]
        sites.append({
            "site": site,
            "results": [{"date": day(r.date), "value": float(r.value), "printed": str(r.raw).rstrip("."),
                         "species": r.species}
                        for r in recent.itertuples()],
            "forecast": None if row is None else {
                "value": float(row["forecast"]),
                "band": None if pd.isna(row["lo"]) else {"lo": float(row["lo"]), "hi": float(row["hi"])},
                "score": None if pd.isna(row["score"]) else float(row["score"]), "alert": bool(row["alert"]),
                "level": row["level"] if isinstance(row["level"], str) else None},
        })
    return {"issued": day(today), "target": day(today + HORIZON), "newest_result": day(known["date"].max()),
            "max_result_age_days": config.MAX_RESULT_AGE_DAYS, "sites": sites,
            "score": {**summary(scored(forecasts, samples)), "since": day(forecasts["issued"].min())}}


def update(state: Path, pages: Path, today: pd.Timestamp, commit: str) -> dict:
    """Everything after the download. Nothing is written unless every step worked."""
    samples_path, forecasts_path = state / "samples.csv", state / "forecasts.csv"
    saved = (pd.read_csv(samples_path, parse_dates=["date", "first_seen"], dtype={"raw": str},
                        float_precision="round_trip") if samples_path.exists() else None)
    samples = merge_samples(saved, plausible(results.collect(pages, pages), today), today)
    warn_old_results(samples)
    earlier = (pd.read_csv(forecasts_path, parse_dates=["issued", "target", "last_date"],
                           float_precision="round_trip")
               if forecasts_path.exists() else pd.DataFrame(columns=FORECAST_COLUMNS))
    with tempfile.TemporaryDirectory() as tmp:
        engine = live_engine(samples, today, Path(tmp))
        if (earlier["issued"] == today).any():
            new, forecasts = None, earlier  # a second run the same day never replaces what was issued
        else:
            new = issue(engine, today, commit)
            forecasts = new if earlier.empty else pd.concat([earlier, new], ignore_index=True)
        weeks = past_weeks(engine, samples, today)
    out = latest(samples, forecasts, today)
    state.mkdir(parents=True, exist_ok=True)
    samples.to_csv(samples_path, index=False)
    if new is not None:  # append: the rows already issued are never rewritten
        new.to_csv(forecasts_path, index=False, mode="a", header=not forecasts_path.exists())
    (state / "README.md").write_text(README)
    (state / "latest.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    (state / "weeks.json").write_text(json.dumps(weeks, allow_nan=False) + "\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--pages", type=Path, help="use these saved pages instead of downloading")
    p.add_argument("--today", type=pd.Timestamp, default=pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize())
    a = p.parse_args()
    state = a.state.resolve()
    pages = a.pages.resolve() if a.pages else None
    os.chdir(results.ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        if pages is None:
            pages = Path(tmp) / "pages"
            results.fetch_all(pages)
        out = update(state, pages, a.today, os.environ.get("GITHUB_SHA", "local"))
    print(json.dumps({k: v for k, v in out.items() if k != "sites"}))
    for s in out["sites"]:
        f, r = s["forecast"], s["results"][-1:] or [{"date": "-", "printed": "-"}]
        print(f"{s['site']:14s} last {r[0]['printed']:>5s} on {r[0]['date']}  next week "
              + (f"{f['value']:6.1f}  {f['level'] or 'already at or above 20'}" if f else "no recent result"))


if __name__ == "__main__":
    main()
