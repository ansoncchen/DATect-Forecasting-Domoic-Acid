#!/usr/bin/env python3
"""Move the end of the committed dataset forward with the states' public results. Offline.

    python scripts/data/add_state_results.py --until 2027-11-29 --samples samples.csv

``samples.csv`` is the daily update's file (branch ``live-data``). Every result before ``--until``
that is not yet in data/raw/state-results/ is added, also one published late for an earlier date:
the daily update ignores a result dated before ``config.DATASET_END`` until this script is run.

It appends to data/raw/da-input (columns and formats of each file), recomputes ``da`` and adds
the new weekly rows in final_output.parquet, and records every row it used, with its source, in
data/raw/state-results/. Set ``config.DATASET_END`` to ``--until`` in the same commit, then
rebuild the store and re-run the evaluations.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from live import results  # noqa: E402

RECORDS = "data/raw/state-results"
# The original files end here; every later row in them came through this script
FILES_END = pd.Timestamp("2023-12-01")
KEY = ["source", "place", "species", "date", "raw"]


def read_samples(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], dtype={"raw": str}, keep_default_na=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--until", type=pd.Timestamp, required=True, help="a Monday; the first day not added")
    p.add_argument("--samples", type=Path, required=True)
    a = p.parse_args()
    if a.until.weekday() != 0 or a.until <= pd.Timestamp(config.DATASET_END):
        p.error("--until must be a Monday (weekly rows start on Mondays) after config.DATASET_END")

    rows = read_samples(a.samples).assign(copy="live-data")[[*KEY, "copy"]]
    rows["site"] = [results.WDFW_PAGES[r.place] if r.source == "WDFW" else results.oregon_site(r.place)
                    for r in rows.itertuples()]
    rows["value"] = results.values(rows)
    recorded = pd.concat(map(read_samples, sorted((ROOT / RECORDS).glob("*.csv"))))
    known = pd.MultiIndex.from_frame(rows[KEY]).isin(pd.MultiIndex.from_frame(recorded[KEY]))
    rows = rows[~known & (rows["date"] > FILES_END) & (rows["date"] < a.until)
                & rows["site"].notna() & rows["value"].notna()]
    if rows.empty:
        print("no new results")
        return 0
    rows = rows.sort_values(["site", "date", "species", "raw"], kind="stable")

    results.LIVE_START = rows["date"].min()
    with tempfile.TemporaryDirectory() as tmp:
        files = results.write_extended_csvs(rows, Path(tmp))
        table = results.extend_weekly_table(rows, files, a.until - pd.Timedelta(days=7), refill=True)
        for key, path in files.items():
            (ROOT / config.ORIGINAL_DA_FILES[key]).write_bytes(Path(path).read_bytes())
    table.to_parquet(ROOT / config.FINAL_OUTPUT_PATH, index=False)
    record = ROOT / RECORDS / f"{rows['date'].min():%Y-%m}_{rows['date'].max():%Y-%m}.csv"
    rows[["source", "site", "place", "species", "date", "raw", "copy"]].to_csv(
        record, mode="a", header=not record.exists(), index=False)
    print(rows.groupby("site")["date"].agg(["size", "nunique", "min", "max"]))
    print(f"{len(table)} weekly rows to {a.until - pd.Timedelta(days=7):%Y-%m-%d}; wrote {record.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
