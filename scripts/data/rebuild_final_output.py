#!/usr/bin/env python3
"""Rebuild data/processed/final_output.parquet offline, without downloading anything.

The environmental columns came from NOAA ERDDAP and similar servers and are frozen (climate
indices, streamflow, BEUTI, the 7 satellite columns): this script copies them as they are and
recomputes only the columns derived from files in this repo:

  da, pn   weekly toxin and Pseudo-nitzschia from data/raw/{da,pn}-input
           (dataset_creation.py: weekly maximum, then the decay fill)
  oad_*    OAD features from data/processed/oad_scores.parquet and
           oad_cloud_fractions.parquet (oad_features.py)

Run it after changing measurement parsing, the decay fill, or the OAD inputs.
Recompute only what changed: OAD features use np.polyfit, whose last bits vary
across machines (~1e-15), so rebuilding them without reason adds noise.

Usage:
    python scripts/data/rebuild_final_output.py --recompute measurements  # da, pn
    python scripts/data/rebuild_final_output.py --recompute oad           # oad_*
    python scripts/data/rebuild_final_output.py --recompute all --check   # compare only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from dataset_creation import compile_da_pn, process_da, process_pn  # noqa: E402
from oad_features import OAD_FEATURES_ALL, add_oad_features  # noqa: E402

FROZEN_AFTER = pd.Timestamp(config.END_DATE)
OAD_INPUTS = [ROOT / "data/processed/oad_scores.parquet", ROOT / "data/processed/oad_cloud_fractions.parquet"]


def rebuild(existing: pd.DataFrame, recompute: str) -> pd.DataFrame:
    oad_cols = [c for c in OAD_FEATURES_ALL if c in existing.columns]
    redo_measurements = recompute in ("measurements", "all")
    redo_oad = recompute in ("oad", "all")
    drop = (["da", "pn"] if redo_measurements else []) + (oad_cols if redo_oad else [])
    data = existing.drop(columns=drop).rename(columns={"date": "Date", "site": "Site"})
    data["Date"] = pd.to_datetime(data["Date"], format="%m/%d/%Y")
    order = data[["Date", "Site"]].copy()

    if redo_measurements:
        da, pn = (process({name: str(ROOT / path) for name, path in files.items()})
                  for process, files in ((process_da, config.ORIGINAL_DA_FILES), (process_pn, config.ORIGINAL_PN_FILES)))
        data = compile_da_pn(data, da, pn)
        # No cell counts after 2023: leave them empty, not decayed to zero
        data.loc[data["Date"] > FROZEN_AFTER, "PN_Levels"] = np.nan

    if redo_oad and oad_cols:
        missing = [str(p) for p in OAD_INPUTS if not p.exists()]
        if missing:
            raise FileNotFoundError(f"OAD inputs missing: {missing}")
        scores, clouds = map(str, OAD_INPUTS)
        data = add_oad_features(data, scores, cloud_parquet_path=clouds)
        # The scores run into 2024, but the ocean columns are empty after 2023
        data.loc[data["Date"] > FROZEN_AFTER, oad_cols] = np.nan

    data = data.rename(columns={"Date": "date", "Site": "site", "DA_Levels": "da", "PN_Levels": "pn"})
    # Same row order, column order, dtypes and date format as the existing file
    order = pd.MultiIndex.from_frame(order.rename(columns={"Date": "date", "Site": "site"}))
    data = data.set_index(["date", "site"]).reindex(order).reset_index()
    data["date"] = data["date"].dt.strftime("%m/%d/%Y")
    return data[existing.columns].astype(existing.dtypes.to_dict())


def describe_changes(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    lines = []
    for col in old.columns:
        a, b = old[col], new[col]
        if a.dtype.kind in "fc":
            changed = ~((a == b) | (a.isna() & b.isna()))
            if changed.any():
                diff = (a - b).abs()
                lines.append(f"  {col:32s} {int(changed.sum()):6d} rows changed  max |diff| {np.nanmax(diff[changed]):.6g}")
        elif not a.equals(b):
            lines.append(f"  {col:32s} {int((a != b).sum()):6d} rows changed")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recompute", choices=["measurements", "oad", "all"], required=True,
                        help="Which derived columns to rebuild (everything else is kept as-is)")
    parser.add_argument("--check", action="store_true",
                        help="Compare the rebuild with the existing file; do not write")
    parser.add_argument("--output", default=None,
                        help="Write here instead of overwriting config.FINAL_OUTPUT_PATH")
    args = parser.parse_args()

    path = ROOT / config.FINAL_OUTPUT_PATH
    existing = pd.read_parquet(path)
    rebuilt = rebuild(existing, args.recompute)

    changes = describe_changes(existing, rebuilt)
    print(f"\n{path}: {len(existing)} rows x {len(existing.columns)} columns")
    print("\n".join(changes) if changes else "  rebuild is identical to the existing file")

    if args.check:
        return 1 if changes else 0
    out = Path(args.output) if args.output else path
    rebuilt.to_parquet(out, index=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
