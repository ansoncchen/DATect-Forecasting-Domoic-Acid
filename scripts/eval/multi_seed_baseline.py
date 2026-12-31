#!/usr/bin/env python3
"""
One seed of the 5-seed check on the headline metrics: a retrospective over 20% of all real DA,
saved to <out-dir>/baseline_seed<seed>_predictions.parquet. golden_baseline.sbatch runs seeds
42-46; seed_stability_table.py tabulates them.

Usage:
  python scripts/eval/multi_seed_baseline.py --seed 42 --out-dir golden_multi_seed
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from _subprocess import run_python

from _repo import ensure_repo_root

ensure_repo_root()


SUBPROCESS_SCRIPT = '''
import warnings; warnings.filterwarnings("ignore")
import os, sys
import pandas as pd

import config
seed = int(os.environ["BOOTSTRAP_SEED"])
config.RANDOM_SEED = seed

from forecasting.raw_forecast_engine import RawForecastEngine
engine = RawForecastEngine()
results_df = engine.run_retrospective_evaluation(
    task="regression", model_type="ensemble",
)
if results_df is None or results_df.empty:
    print("ERROR: no results")
    sys.exit(1)
results_df.to_parquet(os.environ["OUT_PATH"], index=False)
print(f"saved {len(results_df)} rows to {os.environ['OUT_PATH']}")
'''


def run_one_seed(seed: int, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"baseline_seed{seed}_predictions.parquet"
    if out_path.exists():
        print(f"[seed {seed}] already exists: {out_path}")  # a requeued job resumes here
        return 0
    print(f"[seed {seed}] starting retrospective...", flush=True)
    t0 = time.time()
    result = run_python(SUBPROCESS_SCRIPT, {
        "BOOTSTRAP_SEED": str(seed),
        "OUT_PATH": str(out_path.resolve()),
    }, timeout=7200)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"[seed {seed}] FAILED ({elapsed/60:.1f} min)")
        return 1
    print(f"[seed {seed}] done in {elapsed/60:.1f} min")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    return run_one_seed(args.seed, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
