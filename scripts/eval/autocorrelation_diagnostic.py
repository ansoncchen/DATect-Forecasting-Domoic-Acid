"""
Per-site predictability of raw DA from the last value: rho squared, the square of the lag-1
autocorrelation, is the R² a last-value forecast could reach.

Usage:
    python scripts/eval/autocorrelation_diagnostic.py > results/final_verification/autocorrelation_diagnostic.txt
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _repo import ensure_repo_root

ensure_repo_root()

import config as cfg  # noqa: E402
from forecasting.raw_data_forecaster import load_raw_da_measurements  # noqa: E402


def compute_autocorrelation_ceiling(raw_da: pd.DataFrame, max_gap_days: int = 28) -> dict[str, dict]:
    """Per site: lag-1 autocorrelation of consecutive real measurements and its square.
    Pairs further apart than ``max_gap_days`` (e.g. across the off-season) say nothing about
    week-ahead persistence and are skipped."""
    results = {}
    raw_da = raw_da.copy()
    raw_da["date"] = pd.to_datetime(raw_da["date"])

    for site in sorted(raw_da["site"].unique()):
        site_df = (
            raw_da[raw_da["site"] == site]
            .sort_values("date")
            .dropna(subset=["da_raw"])
        )
        vals = site_df["da_raw"].values.astype(float)
        n = len(vals)

        if n < 4:
            results[site] = {
                "n": n, "autocorr_lag1": None, "r2_ceiling": None,
                "mean_da": None, "std_da": None, "pct_nonzero": None,
            }
            continue

        gaps = np.diff(site_df["date"].values) / np.timedelta64(1, "D")
        close = gaps <= max_gap_days
        rho = float(np.corrcoef(vals[:-1][close], vals[1:][close])[0, 1])
        r2_ceil = round(rho ** 2, 4)

        results[site] = {
            "n": n,
            "n_pairs": int(close.sum()),
            "autocorr_lag1": round(rho, 4),
            "r2_ceiling": r2_ceil,
            "mean_da": round(float(np.mean(vals)), 2),
            "std_da": round(float(np.std(vals)), 2),
            "pct_nonzero": round(float(np.mean(vals > 0)), 4),
        }

    return results


def print_ceiling_table(results: dict[str, dict]):
    WA = {"Kalaloch", "Quinault", "Copalis", "Twin Harbors", "Long Beach"}

    print("\n" + "=" * 90)
    print("PER-SITE PREDICTABILITY CEILING (lag-1 autocorrelation²)")
    print("=" * 90)
    header = f"  {'Site':<18s}  {'N':>4s}  {'Pairs':>5s}  {'ρ lag-1':>8s}  {'R² ceil':>8s}  {'Mean DA':>8s}  {'Std DA':>8s}  {'%>0':>6s}"
    print(header)
    print("  " + "-" * 86)

    for site in cfg.SITES:
        m = results.get(site, {})
        if m.get("autocorr_lag1") is None:
            print(f"  {site:<18s}  {'n/a':>4s}  — insufficient data —")
            continue
        row = (
            f"  {site:<18s}  {m['n']:>4d}  {m['n_pairs']:>5d}  {m['autocorr_lag1']:>8.4f}"
            f"  {m['r2_ceiling']:>8.4f}  {m['mean_da']:>8.2f}  {m['std_da']:>8.2f}"
            f"  {m['pct_nonzero']:>5.1%}"
        )
        print(row)

    wa_ceil = [m["r2_ceiling"] for s, m in results.items() if s in WA and m.get("r2_ceiling") is not None]
    or_ceil = [m["r2_ceiling"] for s, m in results.items() if s not in WA and m.get("r2_ceiling") is not None]
    if wa_ceil:
        print(f"\n  WA mean R² ceiling: {np.mean(wa_ceil):.4f}")
    if or_ceil:
        print(f"  OR mean R² ceiling: {np.mean(or_ceil):.4f}")
    print("=" * 90)
    print("  ρ lag-1: Pearson correlation of consecutive raw DA observations at most 28 days apart")
    print("  R² ceil: ρ² — the R² a last-value forecast could reach")


if __name__ == "__main__":
    raw = load_raw_da_measurements()
    results = compute_autocorrelation_ceiling(raw)
    print_ceiling_table(results)
