"""Score the declared toxin-only comparison (docs/FORECAST_EXPERIMENTS.md §3d).

    python scripts/eval/toxin_only_compare.py <candidate F parquet> <candidate A parquet>

A is the served model of the time: results/chronological/ at commit 8c046755.
"""
import sys

import numpy as np
import pandas as pd
from _repo import ensure_repo_root
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

ensure_repo_root()

import config  # noqa: E402
from forecasting.metrics import exceeds  # noqa: E402

KEY = ["site", "date"]
THR = config.SPIKE_THRESHOLD


def load(path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] >= "2015-01-01") & (d["date"] < "2022-01-01")]
    return d.sort_values(KEY).reset_index(drop=True)


def alert_counts(d: pd.DataFrame) -> dict:
    below = ~exceeds(d["naive_prediction"].to_numpy(float), THR)
    high = exceeds(d["actual_da"].to_numpy(float), THR)
    alert = d["spike_alert"].astype(bool).to_numpy()
    onset, quiet = below & high, below & ~high
    auc = roc_auc_score(high[below], d["spike_probability"].to_numpy(float)[below]) if onset.any() else np.nan
    return {"caught": int((alert & onset).sum()), "onsets": int(onset.sum()),
            "quiet_rate": float(alert[quiet].mean()), "auc": float(auc)}


def main() -> None:
    a, f = load(sys.argv[2]), load(sys.argv[1])
    same = len(a) == len(f) and (a[KEY].values == f[KEY].values).all()
    if not (same and np.allclose(a["actual_da"], f["actual_da"])):
        raise SystemExit(f"row sets differ: {len(a)} and {len(f)}")

    year, oregon = a["date"].dt.year, a["site"].map(lambda s: config.SITES[s][0]).lt(46.25)  # the Columbia River
    groups = {"2015-2021": year > 0, "2015-2018": year < 2019, "2019-2021": year >= 2019,
              "Washington": ~oregon, "Oregon": oregon}
    for label, m in groups.items():
        y = a.loc[m, "actual_da"].to_numpy(float)
        print(f"\n{label}  N={m.sum()}")
        for name, d in (("A served", a), ("F toxin only", f)):
            p, s = d.loc[m, "predicted_da"].to_numpy(float), alert_counts(d[m])
            print(f"  {name:13s} R2 {r2_score(y, p):.3f}  MAE {mean_absolute_error(y, p):.2f}  onsets "
                  f"{s['caught']}/{s['onsets']}  quiet alarmed {s['quiet_rate']:.1%}  AUC {s['auc']:.3f}")
        last = a.loc[m, "naive_prediction"].to_numpy(float)
        print(f"  {'last value':13s} R2 {r2_score(y, last):.3f}  MAE {mean_absolute_error(y, last):.2f}")

    y, pa, pf = (c.to_numpy(float) for c in (a["actual_da"], a["predicted_da"], f["predicted_da"]))
    rows = list(a.groupby(a["date"].dt.to_period("Q")).indices.values())
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(2000):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        delta.append(r2_score(y[i], pf[i]) - r2_score(y[i], pa[i]))
    lo, hi = np.percentile(delta, [2.5, 97.5])
    dmae = mean_absolute_error(y, pf) - mean_absolute_error(y, pa)
    sa, sf = alert_counts(a), alert_counts(f)
    print(f"\ndR2 {r2_score(y, pf) - r2_score(y, pa):+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(rows)} quarters; dMAE {dmae:+.2f}")
    checks = {"1 R2": lo > -0.10, "2 MAE": dmae <= 0.30, "3 onsets": sa["caught"] - sf["caught"] <= 2,
              "4 quiet alarms": sf["quiet_rate"] - sa["quiet_rate"] <= 0.03}
    print(checks, "PASS" if all(checks.values()) else "FAIL")


if __name__ == "__main__":
    main()
