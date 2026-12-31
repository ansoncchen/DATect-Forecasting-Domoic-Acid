"""
Regression and classification tables on one sampled retrospective (seed 123, 40% of the points):
overall model comparison, per-site metrics of the served forest, and its 4 risk categories.

Usage (from repository root):
    python3 scripts/eval/eval_paper_metrics.py [--seed 123] [--force-rerun] \
        [--output-dir results/paper_metrics]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# DA category thresholds: Low < 5, Moderate 5-20, High 20-40, Extreme >= 40
# ---------------------------------------------------------------------------
DA_LABELS = ["Low", "Moderate", "High", "Extreme"]


def da_category(values: np.ndarray) -> np.ndarray:
    """Map DA values (µg/g) to 0=Low, 1=Moderate, 2=High, 3=Extreme."""
    cats = np.digitize(values, bins=[5.0, 20.0, 40.0])  # bins=[5,20,40] -> 0,1,2,3
    return cats


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def bootstrap_metric(
    actual: np.ndarray,
    predicted: np.ndarray,
    metric_fn,
    B: int = 2000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Return (ci_lo, ci_hi) percentile bootstrap 95% CI for metric_fn."""
    from forecasting.metrics import bootstrap_samples

    if rng is None:
        rng = np.random.default_rng(42)
    scores = bootstrap_samples((actual, predicted), metric_fn, B, rng)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def bootstrap_delta_r2(
    actual: np.ndarray,
    pred_ensemble: np.ndarray,
    pred_other: np.ndarray,
    B: int = 10000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """
    Paired bootstrap for delta R² = R²(ensemble) - R²(other).
    Returns (observed_delta, ci_lo, ci_hi).
    """
    from forecasting.metrics import bootstrap_samples

    if rng is None:
        rng = np.random.default_rng(42)
    obs_delta = r2_score(actual, pred_ensemble) - r2_score(actual, pred_other)
    deltas = bootstrap_samples(
        (actual, pred_ensemble, pred_other),
        lambda a, e, o: r2_score(a, e) - r2_score(a, o),
        B, rng,
    )
    return (
        float(obs_delta),
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
    )


# ---------------------------------------------------------------------------
# Load or run retrospective data
# ---------------------------------------------------------------------------

DEFAULT_SEED, DEFAULT_FRACTION = 123, 0.40

# One run holds every model's forecast ("xgb" leaves XGBoost's in predicted_da)
MODEL_COLUMNS = {
    "ensemble": "ensemble_prediction",
    "xgboost": "predicted_da",
    "rf": "predicted_da_rf",
    "naive": "naive_prediction",
    "linear": "predicted_da_linear",
}


def load_or_run_retro(seed: int, sample_fraction: float, force_rerun: bool = False) -> pd.DataFrame:
    """The sampled test points with every model's forecast, from the cached run if there is one."""
    # compare_golden.py knows the default fraction's folder by its seed alone
    fraction = "" if sample_fraction == DEFAULT_FRACTION else f"_frac{sample_fraction}"
    cache_path = os.path.join("results", f"retro_seed{seed}{fraction}", "retro_regression_xgb.parquet")
    if os.path.exists(cache_path) and not force_rerun:
        print(f"Loading cached results from {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"Running the retrospective (seed={seed}, fraction={sample_fraction}); 15-60 minutes on Hyak")
    import config
    from forecasting.raw_forecast_engine import RawForecastEngine

    config.RANDOM_SEED = seed
    config.TEST_SAMPLE_FRACTION = sample_fraction
    results = RawForecastEngine().run_retrospective_evaluation(task="regression", model_type="xgb")
    if results is None or results.empty:
        raise RuntimeError("No retrospective results returned")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    results.to_parquet(cache_path, index=False)
    print(f"Saved {len(results)} results to {cache_path}")
    return results


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------

def compute_regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    rng: np.random.Generator,
    bootstrap_b: int = 2000,
    compute_ci: bool = True,
) -> dict:
    """Compute R², MAE, RMSE with optional 95% bootstrap CIs."""
    r2 = float(r2_score(actual, predicted))
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(math.sqrt(mean_squared_error(actual, predicted)))

    result = {"r2": r2, "mae": mae, "rmse": rmse, "n": int(len(actual))}

    if compute_ci and len(actual) >= 10:
        r2_lo, r2_hi = bootstrap_metric(actual, predicted, r2_score, B=bootstrap_b, rng=rng)
        mae_lo, mae_hi = bootstrap_metric(actual, predicted, mean_absolute_error, B=bootstrap_b, rng=rng)
        result.update({
            "r2_ci_lo": r2_lo, "r2_ci_hi": r2_hi,
            "mae_ci_lo": mae_lo, "mae_ci_hi": mae_hi,
        })
    else:
        result.update({"r2_ci_lo": None, "r2_ci_hi": None,
                       "mae_ci_lo": None, "mae_ci_hi": None})
    return result


# ---------------------------------------------------------------------------
# 4-category classification helpers
# ---------------------------------------------------------------------------

def compute_4cat_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """4-category accuracy based on DA thresholds applied to continuous values."""
    actual_cat = da_category(actual)
    pred_cat = da_category(predicted)
    return float(accuracy_score(actual_cat, pred_cat))


def compute_classification_table(actual: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """
    Per-category and overall precision/recall/F1 for 4 DA risk categories.
    Returns a DataFrame with one row per category + one 'Overall' row.
    """
    actual_cat = da_category(actual)
    pred_cat = da_category(predicted)

    rows = []
    for i, label in enumerate(DA_LABELS):
        mask_actual = actual_cat == i
        n_actual = int(mask_actual.sum())
        if n_actual == 0:
            rows.append({
                "category": label,
                "N_actual": 0,
                "precision": None,
                "recall": None,
                "f1": None,
            })
            continue
        prec = float(precision_score(actual_cat, pred_cat, labels=[i], average="macro", zero_division=0))
        rec  = float(recall_score(actual_cat, pred_cat, labels=[i], average="macro", zero_division=0))
        f1v  = float(f1_score(actual_cat, pred_cat, labels=[i], average="macro", zero_division=0))
        rows.append({
            "category": label,
            "N_actual": n_actual,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1v, 4),
        })

    # Overall (macro)
    overall_acc = float(accuracy_score(actual_cat, pred_cat))
    overall_prec = float(precision_score(actual_cat, pred_cat, average="macro", zero_division=0))
    overall_rec  = float(recall_score(actual_cat, pred_cat, average="macro", zero_division=0))
    overall_f1   = float(f1_score(actual_cat, pred_cat, average="macro", zero_division=0))
    rows.append({
        "category": "Overall (macro)",
        "N_actual": int(len(actual)),
        "precision": round(overall_prec, 4),
        "recall": round(overall_rec, 4),
        "f1": round(overall_f1, 4),
        "accuracy": round(overall_acc, 4),
    })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table formatting and printing
# ---------------------------------------------------------------------------

def fmt_ci(lo, hi, decimals=3):
    if lo is None or hi is None:
        return "       n/a      "
    fmt = f".{decimals}f"
    return f"[{lo:{fmt}}, {hi:{fmt}}]"


def print_table1(table1_df: pd.DataFrame, delta_r2_dict: dict):
    """Print Table 1: Overall model comparison."""
    print("\n" + "=" * 90)
    print("TABLE 1 — Overall Model Comparison (seed=123, 40% independent test set)")
    print("=" * 90)
    header = (f"  {'Model':<12s}  {'N':>5s}  {'R²':>7s}  {'R² 95% CI':<20s}  "
              f"{'MAE':>7s}  {'MAE 95% CI':<20s}  {'RMSE':>7s}")
    print(header)
    print("  " + "-" * 86)
    for _, row in table1_df.iterrows():
        r2_ci = fmt_ci(row.get("r2_ci_lo"), row.get("r2_ci_hi"))
        mae_ci = fmt_ci(row.get("mae_ci_lo"), row.get("mae_ci_hi"))
        print(f"  {row['model']:<12s}  {int(row['n']):>5d}  "
              f"{row['r2']:>7.4f}  {r2_ci:<20s}  "
              f"{row['mae']:>7.3f}  {mae_ci:<20s}  "
              f"{row['rmse']:>7.3f}")

    print("\n  Paired bootstrap ΔR² vs ensemble (B=10000):")
    print(f"  {'Competitor':<12s}  {'ΔR²':>8s}  {'95% CI':<22s}")
    print("  " + "-" * 46)
    for model, vals in delta_r2_dict.items():
        if vals is None:
            print(f"  {model:<12s}  {'n/a':>8s}")
            continue
        delta, lo, hi = vals
        ci = fmt_ci(lo, hi)
        print(f"  {model:<12s}  {delta:>8.4f}  {ci:<22s}")


def print_table2(table2_df: pd.DataFrame):
    """Print Table 2: Per-site ensemble metrics."""
    print("\n" + "=" * 110)
    print("TABLE 2 — Per-Site Ensemble Metrics (seed=123, 40% test set)")
    print("=" * 110)
    header = (f"  {'Site':<18s}  {'N':>4s}  {'R²':>7s}  {'R² 95% CI':<20s}  "
              f"{'MAE':>7s}  {'MAE 95% CI':<20s}  {'RMSE':>7s}  {'4-cat Acc':>9s}")
    print(header)
    print("  " + "-" * 106)
    for _, row in table2_df.iterrows():
        r2_ci = fmt_ci(row.get("r2_ci_lo"), row.get("r2_ci_hi"))
        mae_ci = fmt_ci(row.get("mae_ci_lo"), row.get("mae_ci_hi"))
        acc = f"{row['cat4_acc']:.3f}" if row.get("cat4_acc") is not None else "  n/a"
        r2v = f"{row['r2']:.4f}" if row.get("r2") is not None else "   n/a"
        maev = f"{row['mae']:.3f}" if row.get("mae") is not None else "  n/a"
        rmsev = f"{row['rmse']:.3f}" if row.get("rmse") is not None else "  n/a"
        print(f"  {row['site']:<18s}  {int(row['n']):>4d}  "
              f"{r2v:>7s}  {r2_ci:<20s}  "
              f"{maev:>7s}  {mae_ci:<20s}  "
              f"{rmsev:>7s}  {acc:>9s}")


def print_table3(table3_df: pd.DataFrame):
    """Print Table 3: 4-category classification metrics."""
    print("\n" + "=" * 70)
    print("TABLE 3 — 4-Category Classification Metrics (Ensemble, seed=123)")
    print("=" * 70)
    header = f"  {'Category':<18s}  {'N_actual':>8s}  {'Precision':>9s}  {'Recall':>7s}  {'F1':>7s}"
    print(header)
    print("  " + "-" * 60)
    for _, row in table3_df.iterrows():
        prec = f"{row['precision']:.4f}" if row.get("precision") is not None else "   n/a"
        rec  = f"{row['recall']:.4f}"    if row.get("recall")    is not None else "   n/a"
        f1v  = f"{row['f1']:.4f}"        if row.get("f1")        is not None else "   n/a"
        acc_str = ""
        if "accuracy" in row and row["accuracy"] is not None:
            acc_str = f"  (accuracy={row['accuracy']:.4f})"
        print(f"  {row['category']:<18s}  {int(row['N_actual']):>8d}  "
              f"{prec:>9s}  {rec:>7s}  {f1v:>7s}{acc_str}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from _repo import ensure_repo_root

    ensure_repo_root()
    parser = argparse.ArgumentParser(
        description="Compute all paper metrics for DATect (Tables 1–3)"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed for independent test set (default: 123)")
    parser.add_argument("--sample-fraction", type=float, default=DEFAULT_FRACTION,
                        help="Fraction of valid points to sample per site (default: 0.40)")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Force re-run the retrospective even if its parquet exists")
    parser.add_argument("--output-dir", default="results/paper_metrics",
                        help="Output directory for CSV/JSON results")
    args = parser.parse_args()

    seed = args.seed
    sample_fraction = args.sample_fraction
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(42)  # shared by every bootstrap below, so their order matters

    print(f"\nDATect Paper Metrics — seed={seed}, fraction={sample_fraction}")
    retro = load_or_run_retro(seed, sample_fraction, args.force_rerun)
    model_data = {
        model: retro[["site", "date", "actual_da", column]].rename(columns={column: "predicted_da"}).dropna()
        for model, column in MODEL_COLUMNS.items()
    }
    ensemble_df = model_data["ensemble"]

    # -----------------------------------------------------------------------
    # Table 1 — Overall regression metrics with bootstrap CIs
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Computing Table 1 (overall regression metrics)")
    print("=" * 60)

    table1_rows = []
    for model_name, df in model_data.items():
        actual    = df["actual_da"].values.astype(float)
        predicted = df["predicted_da"].values.astype(float)

        metrics = compute_regression_metrics(actual, predicted, rng=rng, bootstrap_b=2000)
        metrics["model"] = model_name
        table1_rows.append(metrics)
        print(f"  {model_name:<12s}  N={metrics['n']:>4d}  R²={metrics['r2']:.4f}  "
              f"MAE={metrics['mae']:.3f}  RMSE={metrics['rmse']:.3f}")

    table1_df = pd.DataFrame(table1_rows)[
        ["model", "n", "r2", "r2_ci_lo", "r2_ci_hi", "mae", "mae_ci_lo", "mae_ci_hi", "rmse"]
    ]

    # Paired bootstrap delta R² vs ensemble
    print("\n  Computing paired bootstrap delta R² (B=10000)...")
    delta_r2_dict: dict[str, tuple | None] = {}
    for model_name, df in model_data.items():
        if model_name == "ensemble":
            continue

        # Align on shared (site, date) pairs for fair paired comparison
        merged = ensemble_df[["site", "date", "actual_da", "predicted_da"]].merge(
            df[["site", "date", "predicted_da"]].rename(
                columns={"predicted_da": "predicted_other"}
            ),
            on=["site", "date"],
            how="inner",
        )
        if len(merged) < 10:
            delta_r2_dict[model_name] = None
            continue

        a  = merged["actual_da"].values.astype(float)
        pe = merged["predicted_da"].values.astype(float)
        po = merged["predicted_other"].values.astype(float)
        delta, lo, hi = bootstrap_delta_r2(a, pe, po, B=10000, rng=rng)
        delta_r2_dict[model_name] = (delta, lo, hi)
        print(f"    vs {model_name:<10s}  ΔR²={delta:+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]")

    # -----------------------------------------------------------------------
    # Table 2 — Per-site ensemble metrics
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Computing Table 2 (per-site ensemble metrics)")
    print("=" * 60)

    import config as cfg
    all_sites = list(cfg.SITES.keys())

    table2_rows = []
    for site in all_sites:
        site_df = ensemble_df[ensemble_df["site"] == site].copy()
        n = len(site_df)
        if n == 0:
            print(f"  {site:<20s}  no data")
            continue

        actual    = site_df["actual_da"].values.astype(float)
        predicted = site_df["predicted_da"].values.astype(float)

        compute_ci = n >= 5
        metrics = compute_regression_metrics(
            actual, predicted, rng=rng, bootstrap_b=2000, compute_ci=compute_ci
        )
        cat4_acc = compute_4cat_accuracy(actual, predicted)

        row = {
            "site": site,
            "n": n,
            "r2": metrics["r2"],
            "r2_ci_lo": metrics.get("r2_ci_lo"),
            "r2_ci_hi": metrics.get("r2_ci_hi"),
            "mae": metrics["mae"],
            "mae_ci_lo": metrics.get("mae_ci_lo"),
            "mae_ci_hi": metrics.get("mae_ci_hi"),
            "rmse": metrics["rmse"],
            "cat4_acc": cat4_acc,
        }
        table2_rows.append(row)
        print(f"  {site:<20s}  N={n:>4d}  R²={metrics['r2']:.4f}  "
              f"MAE={metrics['mae']:.3f}  RMSE={metrics['rmse']:.3f}  "
              f"4-cat-acc={cat4_acc:.3f}")

    table2_df = pd.DataFrame(table2_rows)

    # -----------------------------------------------------------------------
    # Table 3 — 4-category classification metrics (ensemble)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Computing Table 3 (4-category classification)")
    print("=" * 60)

    ens_actual    = ensemble_df["actual_da"].values.astype(float)
    ens_predicted = ensemble_df["predicted_da"].values.astype(float)
    table3_df = compute_classification_table(ens_actual, ens_predicted)

    for _, row in table3_df.iterrows():
        print(f"  {row['category']:<20s}  N={int(row['N_actual']):>5d}  "
              f"P={row.get('precision', 'n/a')!r}  "
              f"R={row.get('recall', 'n/a')!r}  "
              f"F1={row.get('f1', 'n/a')!r}")

    # -----------------------------------------------------------------------
    # Print formatted paper tables
    # -----------------------------------------------------------------------
    print_table1(table1_df, delta_r2_dict)
    print_table2(table2_df)
    print_table3(table3_df)

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Saving outputs...")
    print("=" * 60)

    # Table CSVs
    t1_path = os.path.join(output_dir, "table1_model_comparison.csv")
    t2_path = os.path.join(output_dir, "table2_per_site.csv")
    t3_path = os.path.join(output_dir, "table3_classification.csv")

    table1_df.to_csv(t1_path, index=False)
    table2_df.to_csv(t2_path, index=False)
    table3_df.to_csv(t3_path, index=False)
    print(f"  Saved {t1_path}")
    print(f"  Saved {t2_path}")
    print(f"  Saved {t3_path}")

    # JSON with all values including CIs
    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    def _df_to_records(df: pd.DataFrame) -> list[dict]:
        return [{k: _safe(v) for k, v in row.items()} for row in df.to_dict("records")]

    delta_r2_serializable = {}
    for k, v in delta_r2_dict.items():
        if v is None:
            delta_r2_serializable[k] = None
        else:
            delta_r2_serializable[k] = {
                "delta_r2": _safe(v[0]),
                "ci_lo": _safe(v[1]),
                "ci_hi": _safe(v[2]),
            }

    paper_metrics = {
        "meta": {
            "seed": seed,
            "sample_fraction": sample_fraction,
            "n_ensemble_test_points": int(len(ensemble_df)),
            "bootstrap_b_ci": 2000,
            "bootstrap_b_delta": 10000,
            "bootstrap_rng_seed": 42,
            "da_category_thresholds": {"Low": "<5", "Moderate": "5 to <20",
                                        "High": "20 to <40", "Extreme": ">=40"},
            "evaluation_mode": "standard",
        },
        "table1_model_comparison": _df_to_records(table1_df),
        "table1_delta_r2_vs_ensemble": delta_r2_serializable,
        "table2_per_site": _df_to_records(table2_df),
        "table3_classification": _df_to_records(table3_df),
    }

    json_path = os.path.join(output_dir, "paper_metrics.json")
    with open(json_path, "w") as f:
        json.dump(paper_metrics, f, indent=2, default=str)
    print(f"  Saved {json_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
