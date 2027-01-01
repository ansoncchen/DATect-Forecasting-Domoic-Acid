"""
Spike detection (DA >= 20 ug/g) by each model, the classifier alone and the served hybrid alert,
on the sampled retrospective that eval_paper_metrics.py runs or has cached.

Usage (from repository root; Hyak recommended, or locally with cached results):
    python3 scripts/eval/spike_detection_eval.py [--seed 123] [--sample-fraction 0.40] [--force-rerun]
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd

from _repo import ensure_repo_root

ensure_repo_root()

import config
from eval_paper_metrics import DEFAULT_FRACTION, DEFAULT_SEED, MODEL_COLUMNS, load_or_run_retro
from forecasting.metrics import detection_scores, exceeds
from forecasting.raw_data_forecaster import load_raw_da_measurements

SPIKE_THRESHOLD = config.SPIKE_THRESHOLD  # 20.0
WA_SITES = {"Copalis", "Kalaloch", "Quinault", "Twin Harbors", "Long Beach"}


def identify_spike_transitions(
    results_df: pd.DataFrame,
    raw_da: pd.DataFrame,
) -> pd.DataFrame:
    """Flag which test-set predictions correspond to spike transition events.

    For each test row, find the previous raw observation at the same site
    and check if DA crossed from below to above threshold.
    """
    results_df = results_df.copy()
    raw_da = raw_da.sort_values(["site", "date"])

    prev_da_values = []
    prev_dates = []

    for _, row in results_df.iterrows():
        site = row["site"]
        test_date = pd.Timestamp(row["date"])

        # Find the most recent raw observation BEFORE this test date
        site_raw = raw_da[
            (raw_da["site"] == site) & (raw_da["date"] < test_date)
        ]
        if len(site_raw) > 0:
            last_obs = site_raw.iloc[-1]
            prev_da_values.append(last_obs["da_raw"])
            prev_dates.append(last_obs["date"])
        else:
            prev_da_values.append(np.nan)
            prev_dates.append(pd.NaT)

    results_df["prev_da"] = prev_da_values
    results_df["prev_date"] = prev_dates

    # Flag transition types
    actual = results_df["actual_da"]
    prev = results_df["prev_da"]

    results_df["is_spike_transition"] = (prev < SPIKE_THRESHOLD) & (
        actual >= SPIKE_THRESHOLD
    )
    results_df["is_actual_spike"] = actual >= SPIKE_THRESHOLD
    results_df["is_non_spike"] = actual < SPIKE_THRESHOLD
    results_df["gap_days"] = (
        pd.to_datetime(results_df["date"]) - pd.to_datetime(results_df["prev_date"])
    ).dt.days

    return results_df


def compute_spike_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    threshold: float = SPIKE_THRESHOLD,
) -> dict:
    """Compute binary spike detection metrics."""
    actual_binary = exceeds(actual, threshold)
    predicted_binary = exceeds(predicted, threshold)
    det = detection_scores(actual_binary, predicted_binary)

    # MAE stratified
    spike_mask = actual_binary
    mae_spikes = float(np.abs(actual[spike_mask] - predicted[spike_mask]).mean()) if spike_mask.sum() > 0 else np.nan
    mae_non_spikes = float(np.abs(actual[~spike_mask] - predicted[~spike_mask]).mean()) if (~spike_mask).sum() > 0 else np.nan

    return {
        "tp": det["tp"],
        "fn": det["fn"],
        "fp": det["fp"],
        "tn": det["tn"],
        "n_actual_spikes": int(actual_binary.sum()),
        "n_predicted_spikes": int(predicted_binary.sum()),
        "recall": det["recall"],
        "precision": det["precision"],
        "f1": det["f1"],
        "f2": det["f2"],
        "fnr": det["fnr"],
        "fpr": det["fpr"],
        "mae_on_spikes": mae_spikes,
        "mae_on_non_spikes": mae_non_spikes,
    }


def compute_transition_metrics(
    results_df: pd.DataFrame,
    pred_col: str,
    threshold: float = SPIKE_THRESHOLD,
) -> dict:
    """Compute metrics specifically on spike transition events."""
    transitions = results_df[results_df["is_spike_transition"]].copy()
    if len(transitions) == 0:
        return {"transition_n": 0, "transition_recall": np.nan}

    actual = transitions["actual_da"].values
    predicted = transitions[pred_col].values

    predicted_spike = predicted >= threshold

    transition_recall = predicted_spike.sum() / len(transitions) if len(transitions) > 0 else 0.0

    return {
        "transition_n": int(len(transitions)),
        "transition_recall": float(transition_recall),
        "transition_mean_predicted": float(predicted.mean()),
        "transition_mean_actual": float(actual.mean()),
        "transition_mae": float(np.abs(actual - predicted).mean()),
    }


def binary_alert_metrics(
    valid: pd.DataFrame, alert, model_name: str,
) -> tuple[dict, list[dict]]:
    """Overall and per-site spike metrics for a yes/no alert (no magnitude)."""
    alert = np.asarray(alert, dtype=bool)
    actual = exceeds(valid["actual_da"], SPIKE_THRESHOLD)
    trans = valid["is_spike_transition"].to_numpy(dtype=bool)
    det = detection_scores(actual, alert)
    overall = {
        "model": model_name,
        "tp": det["tp"], "fn": det["fn"], "fp": det["fp"], "tn": det["tn"],
        "n_actual_spikes": int(actual.sum()),
        "n_predicted_spikes": int(alert.sum()),
        "recall": det["recall"], "precision": det["precision"], "f1": det["f1"], "f2": det["f2"],
        "fnr": det["fnr"],
        "fpr": det["fpr"],
        "mae_on_spikes": np.nan, "mae_on_non_spikes": np.nan,
        "transition_n": int(trans.sum()),
        "transition_recall": float(alert[trans].mean()) if trans.any() else np.nan,
        "transition_mean_predicted": np.nan,
        "transition_mean_actual": float(valid["actual_da"][trans].mean()) if trans.any() else np.nan,
        "transition_mae": np.nan,
        "n_test_points": len(valid),
    }
    per_site = []
    for site in sorted(valid["site"].unique()):
        m = (valid["site"] == site).to_numpy()
        if m.sum() < 3:
            continue
        s_det = detection_scores(actual[m], alert[m])
        s_trans = trans & m
        per_site.append({
            "model": model_name, "site": site,
            "tp": s_det["tp"], "fp": s_det["fp"], "fn": s_det["fn"], "tn": s_det["tn"],
            "n_actual_spikes": int(actual[m].sum()),
            "recall": s_det["recall"], "precision": s_det["precision"], "f2": s_det["f2"],
            "transition_recall": float(alert[s_trans].mean()) if s_trans.any() else np.nan,
            "transition_n": int(s_trans.sum()),
        })
    return overall, per_site


def run_threshold_sensitivity(
    results_df: pd.DataFrame,
    pred_col: str,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Sweep prediction decision thresholds while keeping actual spike def at 20."""
    if thresholds is None:
        thresholds = [8, 10, 12, 14, 15, 16, 18, 20, 22, 25, 30]

    actual = results_df["actual_da"].values
    predicted = results_df[pred_col].values

    rows = []
    for thresh in thresholds:
        det = detection_scores(
            exceeds(actual, SPIKE_THRESHOLD),
            exceeds(predicted, thresh),
        )
        rows.append({
            "pred_threshold": thresh,
            **{k: det[k] for k in ("recall", "precision", "f1", "f2", "tp", "fn", "fp")},
        })

    return pd.DataFrame(rows)


def print_summary(all_metrics: pd.DataFrame, per_site_metrics: pd.DataFrame):
    """Print human-readable summary."""
    print("\n" + "=" * 80)
    print("SPIKE DETECTION EVALUATION — SUMMARY")
    print("=" * 80)

    # --- Confusion matrix breakdown for each model ---
    print("\n--- Confusion Matrix Breakdown (DA >= 20 threshold) ---")
    print(f"  {'Model':<22s}  {'TP':>4s}  {'FP':>4s}  {'FN':>4s}  {'TN':>4s}  "
          f"{'Alerts':>6s}  {'Actual':>6s}  {'Recall':>7s}  {'Precision':>9s}  "
          f"{'Trans.':>6s}")
    print("  " + "-" * 95)
    for _, row in all_metrics.iterrows():
        tp = int(row.get("tp", 0))
        fp = int(row.get("fp", 0))
        fn = int(row.get("fn", 0))
        tn = int(row.get("tn", 0))
        n_alerts = tp + fp
        n_actual = tp + fn
        recall = row.get("recall", 0)
        precision = row.get("precision", 0)
        trans = row.get("transition_recall", float("nan"))
        trans_str = f"{trans:.3f}" if not np.isnan(trans) else "  n/a"
        print(f"  {row['model']:<22s}  {tp:4d}  {fp:4d}  {fn:4d}  {tn:4d}  "
              f"{n_alerts:6d}  {n_actual:6d}  {recall:7.3f}  {precision:9.3f}  "
              f"{trans_str:>6s}")
    print()
    print("  TP = correctly alerted spikes     FP = false alarms (alert but no spike)")
    print("  FN = missed spikes (no alert)     TN = correctly quiet")
    print("  Alerts = total alerts raised       Actual = real spike events")
    print("  Trans. = transition recall (caught spikes where prev obs was < 20)")

    # --- Overall summary table ---
    print("\n--- Overall Spike Detection Metrics ---")
    cols = ["model", "n_actual_spikes", "recall", "precision", "f1", "f2", "fnr", "transition_recall"]
    display_cols = [c for c in cols if c in all_metrics.columns]
    print(all_metrics[display_cols].to_string(index=False, float_format="%.3f"))

    # --- Spike classifier detail (if present) ---
    spike_rows = all_metrics[all_metrics["model"].str.startswith("spike_classifier")]
    if len(spike_rows) > 0:
        sr = spike_rows.iloc[0]
        tp = int(sr.get("tp", 0))
        fp = int(sr.get("fp", 0))
        fn = int(sr.get("fn", 0))
        n_alerts = tp + fp
        trans_n = int(sr.get("transition_n", 0))
        trans_recall = sr.get("transition_recall", 0)
        trans_caught = int(round(trans_recall * trans_n)) if trans_n > 0 else 0
        print("\n--- Spike Classifier Breakdown ---")
        print(f"  Raised {n_alerts} alerts total:")
        print(f"    {tp} were real spikes (true positives)")
        print(f"    {fp} were false alarms (DA stayed below 20)")
        print(f"  Missed {fn} actual spikes (false negatives)")
        print(f"  Of {trans_n} NEW spike transitions: caught {trans_caught} ({trans_recall:.1%})")
        print(f"  Of {int(sr.get('n_actual_spikes', 0))} total spike events: caught {tp} ({sr.get('recall', 0):.1%})")

    # --- Hypothesis test ---
    print("\n--- Hypothesis Test: Does ML outperform naive on spike detection? ---")
    naive_row = all_metrics[all_metrics["model"] == "naive"].iloc[0] if "naive" in all_metrics["model"].values else None
    ensemble_row = all_metrics[all_metrics["model"] == "ensemble"].iloc[0] if "ensemble" in all_metrics["model"].values else None

    if naive_row is not None and ensemble_row is not None:
        print(f"\n  Naive spike recall:    {naive_row['recall']:.3f}")
        print(f"  Ensemble spike recall: {ensemble_row['recall']:.3f}")
        print(f"\n  Naive transition recall:    {naive_row['transition_recall']:.3f}")
        print(f"  Ensemble transition recall: {ensemble_row['transition_recall']:.3f}")

        # The real comparison: spike classifier vs naive on transitions
        if len(spike_rows) > 0:
            sc_trans = spike_rows.iloc[0].get("transition_recall", 0)
            naive_trans = naive_row["transition_recall"]
            improvement = sc_trans / naive_trans if naive_trans > 0 else float("inf")
            print(f"\n  Spike classifier transition recall: {sc_trans:.3f}")
            print(f"  vs naive transition recall:         {naive_trans:.3f}")
            print(f"  Improvement factor:                 {improvement:.1f}x")

            if sc_trans > naive_trans + 0.10:
                print("\n  RESULT: Spike classifier significantly outperforms naive on transitions.")
                print("  The dedicated classifier provides advance warning for the events that")
                print("  matter most — new spike onsets that persistence-based methods miss.")
            elif sc_trans > naive_trans:
                print("\n  RESULT: Spike classifier shows modest improvement over naive on transitions.")
            else:
                print("\n  RESULT: Spike classifier does not outperform naive on transitions.")

    # WA sites breakdown
    wa_metrics = per_site_metrics[per_site_metrics["site"].isin(WA_SITES)]
    if len(wa_metrics) > 0:
        print("\n--- Washington Sites (Primary Focus) ---")
        wa_display = wa_metrics[["site", "model", "n_actual_spikes", "recall", "f2", "transition_recall"]]
        print(wa_display.to_string(index=False, float_format="%.3f"))

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Spike detection evaluation")
    parser.add_argument("--force-rerun", action="store_true", help="Force re-run of retrospective evaluation")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed that samples the test points")
    parser.add_argument("--sample-fraction", type=float, default=DEFAULT_FRACTION,
                        help="Fraction of valid points sampled per site")
    args = parser.parse_args()
    output_dir = os.path.join("results", f"spike_metrics_seed{args.seed}")

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(output_dir, exist_ok=True)

    # Load raw DA for spike transition identification
    print("Loading raw DA measurements...")
    raw_da = load_raw_da_measurements()
    raw_da["date"] = pd.to_datetime(raw_da["date"])

    results = load_or_run_retro(args.seed, args.sample_fraction, args.force_rerun)
    results["date"] = pd.to_datetime(results["date"])

    # Identify spike transitions
    print("\nIdentifying spike transitions in test set...")
    results = identify_spike_transitions(results, raw_da)

    n_transitions = results["is_spike_transition"].sum()
    n_spikes = results["is_actual_spike"].sum()
    print(f"  Test set size: {len(results)}")
    print(f"  Actual spike events (DA >= 20): {n_spikes}")
    print(f"  Spike transitions (crossed from below): {n_transitions}")

    # Compute metrics for each model
    print("\nComputing spike detection metrics...")
    all_metrics = []
    per_site_metrics = []

    for model_name, col in MODEL_COLUMNS.items():
        valid = results[results[col].notna()].copy()

        # Overall metrics
        metrics = compute_spike_metrics(valid["actual_da"].values, valid[col].values)
        trans_metrics = compute_transition_metrics(valid, col)
        metrics.update(trans_metrics)
        metrics["model"] = model_name
        metrics["n_test_points"] = len(valid)
        all_metrics.append(metrics)

        # Per-site metrics
        for site in sorted(valid["site"].unique()):
            site_data = valid[valid["site"] == site]
            if len(site_data) < 5:
                continue
            site_metrics = compute_spike_metrics(
                site_data["actual_da"].values, site_data[col].values
            )
            site_trans = compute_transition_metrics(site_data, col)
            site_metrics.update(site_trans)
            site_metrics["model"] = model_name
            site_metrics["site"] = site
            per_site_metrics.append(site_metrics)

    # Yes/no alerts: the classifier alone, and the deployed hybrid alert
    # (classifier fires OR ensemble regression >= SPIKE_REGRESSION_ALERT_THRESHOLD).
    if "spike_probability" in results.columns and results["spike_probability"].notna().sum() > 0:
        print("\n  Evaluating integrated spike classifier...")
        prob_threshold = config.SPIKE_ALERT_PROB_THRESHOLD
        valid_spike = results[results["spike_probability"].notna()]
        row, sites = binary_alert_metrics(
            valid_spike,
            exceeds(valid_spike["spike_probability"], prob_threshold),
            f"spike_classifier_p{int(prob_threshold*100):02d}",
        )
        all_metrics.append(row)
        per_site_metrics.extend(sites)
        print(f"    Spike classifier (prob>={prob_threshold:.2f}): recall={row['recall']:.3f}, "
              f"transition_recall={row['transition_recall']:.3f}, F2={row['f2']:.3f}")

    if "spike_alert" in results.columns:
        # spike_alert is None when neither part fired
        alert = results["spike_alert"].fillna(False).astype(bool)
        row, sites = binary_alert_metrics(results, alert, "hybrid_alert")
        all_metrics.append(row)
        per_site_metrics.extend(sites)
        print(f"    Hybrid alert: recall={row['recall']:.3f}, "
              f"transition_recall={row['transition_recall']:.3f}, F2={row['f2']:.3f}")

    all_metrics_df = pd.DataFrame(all_metrics)
    per_site_df = pd.DataFrame(per_site_metrics)

    # Save metrics
    all_metrics_df.to_csv(os.path.join(output_dir, "spike_metrics_by_model.csv"), index=False)
    per_site_df.to_csv(os.path.join(output_dir, "per_site_metrics.csv"), index=False)

    # Threshold sensitivity for ensemble
    if "ensemble_prediction" in results.columns:
        print("\nRunning threshold sensitivity analysis for ensemble...")
        valid_ens = results[results["ensemble_prediction"].notna()]
        sweep_df = run_threshold_sensitivity(valid_ens, "ensemble_prediction")
        sweep_df.to_csv(os.path.join(output_dir, "threshold_sweep.csv"), index=False)

    # Summary
    print_summary(all_metrics_df, per_site_df)


if __name__ == "__main__":
    main()
