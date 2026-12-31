"""The committed holdout run equals the reported numbers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import config
from forecasting.tuned_config import get_eval_windows

RESULTS = Path(__file__).resolve().parents[1] / "results" / "chronological"
HOLDOUT = RESULTS / "chronological_regression_ensemble_20220101_20240101.parquet"
VALIDATION = RESULTS / "chronological_regression_ensemble_20190101_20220101.parquet"


def test_chronological_holdout_in_window():
    """Every row in the holdout parquet must fall in [2022-01-01, 2024-01-01)."""
    dates = pd.to_datetime(pd.read_parquet(HOLDOUT)["date"])
    assert (dates >= "2022-01-01").all(), "Some holdout rows before window start"
    assert (dates < "2024-01-01").all(), "Some holdout rows past window end"


def test_chronological_metrics_match_the_docs():
    """Headline holdout numbers must match docs/CORRECTED_NUMBERS.md.

    The chronological eval is deterministic (every real DA measurement in the
    window), so a re-run that changes these is a behavior change: update the
    docs and README together with this test.
    """
    ov = json.loads(HOLDOUT.with_suffix(".json").read_text())["overall"]
    assert ov["n"] == 409
    assert ov["n_spikes"] == 84
    assert ov["r2"][0] == pytest.approx(0.4712, abs=5e-4)
    assert ov["mae"][0] == pytest.approx(7.380, abs=5e-3)
    assert ov["spike_recall"] == pytest.approx(0.8571, abs=5e-4)
    assert ov["spike_f2"] == pytest.approx(0.7392, abs=5e-4)


def test_chronological_eval_serves_the_random_forest():
    """The reported forecast is the random forest alone at every beach
    (docs/FORECAST_EXPERIMENTS.md §3c): the stored blend equals its RF component exactly."""
    for path in (HOLDOUT, VALIDATION):
        df = pd.read_parquet(path)
        assert df["site"].nunique() >= 9
        assert (df["ensemble_prediction"] == df["predicted_da_rf"]).all(), path.name
        assert (df["predicted_da"] == df["predicted_da_rf"]).all(), path.name


def test_the_recent_window_ends_with_the_dataset():
    assert get_eval_windows()["recent_end"] == config.DATASET_END
