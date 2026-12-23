"""
forecasting/tuned_config.py: the JSON behind every tuned value in config.py.
"""
from __future__ import annotations

import json
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# JSON file existence + schema
# --------------------------------------------------------------------------

def test_json_file_exists():
    """Canonical JSON must live at config/tuned_hyperparameters.json."""
    p = _REPO_ROOT / "config" / "tuned_hyperparameters.json"
    assert p.exists(), f"Missing canonical JSON at {p}"


def test_json_top_level_schema():
    """JSON must contain the expected top-level structural keys."""
    from forecasting.tuned_config import load_tuned
    data = load_tuned()
    for key in ("version", "schema_version", "tuning_protocol",
                "eval_windows", "provenance", "global"):
        assert key in data, f"Missing top-level key: {key!r}"


def test_eval_windows_schema():
    """eval_windows must define validation and holdout boundaries."""
    from forecasting.tuned_config import get_eval_windows
    w = get_eval_windows()
    for key in ("validation_start", "validation_end",
                "holdout_start", "holdout_end"):
        assert key in w, f"Missing eval_windows key: {key!r}"
    # Sanity: ISO date format
    import pandas as pd
    for date_str in (w["validation_start"], w["validation_end"],
                     w["holdout_start"], w["holdout_end"]):
        pd.Timestamp(date_str)  # raises if malformed


def test_global_block_required_keys():
    """global block must contain every tunable consumed by config.py."""
    from forecasting.tuned_config import get_global
    g = get_global()
    required = (
        "xgb_base_params", "rf_base_params",
        "spike_classifier_params",
        "spike_alert_prob_threshold", "spike_regression_alert_threshold", "alert_warning_prob_cutoff",
        "spike_threshold_actual", "linear_regression_alpha",
        "zero_importance_features",
    )
    missing = [k for k in required if k not in g]
    assert not missing, f"global block missing keys: {missing}"


def test_retired_configuration_is_gone():
    """One forest with shared settings: no per-site block and no clip in the JSON."""
    from forecasting.tuned_config import get_global, load_tuned

    assert "per_site" not in load_tuned()
    assert "prediction_clip_q_default" not in get_global()


# --------------------------------------------------------------------------
# Cache + reproducibility
# --------------------------------------------------------------------------

def test_load_tuned_is_cached():
    """load_tuned() uses lru_cache; repeated calls return the same dict."""
    from forecasting.tuned_config import load_tuned
    first = load_tuned()
    second = load_tuned()
    assert first is second, (
        "load_tuned() should return cached object on repeat calls "
        "(lru_cache contract)"
    )


def test_config_py_loads_from_json(fresh_import):
    """config.py reads global tunables from the JSON, not hardcoded."""
    fresh_import(lambda name: name == "config" or "tuned_config" in name)
    import config
    from forecasting.tuned_config import get_global
    g = get_global()
    # config.py value must equal JSON value
    assert config.SPIKE_THRESHOLD == float(g["spike_threshold_actual"])
    assert config.SPIKE_ALERT_PROB_THRESHOLD == float(g["spike_alert_prob_threshold"])
    assert list(config.ZERO_IMPORTANCE_FEATURES) == list(g["zero_importance_features"])


# --------------------------------------------------------------------------
# Env-var overlay behavior
# --------------------------------------------------------------------------

def test_spike_classifier_env_var_overlay(tmp_path, monkeypatch, fresh_import):
    """DATECT_SPIKE_CLASSIFIER_JSON should override JSON-loaded params."""
    override_path = tmp_path / "spike_override.json"
    override_path.write_text(json.dumps({"max_depth": 99, "n_estimators": 999}))
    monkeypatch.setenv("DATECT_SPIKE_CLASSIFIER_JSON", str(override_path))
    fresh_import(lambda name: name == "config" or "tuned_config" in name)
    import config
    assert config.SPIKE_CLASSIFIER_PARAMS["max_depth"] == 99
    assert config.SPIKE_CLASSIFIER_PARAMS["n_estimators"] == 999
