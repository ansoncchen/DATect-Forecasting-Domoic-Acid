"""
forecasting/tuned_config.py: the JSON behind every tuned value in config.py.
"""
from __future__ import annotations


# --------------------------------------------------------------------------
# JSON schema
# --------------------------------------------------------------------------

def test_json_top_level_schema():
    """JSON must contain the expected top-level structural keys."""
    from forecasting.tuned_config import load_tuned
    data = load_tuned()
    for key in ("version", "schema_version", "tuning_protocol",
                "eval_windows", "provenance", "global"):
        assert key in data, f"Missing top-level key: {key!r}"


def test_eval_windows_schema():
    """eval_windows must define the validation, holdout and recent boundaries."""
    from forecasting.tuned_config import get_eval_windows
    w = get_eval_windows()
    import pandas as pd
    for key in ("validation_start", "validation_end", "holdout_start", "holdout_end",
                "recent_start", "recent_end"):
        assert key in w, f"Missing eval_windows key: {key!r}"
        pd.Timestamp(w[key])  # raises if malformed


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
        "unrefreshable_features",
    )
    missing = [k for k in required if k not in g]
    assert not missing, f"global block missing keys: {missing}"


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


def test_config_values_equal_the_json():
    import config
    from forecasting.tuned_config import get_global
    g = get_global()
    assert config.SPIKE_THRESHOLD == float(g["spike_threshold_actual"])
    assert config.SPIKE_ALERT_PROB_THRESHOLD == float(g["spike_alert_prob_threshold"])
    assert config.EXCLUDED_FEATURES == g["zero_importance_features"] + g["unrefreshable_features"]
