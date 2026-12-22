"""
Regression tests for forecasting/tuned_config.py — the JSON loader that
backs the single-source-of-truth refactor (2026-05-23).

Any future change that breaks these contracts will surface immediately
rather than silently corrupting per-site model behavior.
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
                "eval_windows", "provenance", "global", "per_site"):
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
        "prediction_clip_q_default", "zero_importance_features",
    )
    missing = [k for k in required if k not in g]
    assert not missing, f"global block missing keys: {missing}"


# --------------------------------------------------------------------------
# Per-site contract
# --------------------------------------------------------------------------

EXPECTED_SITES = {
    "Cannon Beach", "Clatsop Beach", "Coos Bay", "Copalis", "Gold Beach",
    "Kalaloch", "Long Beach", "Newport", "Quinault", "Twin Harbors",
}


def test_per_site_has_all_10_sites():
    """JSON must define configs for exactly the 10 PNW monitoring sites."""
    from forecasting.tuned_config import get_per_site
    sites = set(get_per_site().keys())
    assert sites == EXPECTED_SITES, (
        f"Site mismatch — got {sites}, expected {EXPECTED_SITES}"
    )


def test_per_site_required_fields():
    """Every per-site config must contain the standard 6 fields."""
    from forecasting.tuned_config import get_per_site
    required = ("xgb_params", "rf_params", "feature_subset",
                "ensemble_weights", "prediction_clip_q", "prediction_clip_max")
    for site, cfg in get_per_site().items():
        missing = [k for k in required if k not in cfg]
        assert not missing, f"{site} missing keys: {missing}"


def test_per_anchor_tuning_is_gone():
    """Per-anchor XGB tuning was off by default and unreachable (every effective
    grid had 2-4 entries), so its switch, its code and its grids are removed."""
    import config
    from forecasting.raw_forecast_engine import RawForecastEngine
    from forecasting.tuned_config import get_global, get_per_site

    for name in ("PER_ANCHOR_TUNING", "MIN_TRAINING_FOR_TUNING", "PARAM_GRID",
                 "CALIBRATION_FRACTION", "MAX_CALIBRATION_ROWS", "MIN_TUNING_SAMPLES"):
        assert not hasattr(config, name), f"config.{name} should be gone"
    assert not hasattr(RawForecastEngine, "_tune_xgb_params")
    assert not hasattr(RawForecastEngine, "_run_single_retrospective")
    with_grid = [site for site, cfg in get_per_site().items() if "param_grid" in cfg]
    assert not with_grid, f"site blocks still carry param_grid: {with_grid}"
    stale = [k for k in ("param_grid", "per_anchor_tuning", "min_training_for_tuning",
                         "calibration_fraction", "max_calibration_rows",
                         "min_tuning_samples") if k in get_global()]
    assert not stale, f"global block still carries tuning keys: {stale}"


def test_ensemble_weights_normalized():
    """Each site's ensemble_weights must sum to 1.0 (XGB + RF + naive)."""
    from forecasting.tuned_config import get_per_site
    for site, cfg in get_per_site().items():
        w = cfg["ensemble_weights"]
        assert len(w) == 3, f"{site}: expected 3-tuple weights, got {len(w)}"
        s = sum(w)
        assert abs(s - 1.0) < 1e-6, f"{site}: weights sum to {s}, not 1.0"


def test_ensemble_weights_returned_as_tuple():
    """Runtime expects tuple (not list) for unpacking via index access."""
    from forecasting.tuned_config import get_per_site
    for site, cfg in get_per_site().items():
        w = cfg["ensemble_weights"]
        assert isinstance(w, tuple), (
            f"{site}: ensemble_weights is {type(w).__name__}, expected tuple "
            "(loader must convert list→tuple at load time per CLAUDE.md gotcha)"
        )


def test_prediction_clip_q_in_valid_range():
    """clip_q must be a probability in (0, 1] or None."""
    from forecasting.tuned_config import get_per_site
    for site, cfg in get_per_site().items():
        q = cfg.get("prediction_clip_q")
        if q is None:
            continue
        assert 0.0 < q <= 1.0, f"{site}: clip_q = {q} out of (0, 1]"


# --------------------------------------------------------------------------
# Grid-search winners: the JSON and the runtime dict must match this snapshot
# --------------------------------------------------------------------------

# Expected per-site grid-winner configs as of the 2026-05-23 leak-free CV.
# These came directly from results/tuning_provenance/grid_search_results/*_summary.json
# and were promoted to config/tuned_hyperparameters.json in commit cdc2a32c.
# If a future grid search produces different winners, update both this
# fixture AND the JSON in the same commit.
# The clip quantiles the search chose were later removed (null everywhere):
# they were quantiles of mostly gap-filled targets and cost R² in every window.
EXPECTED_GRID_WINNERS = {
    "Cannon Beach":  {"ensemble_weights": (0.00, 1.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Clatsop Beach": {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Coos Bay":      {"ensemble_weights": (0.00, 1.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Copalis":       {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Gold Beach":    {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Kalaloch":      {"ensemble_weights": (0.00, 1.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Long Beach":    {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Newport":       {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Quinault":      {"ensemble_weights": (1.00, 0.00, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
    "Twin Harbors":  {"ensemble_weights": (0.25, 0.75, 0.00), "prediction_clip_q": None, "prediction_clip_max": None},
}


def test_grid_winners_match_loaded_json():
    """JSON must contain the snapshot of grid-winner overrides."""
    from forecasting.tuned_config import get_per_site
    sites = get_per_site()
    for site, expected in EXPECTED_GRID_WINNERS.items():
        actual = sites[site]
        for key, exp_val in expected.items():
            act_val = actual[key]
            assert act_val == exp_val, (
                f"{site}.{key}: expected {exp_val}, got {act_val}. "
                "If grid search has been re-run, update EXPECTED_GRID_WINNERS in this test."
            )


def test_grid_winners_apply_to_runtime_dict(fresh_import):
    """per_site_models.SITE_SPECIFIC_CONFIGS must reflect the JSON winners."""
    # Re-import from the JSON to bypass any cached state
    fresh_import(lambda name: "per_site_models" in name or "tuned_config" in name)
    from forecasting.per_site_models import SITE_SPECIFIC_CONFIGS
    for site, expected in EXPECTED_GRID_WINNERS.items():
        cfg = SITE_SPECIFIC_CONFIGS[site]
        for key, exp_val in expected.items():
            act_val = cfg[key]
            assert act_val == exp_val, (
                f"Runtime {site}.{key}: expected {exp_val}, got {act_val}. "
                "Likely cause: per_site_models.py was hand-edited and drifted "
                "from config/tuned_hyperparameters.json."
            )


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


def test_per_site_models_loads_from_json(fresh_import):
    """per_site_models.SITE_SPECIFIC_CONFIGS comes from the JSON loader."""
    fresh_import(lambda name: "per_site_models" in name or "tuned_config" in name)
    from forecasting.per_site_models import SITE_SPECIFIC_CONFIGS
    from forecasting.tuned_config import get_per_site
    json_sites = get_per_site()
    for site in EXPECTED_SITES:
        assert site in SITE_SPECIFIC_CONFIGS, f"{site} not in SITE_SPECIFIC_CONFIGS"
        # ensemble_weights must round-trip exactly
        assert SITE_SPECIFIC_CONFIGS[site]["ensemble_weights"] == json_sites[site]["ensemble_weights"]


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
