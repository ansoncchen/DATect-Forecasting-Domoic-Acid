# DATect Forecasting Configuration
# Settings for data processing, modeling, and web interface
import os

# Data Sources and Paths

# Historical DA toxin measurement files
ORIGINAL_DA_FILES = {
    "twin-harbors": "./data/raw/da-input/twin-harbors-da.csv",
    "long-beach": "./data/raw/da-input/long-beach-da.csv",
    "quinault": "./data/raw/da-input/quinault-da.csv",
    "kalaloch": "./data/raw/da-input/kalaloch-da.csv",
    "copalis": "./data/raw/da-input/copalis-da.csv",
    "newport": "./data/raw/da-input/newport-da.csv",
    "gold-beach": "./data/raw/da-input/gold-beach-da.csv",
    "coos-bay": "./data/raw/da-input/coos-bay-da.csv",
    "clatsop-beach": "./data/raw/da-input/clatsop-beach-da.csv",
    "cannon-beach": "./data/raw/da-input/cannon-beach-da.csv"
}

# Pseudo-nitzschia cell count data files
ORIGINAL_PN_FILES = {
    "gold-beach-pn": "./data/raw/pn-input/gold-beach-pn.csv",
    "coos-bay-pn": "./data/raw/pn-input/coos-bay-pn.csv",
    "newport-pn": "./data/raw/pn-input/newport-pn.csv",
    "clatsop-beach-pn": "./data/raw/pn-input/clatsop-beach-pn.csv",
    "cannon-beach-pn": "./data/raw/pn-input/cannon-beach-pn.csv",
    "kalaloch-pn": "./data/raw/pn-input/kalaloch-pn.csv",
    "copalis-pn": "./data/raw/pn-input/copalis-pn.csv",
    "long-beach-pn": "./data/raw/pn-input/long-beach-pn.csv",
    "twin-harbors-pn": "./data/raw/pn-input/twin-harbors-pn.csv",
    "quinault-pn": "./data/raw/pn-input/quinault-pn.csv"
}

# Monitoring Sites

# Pacific Coast monitoring site coordinates [lat, lon]
SITES = {
    "Kalaloch": [47.58597, -124.37914],
    "Quinault": [47.28439, -124.23612],
    "Copalis": [47.10565, -124.1805],
    "Twin Harbors": [46.79202, -124.09969],
    "Long Beach": [46.55835, -124.06088],
    "Clatsop Beach": [46.028889, -123.917222],
    "Cannon Beach": [45.881944, -123.959444],
    "Newport": [44.6, -124.05],
    "Coos Bay": [43.376389, -124.237222],
    "Gold Beach": [42.377222, -124.414167]
}

# Date Ranges
START_DATE = "2003-01-01"
END_DATE = "2023-12-31"  # the satellite, climate, river and algae columns end here
# The committed toxin results and weekly rows end before this Monday. The daily update
# (live/) adds everything from it on.
DATASET_END = "2026-11-30"
# With an older last result than this, a forecast says too little: none is shown
MAX_RESULT_AGE_DAYS = 45

FINAL_OUTPUT_PATH = "./data/processed/final_output.parquet"

# Forecast Configuration

# Forecast Horizon Configuration
# Days from the anchor (the last day whose data a forecast may use) to the forecast date
FORECAST_HORIZON_DAYS = 7

# Tuned values are loaded from config/tuned_hyperparameters.json (single source of truth).
from forecasting.tuned_config import get_global as _get_tuned_global
_tuned = _get_tuned_global()

# XGBoost regression parameters (the competitor in the model comparison)
XGB_REGRESSION_PARAMS = dict(_tuned["xgb_base_params"])

# Model Performance
MIN_TRAINING_SAMPLES = 10
# Seed for choosing retrospective test points (evaluation scripts vary it per run).
RANDOM_SEED = 42
# Seed for every fitted model (XGBoost, Random Forest, Ridge, classifiers). Separate
# from RANDOM_SEED so a different sampling seed never changes how models train, and
# serial, joblib-parallel and distributed runs agree (worker processes re-import
# config, so a RANDOM_SEED patched in the parent never reached them anyway).
MODEL_SEED = 42

# Lag Feature Configuration

# Observation-order DA lags (the Nth most recent real measurement)
LAG_FEATURES = [1, 2, 3, 4]

# DA Category Configuration

# Risk categories as left-closed bins (pd.cut(..., right=False)): Low [0,5), Moderate [5,20),
# High [20,40), Extreme >= 40 μg/g. A value on a boundary belongs to the higher category.
DA_CATEGORY_BINS = [-float("inf"), 5, 20, 40, float("inf")]
DA_CATEGORY_LABELS = [0, 1, 2, 3]

# Spike Detection Configuration

SPIKE_THRESHOLD = float(_tuned["spike_threshold_actual"])  # DA >= 20 μg/g is a spike event
SPIKE_ALERT_PROB_THRESHOLD = float(_tuned["spike_alert_prob_threshold"])  # classifier operating point
SPIKE_REGRESSION_ALERT_THRESHOLD = float(_tuned["spike_regression_alert_threshold"])
# Dashboard alert levels: Quiet / Watch (the hybrid alert) / Warning (classifier >= this).
# Chosen on validation by the onset experiments; see the tuned JSON's provenance.
ALERT_WARNING_PROB_CUTOFF = float(_tuned["alert_warning_prob_cutoff"])

SPIKE_CLASSIFIER_PARAMS = dict(_tuned["spike_classifier_params"])
# Provide eval_metric default (not in JSON since it's a structural param, not a tunable)
SPIKE_CLASSIFIER_PARAMS.setdefault("eval_metric", "logloss")

# Scientific Methodology Configuration

# Ridge (linear competitor) regularization
LINEAR_REGRESSION_ALPHA = float(_tuned["linear_regression_alpha"])

# Biological Decay Interpolation Parameters
# Used for filling gaps in DA/PN measurements with exponential decay

# DA (Domoic Acid) parameters - conservative due to frequent zeros in data
# The decay fill treats each filled week as the start of the next gap, so a gap of any length
# decays continuously and *_MAX_GAP_WEEKS has no effect on the output; only weeks before a
# site's first measurement are filled with 0. Kept as-is so the dataset stays reproducible.
DA_MAX_GAP_WEEKS = 2  # Fill-chunk length in weeks (see note above)
DA_DECAY_RATE = 0.2   # Per week decay rate (half-life ~3.5 weeks)

# PN (Pseudo-nitzschia) parameters - more aggressive due to sparser data
PN_MAX_GAP_WEEKS = 4  # Fill-chunk length in weeks (see note above)
PN_DECAY_RATE = 0.3   # Per week decay rate (half-life ~2.3 weeks)


# =============================================================================
# RAW DATA PIPELINE CONFIGURATION
# Parameters for the raw-data ensemble forecasting pipeline.
# =============================================================================

# Random forest: the served model at every beach (docs/FORECAST_EXPERIMENTS.md §3c)
RF_REGRESSION_PARAMS = dict(_tuned["rf_base_params"])

# Training-row switches (env vars, for comparisons and to reproduce earlier numbers)
USE_INTERPOLATED_TRAINING = os.environ.get("DATECT_USE_INTERPOLATED_TRAINING", "true").lower() == "true"
# A training row must have a last known DA value, as every forecast row does. The weeks up
# to a beach's first measurement have none: their history features are empty, the imputer
# fills them with the median, and the first measured week (60-140 ug/g at eight beaches)
# then passes for a quiet one. "false" restores those rows to reproduce earlier numbers.
TRAIN_REQUIRE_HISTORY = os.environ.get("DATECT_TRAIN_REQUIRE_HISTORY", "true").lower() == "true"

# Monotonic constraints on persistence features (XGBoost only)
# Prevents learning physically implausible relationships (e.g. higher recent DA → lower forecast)
# Especially valuable at small-N Oregon sites where overfitting is likely.
# +1 = strictly non-decreasing, -1 = strictly non-increasing, 0 = unconstrained
MONOTONIC_FEATURE_CONSTRAINTS: dict = {
    "last_observed_da_raw": 1,       # More recent DA → higher or equal forecast
    "raw_obs_roll_max_4": 1,         # Higher 4-week max → higher or equal forecast
    "raw_obs_roll_mean_4": 1,        # Higher 4-week mean → higher or equal forecast
}

# Parallelization
ENABLE_PARALLEL = True
N_JOBS = -1                      # Use all cores (-1)

# Fraction of per-site raw measurements sampled as test points for retrospective
TEST_SAMPLE_FRACTION = 0.20

# History requirement: anchor must have >= this fraction of site's total history
HISTORY_REQUIREMENT_FRACTION = 0.33
# ... of its measurements before this date: fixed, so adding new results never changes
# which older measurements are scored
HISTORY_TOTAL_BEFORE = "2023-12-01"

# Columns of the dataset the models do not use, from tuned_hyperparameters.json (reasons in
# its provenance block): inputs whose removal changed nothing, and inputs that cannot be kept
# current. What is left is past DA and the calendar.
EXCLUDED_FEATURES = list(_tuned["zero_importance_features"]) + list(_tuned["unrefreshable_features"])
# Env override: leave out extra features (comma-separated)
_extra_drop = os.environ.get("DATECT_EXTRA_DROP_FEATURES", "")
if _extra_drop:
    EXCLUDED_FEATURES += [f.strip() for f in _extra_drop.split(",") if f.strip()]

# Minimum test date (early lower bound; per-site history fraction is the real filter)
MIN_TEST_DATE = "2003-01-01"

# Temporal holdout: the same window everywhere (paper, tuned JSON eval_windows, eval scripts),
# 2022-01-01 onward. eval_paper_metrics.py --temporal-holdout keeps test points dated on or after
# TEMPORAL_HOLDOUT_CUTOFF; training still uses all data before each anchor date.
from forecasting.tuned_config import get_eval_windows as _get_eval_windows
TEMPORAL_HOLDOUT_CUTOFF = os.environ.get(
    "DATECT_TEMPORAL_HOLDOUT_CUTOFF",
    _get_eval_windows()["holdout_start"],
)
