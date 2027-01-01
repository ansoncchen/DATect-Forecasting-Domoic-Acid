"""
Raw-Data Forecast Engine
========================

One random forest with shared settings at every beach forecasts domoic acid a week
ahead; ``model_type="ensemble"`` is its name in the API, the store and the result files.
Each forecast also fits XGBoost and Ridge on the same features (competitors) and the
pooled XGBoost spike classifier behind the alert, and reads the last measured value
(the persistence baseline). Training sees only weeks that end by the anchor.

The engine computes no prediction interval: the dashboard's uncertainty is the
conformal error band (``backend/band.py``).
"""

from __future__ import annotations

import functools
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

import config
from .raw_data_forecaster import (
    load_raw_da_measurements,
    aggregate_raw_to_weekly,
    build_raw_feature_frame,
    get_site_anchor_row,
    get_site_training_frame,
    recompute_test_row_persistence_features,
    WEEK_END_OFFSET,
    week_complete_by,
)
from .raw_model_factory import (
    build_xgb_regressor,
    build_rf_regressor,
    build_linear_regressor,
)
from .feature_utils import add_temporal_features, create_transformer
from .classification_adapter import ClassificationAdapter

logger = logging.getLogger(__name__)

# Never model inputs: keys, the targets and the gap-fill marker
NON_FEATURE_COLUMNS = ["date", "site", "da_raw", "da", "_is_interpolated"]


def _quiet_warnings(fn):
    """Silence third-party (sklearn/xgboost/pandas) warnings during model fitting only,
    not for the whole process."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Helpers: supported requests; leakage verification; test-point choice
# ---------------------------------------------------------------------------

# The model_type values callers pass: the API and the store builder (ensemble,
# xgboost, rf, naive, linear) and the eval scripts ("xgb", an alias for xgboost).
SUPPORTED_MODELS = ("ensemble", "xgboost", "xgb", "rf", "naive", "linear")


def _require_regression(task: str, model_type: str) -> None:
    """The engine forecasts DA levels only, with one of ``SUPPORTED_MODELS``; anything
    else fails here instead of falling through to another model."""
    if task != "regression":
        raise ValueError(f"Unknown task '{task}': the engine supports 'regression' only")
    if model_type == "logistic":
        raise ValueError("model_type 'logistic' was removed with the 4-category classifier; "
                         "the linear competitor is 'linear' (Ridge)")
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model_type '{model_type}': the engine supports "
                         + ", ".join(f"'{m}'" for m in SUPPORTED_MODELS) + " only")


def _verify_no_data_leakage(train_data, test_date, anchor_date):
    """Assert no training week extends past the anchor date."""
    anchor = pd.Timestamp(anchor_date)
    last_week_end = train_data["date"].max() + WEEK_END_OFFSET
    if last_week_end > anchor:
        raise AssertionError(
            f"TEMPORAL LEAK: training week ending {last_week_end.date()} "
            f"is after anchor {anchor.date()}"
        )
    test = pd.Timestamp(test_date)
    if test <= anchor:
        raise AssertionError(
            f"TEMPORAL LEAK: test_date {test.date()} <= anchor {anchor.date()}"
        )


def _measurements_with_history(raw_data: pd.DataFrame) -> pd.DataFrame:
    """The measurements an evaluation may score: by the anchor, the site already had
    HISTORY_REQUIREMENT_FRACTION of its measurements dated before HISTORY_TOTAL_BEFORE."""
    raw_data = raw_data.sort_values(["site", "date"])
    kept = []
    for _, dates in raw_data.groupby("site")["date"]:
        total = int((dates < pd.Timestamp(config.HISTORY_TOTAL_BEFORE)).sum())
        required = max(int(np.ceil(config.HISTORY_REQUIREMENT_FRACTION * total)),
                       config.MIN_TRAINING_SAMPLES)
        anchors = dates - pd.Timedelta(days=config.FORECAST_HORIZON_DAYS)
        n_history = np.searchsorted(dates.to_numpy(), anchors.to_numpy(), side="right")
        kept.append(dates.index[n_history >= required])
    return raw_data.loc[np.concatenate(kept)]


class RawForecastEngine:
    """Leak-free domoic acid forecasts: ``generate_single_forecast`` for one site and
    date, ``run_retrospective_evaluation`` over past measurements."""

    def __init__(self, data_file=None):
        logger.info("Initializing RawForecastEngine")
        self.data_file = data_file or config.FINAL_OUTPUT_PATH
        self._feature_frame_cache: Optional[pd.DataFrame] = None
        self._raw_data_cache: Optional[pd.DataFrame] = None

        self.classification_adapter = ClassificationAdapter()

        self.min_training_samples = max(
            1, int(config.MIN_TRAINING_SAMPLES)
        )
        self.random_seed = config.RANDOM_SEED

        logger.info("RawForecastEngine initialization completed")

    # ------------------------------------------------------------------
    # Data loading & caching
    # ------------------------------------------------------------------

    def _load_feature_frame(self) -> pd.DataFrame:
        """Build (or return cached) feature frame from raw + processed data."""
        if self._feature_frame_cache is not None:
            return self._feature_frame_cache

        logger.info("Building feature frame from raw + processed data")

        processed = pd.read_parquet(self.data_file)
        processed["date"] = pd.to_datetime(processed["date"])
        processed = processed.sort_values(["site", "date"]).reset_index(drop=True)

        raw_df = load_raw_da_measurements()
        self._raw_data_cache = raw_df

        processed = add_temporal_features(processed)

        raw_weekly = aggregate_raw_to_weekly(raw_df)
        feature_frame = build_raw_feature_frame(processed, raw_weekly)

        self._feature_frame_cache = feature_frame
        logger.info(
            "Feature frame built: %d rows, %d columns",
            len(feature_frame),
            len(feature_frame.columns),
        )
        return feature_frame

    def _observations_up_to(self, site: str, anchor_date: pd.Timestamp) -> pd.DataFrame:
        """Real DA measurements at ``site`` dated on or before ``anchor_date``
        (one per day), sorted by date: the source of persistence features and
        the naive baseline, at daily rather than weekly resolution."""
        if self._raw_data_cache is None:
            self._raw_data_cache = load_raw_da_measurements()
        raw = self._raw_data_cache
        obs = raw[(raw["site"] == site) & (pd.to_datetime(raw["date"]) <= anchor_date)].copy()
        obs["date"] = pd.to_datetime(obs["date"])
        return obs.sort_values("date")

    # ------------------------------------------------------------------
    # Pooled cross-site training data for spike classifier
    # ------------------------------------------------------------------

    def _build_pooled_spike_data(
        self,
        feature_frame: pd.DataFrame,
        anchor_date: pd.Timestamp,
    ):
        """Build pooled ALL-SITE training data for the spike binary classifier.

        Uses data from every site up to *anchor_date* (temporal integrity),
        keeping only rows with real ``da_raw`` measurements.

        Returns ``(X_pooled, y_da_raw, transformer, columns)``: the fitted
        pooled transformer and its input columns must also be used to encode
        the test row, so it is scored on the scale the classifier was trained
        on. Returns four Nones if there is too little data.
        """
        anchor_date = pd.Timestamp(anchor_date)
        all_train = feature_frame[week_complete_by(feature_frame["date"], anchor_date)].copy()

        # Only real measurements — can't define "spike" from interpolated DA
        all_train = all_train[all_train["da_raw"].notna()].copy()
        if len(all_train) < 30:
            return None, None, None, None

        y_raw = all_train["da_raw"].astype(float).copy()

        drop_cols = NON_FEATURE_COLUMNS + list(config.EXCLUDED_FEATURES)
        transformer, X_pooled = create_transformer(all_train, drop_cols)
        columns = list(X_pooled.columns)
        X_pooled = transformer.fit_transform(X_pooled)

        return X_pooled, y_raw, transformer, columns

    # ------------------------------------------------------------------
    # Single forecast (realtime)
    # ------------------------------------------------------------------

    @_quiet_warnings
    def generate_single_forecast(
        self,
        forecast_date,
        site: str,
        task: str,
        model_type: str,
    ) -> Optional[dict]:
        """
        Generate a single forecast for a specific date and site.

        Point predictions come from ``_point_forecast``, the same per-point
        function the retrospective evaluation scores, so the dashboard shows the
        evaluated system. This method adds what only the UI needs: the selected
        model's prediction, every model's value, the risk category and the
        spike alert. It computes no interval (the API adds the conformal band).

        Parameters
        ----------
        forecast_date : date-like
            Date to forecast for.
        site : str
            Monitoring site name.
        task : str
            ``"regression"``, the only task; anything else raises ``ValueError``.
        model_type : str
            One of ``SUPPORTED_MODELS``: ``"ensemble"``, ``"xgboost"`` (alias
            ``"xgb"``), ``"rf"``, ``"naive"`` or ``"linear"``; anything else
            raises ``ValueError``.

        Returns
        -------
        dict or None
        """
        _require_regression(task, model_type)
        forecast_date = pd.Timestamp(forecast_date)
        feature_frame = self._load_feature_frame()

        core = self._point_forecast(
            {"date": forecast_date, "site": site, "da_raw": np.nan}, feature_frame
        )
        if core is None:
            logger.warning("Insufficient data for a %s forecast on %s", site, forecast_date.date())
            return None

        xgb_prediction = core["predicted_da"]
        rf_prediction = core["predicted_da_rf"]
        naive_prediction = core["naive_prediction"]
        linear_prediction = core["predicted_da_linear"]

        # Choose which prediction to expose as primary (_require_regression admits
        # only SUPPORTED_MODELS)
        if model_type in ("ensemble", "rf"):
            primary_prediction = rf_prediction
        elif model_type in ("xgboost", "xgb"):
            primary_prediction = xgb_prediction
        elif model_type == "naive":
            primary_prediction = naive_prediction
        elif model_type == "linear":
            primary_prediction = linear_prediction
        else:
            raise ValueError(f"Unknown model_type '{model_type}': the engine supports "
                             + ", ".join(f"'{m}'" for m in SUPPORTED_MODELS) + " only")

        result = {
            "forecast_date": forecast_date,
            "anchor_date": core["anchor_date"],
            "site": site,
            "task": task,
            "model_type": model_type,
            "training_samples": core["training_samples"],
            "predicted_da": float(primary_prediction),
            "feature_importance": core["feature_importance"],
            # Every model's value. The ensemble is the random forest alone; its name and
            # weights (xgb, rf, naive) stay so stored rows and the API keep their format.
            "naive_prediction": float(naive_prediction),
            "xgb_prediction": float(xgb_prediction),
            "rf_prediction": float(rf_prediction),
            "ensemble_prediction": float(rf_prediction),
            "ensemble_weights": [0.0, 1.0, 0.0],
        }

        # Risk category of the selected prediction (left-closed bins)
        result["predicted_category"] = (
            self.classification_adapter.threshold_classify(primary_prediction)
        )

        # --- Spike alert: the evaluated hybrid rule (pooled classifier OR forecast >= alert) ---
        if core["spike_probability"] is not None:
            result["spike_probability"] = core["spike_probability"]
            result["spike_alert"] = bool(core["spike_alert"])
        elif core["spike_alert"]:
            result["spike_alert"] = True

        return result

    # ------------------------------------------------------------------
    # Retrospective evaluation
    # ------------------------------------------------------------------

    @_quiet_warnings
    def run_retrospective_evaluation(
        self,
        task: str = "regression",
        model_type: str = "ensemble",
        max_test_samples: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Run leak-free retrospective evaluation on raw DA measurements.

        Returns DataFrame with columns matching the API's expected
        canonical keys: ``date``, ``site``, ``anchor_date``, ``actual_da``,
        ``predicted_da``, ``actual_category``, ``predicted_category``.

        If *max_test_samples* is set, the per-site draw is subsampled to at
        most that many rows (after concatenation), for quick smoke tests.

        Only ``task="regression"`` exists; another task, or a ``model_type``
        outside ``SUPPORTED_MODELS`` (``"logistic"`` included), raises
        ``ValueError``.
        """
        _require_regression(task, model_type)
        logger.info("Running LEAK-FREE %s evaluation with %s", task, model_type)

        feature_frame = self._load_feature_frame()
        raw_data = self._raw_data_cache

        site_total_counts = raw_data.groupby("site")["date"].size().to_dict()
        valid_df = _measurements_with_history(raw_data)
        if valid_df.empty:
            logger.warning("No valid test samples found")
            return None

        # Per-site sampling (~20% of total raw measurements)
        rng = np.random.RandomState(self.random_seed)
        sampled_rows = []
        for site, site_df in valid_df.groupby("site"):
            site_df = site_df.sort_values("date")
            n_candidates = len(site_df)
            total_site = site_total_counts.get(site, n_candidates)
            test_frac = config.TEST_SAMPLE_FRACTION
            target = min(int(np.ceil(test_frac * total_site)), n_candidates)
            if target <= 0:
                continue
            idx = rng.choice(n_candidates, size=target, replace=False)
            sampled_rows.append(site_df.iloc[idx])

        if not sampled_rows:
            logger.warning("Per-site sampling produced no samples")
            return None

        test_samples = pd.concat(sampled_rows, ignore_index=True)
        if max_test_samples is not None and len(test_samples) > max_test_samples:
            test_samples = test_samples.sample(
                n=max_test_samples,
                random_state=self.random_seed,
            ).reset_index(drop=True)
        logger.info("Selected %d test measurements for retrospective", len(test_samples))

        sample_rows = [
            {"date": row["date"], "site": row["site"], "da_raw": row["da_raw"]}
            for _, row in test_samples.iterrows()
        ]

        results = Parallel(n_jobs=config.N_JOBS)(
            delayed(self._point_forecast)(row, feature_frame)
            for row in tqdm(sample_rows, desc="Retrospective", unit="sample")
        )
        n_processed = len(results)
        results = [r for r in results if r is not None]

        if not results:
            logger.warning("No successful retrospective predictions")
            return None

        if len(results) < n_processed:
            logger.warning("Retrospective: %d of %d samples had too little data for a forecast",
                           n_processed - len(results), n_processed)

        results_df = pd.DataFrame(results)

        # The ensemble is the random forest alone (docs/FORECAST_EXPERIMENTS.md §3c)
        results_df["ensemble_prediction"] = results_df["predicted_da_rf"]

        results_df = results_df.rename(columns={"actual_da_raw": "actual_da", "test_date": "date"})

        results_df["actual_category"] = self.classification_adapter.threshold_classify_series(
            results_df["actual_da"]
        )
        # Report the requested model; _point_forecast's predicted_da is XGBoost's
        column = {"naive": "naive_prediction", "linear": "predicted_da_linear",
                  "rf": "predicted_da_rf", "ensemble": "ensemble_prediction"}.get(model_type)
        if column:
            results_df["predicted_da"] = results_df[column]
        results_df["predicted_category"] = self.classification_adapter.threshold_classify_series(
            results_df["predicted_da"]
        )

        return results_df.sort_values(["date", "site"])

    @_quiet_warnings
    def _point_forecast(
        self,
        raw_measurement: dict,
        feature_frame: pd.DataFrame,
    ) -> Optional[dict]:
        """
        One leak-free forecast for one site and date: the function every caller uses.

        The retrospective evaluation and the dashboard's single forecast both come here,
        so the dashboard shows the models the reported numbers score.
        ``training_samples`` is the number of training rows. None means too little data
        (no training rows, no recent environmental row, or no measurement).
        """
        test_date = raw_measurement["date"]
        site = raw_measurement["site"]
        actual_da = raw_measurement["da_raw"]

        forecast_horizon = config.FORECAST_HORIZON_DAYS
        anchor_date = test_date - pd.Timedelta(days=forecast_horizon)

        train_data = get_site_training_frame(
            feature_frame, site, anchor_date, self.min_training_samples
        )
        if train_data is None:
            return None

        test_row = get_site_anchor_row(
            feature_frame, site, test_date, anchor_date, max_date_diff_days=28
        )
        if test_row is None:
            return None

        # Persistence features from real measurements dated on or before the anchor
        observations = self._observations_up_to(site, anchor_date)
        if observations.empty:
            return None
        test_row = recompute_test_row_persistence_features(
            test_row, observations, config.SPIKE_THRESHOLD
        )

        test_row = add_temporal_features(test_row)  # its date is now the test date

        drop_cols = NON_FEATURE_COLUMNS + list(config.EXCLUDED_FEATURES)

        _verify_no_data_leakage(train_data, test_date, anchor_date)

        transformer, X_train = create_transformer(train_data, drop_cols)
        y_train = train_data["da_raw"].astype(float).copy()
        X_train_processed = transformer.fit_transform(X_train)

        X_test = test_row.drop(columns=drop_cols, errors="ignore")
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
        X_test_processed = transformer.transform(X_test)

        def _floor(value) -> float:
            return float(max(0.0, float(value)))

        # XGBoost, one thread: with more, the histogram sums can round differently, so a
        # forecast would depend on the machine's core count (16 threads changed one in 50
        # precomputed forecasts in the last float32 bit).
        xgb_params = {"n_jobs": 1}
        constraints = config.MONOTONIC_FEATURE_CONSTRAINTS
        mono_tuple = tuple(constraints.get(c, 0) for c in X_train_processed.columns)
        if any(mono_tuple):
            xgb_params["monotone_constraints"] = mono_tuple
        xgb_model = build_xgb_regressor(xgb_params)
        xgb_model.fit(X_train_processed, y_train)
        xgb_prediction = _floor(xgb_model.predict(X_test_processed)[0])

        # Random forest: the served forecast
        rf_model = build_rf_regressor()
        rf_model.fit(X_train_processed, y_train)
        rf_prediction = _floor(rf_model.predict(X_test_processed)[0])

        naive_prediction = float(observations["da_raw"].iloc[-1])

        linear_model = build_linear_regressor()
        linear_model.fit(X_train_processed, y_train)
        linear_prediction = _floor(linear_model.predict(X_test_processed)[0])

        # Feature importance of the served forecast (the random forest's own), named by the
        # columns it was fitted on: the transformer drops features with no training value
        # at all.
        feature_importance = {}
        total = np.asarray(rf_model.feature_importances_, dtype=float)
        if total.any():
            feature_importance = dict(zip(X_train_processed.columns.tolist(), total / total.sum()))

        # Hybrid alert: the pooled spike classifier or the forecast. With too little data
        # for the classifier, the forecast alone can raise it.
        regression_fires = rf_prediction >= config.SPIKE_REGRESSION_ALERT_THRESHOLD
        spike_prob = None
        spike_alert = True if regression_fires else None
        X_pooled, y_pooled, pooled_transformer, pooled_columns = (
            self._build_pooled_spike_data(feature_frame, anchor_date)
        )
        if X_pooled is not None:
            spike_result = self.classification_adapter.train_spike_binary_classifier(
                X_pooled, y_pooled, spike_threshold=config.SPIKE_THRESHOLD
            )
            if spike_result is not None:
                # Encode the test row with the pooled transformer the classifier
                # was trained on (not the site's own, whose scaling differs);
                # missing features get the pooled median.
                X_test_spike = pooled_transformer.transform(
                    test_row.reindex(columns=pooled_columns)
                )
                spike_prob = self.classification_adapter.predict_spike_probability(
                    spike_result, X_test_spike
                )
                spike_alert = spike_prob >= config.SPIKE_ALERT_PROB_THRESHOLD or regression_fires

        result = {
            "test_date": test_date,
            "anchor_date": anchor_date,
            "site": site,
            "actual_da_raw": actual_da,
            "predicted_da": xgb_prediction,
            "predicted_da_rf": rf_prediction,
            "naive_prediction": naive_prediction,
            "predicted_da_linear": linear_prediction,
            "training_samples": len(train_data),
            "feature_importance": feature_importance,
            "spike_probability": spike_prob,
            "spike_alert": spike_alert,
        }
        return result
