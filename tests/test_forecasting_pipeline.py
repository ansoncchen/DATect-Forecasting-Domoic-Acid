"""
Integration tests for the core DATect forecasting pipeline and OAD feature integration.

Verifies that the RawForecastEngine can initialize successfully, build features
from raw and processed datasets, handle OAD features cleanly without leakage,
and generate regression predictions and their risk categories correctly.
"""

import inspect
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent

from forecasting import ForecastEngine
from forecasting.raw_data_forecaster import load_raw_da_measurements
from forecasting.raw_forecast_engine import _measurements_with_history


@pytest.mark.usefixtures("fast_models")
class TestForecastingPipeline:
    test_sample_fraction = 0.002

    @classmethod
    def setup_class(cls):
        # Verify processed parquet exists before running integration tests
        cls.parquet_path = _REPO_ROOT / "data" / "processed" / "final_output.parquet"
        assert cls.parquet_path.exists(), "Processed final_output.parquet must exist for integration tests"
        cls.engine = ForecastEngine(data_file=str(cls.parquet_path))

    def test_load_raw_measurements(self):
        """Verify raw DA measurements load correctly and site names are canonicalized."""
        df = load_raw_da_measurements()
        assert not df.empty
        assert "date" in df.columns
        assert "site" in df.columns
        assert "da_raw" in df.columns
        assert "Twin Harbors" in df["site"].unique()

    def test_raw_measurements_one_row_per_site_day(self):
        """Same-day samples collapse to their max, so the test target is not arbitrary."""
        df = load_raw_da_measurements()
        assert not df.duplicated(["site", "date"]).any()
        # gold-beach-da.csv has two samples on 2019-01-24: 0 and 190 ug/g
        day = df[(df["site"] == "Gold Beach") & (df["date"] == "2019-01-24")]
        assert day["da_raw"].tolist() == [190.0]

    def test_regression_forecast_ensemble(self):
        """Test end-to-end regression forecasting using the ML Ensemble."""
        # Pick a valid date from Twin Harbors where history exists
        forecast_date = "2018-06-11"
        site = "Twin Harbors"

        result = self.engine.generate_single_forecast(
            forecast_date=forecast_date,
            site=site,
            task="regression",
            model_type="ensemble"
        )

        assert result is not None, f"Failed to generate forecast for {site} at {forecast_date}"
        assert "predicted_da" in result
        assert result["site"] == site
        assert result["task"] == "regression"
        assert result["model_type"] == "ensemble"

        # Verify ensemble weights are populated and sum to 1
        assert "ensemble_weights" in result
        assert len(result["ensemble_weights"]) == 3
        assert sum(result["ensemble_weights"]) == pytest.approx(1.0)

        # Verify all models made predictions
        assert "xgb_prediction" in result
        assert "rf_prediction" in result
        assert "naive_prediction" in result
        assert "ensemble_prediction" in result

        # The served forecast is the random forest alone, and the importances are its own
        assert tuple(result["ensemble_weights"]) == (0.0, 1.0, 0.0)
        assert result["ensemble_prediction"] == result["rf_prediction"]
        importance = result["feature_importance"]
        assert importance and sum(importance.values()) == pytest.approx(1.0)

    def test_forecast_uses_only_inputs_that_can_be_kept_current(self):
        """Every input is past DA or the calendar, whatever else the dataset holds."""
        used = self.engine.generate_single_forecast(
            forecast_date="2018-06-11", site="Newport",
            task="regression", model_type="ensemble",
        )["feature_importance"]
        calendar = {"sin_day_of_year", "cos_day_of_year", "month"}
        past_da = ("last_observed_da_raw", "weeks_since_last_spike", "raw_obs_roll_", "da_raw_prev_obs_")
        assert calendar < set(used)
        assert [name for name in set(used) - calendar if not name.startswith(past_da)] == []

    def test_importance_named_when_a_feature_has_no_values(self, monkeypatch):
        """The transformer drops an all-empty feature; the others keep their own names."""
        frame = self.engine._load_feature_frame().copy()
        frame["raw_obs_roll_std_12"] = np.nan
        monkeypatch.setattr(self.engine, "_feature_frame_cache", frame)
        result = self.engine.generate_single_forecast(
            forecast_date="2018-06-11", site="Newport",
            task="regression", model_type="ensemble",
        )
        importance = result["feature_importance"]
        assert "raw_obs_roll_std_12" not in importance and "raw_obs_roll_max_12" in importance
        assert sum(importance.values()) == pytest.approx(1.0)

    def test_leak_stops_the_run(self, monkeypatch):
        """A failed leak check must raise, not quietly drop the forecast."""
        import forecasting.raw_forecast_engine as engine_module

        def leak(*args):
            raise AssertionError("TEMPORAL LEAK")

        monkeypatch.setattr(engine_module, "_verify_no_data_leakage", leak)
        with pytest.raises(AssertionError, match="TEMPORAL LEAK"):
            self.engine.generate_single_forecast(
                forecast_date="2018-06-11", site="Newport",
                task="regression", model_type="ensemble",
            )

    def test_unknown_model_is_rejected(self):
        """A model_type no caller passes fails loudly instead of falling back to the ensemble."""
        for model_type in ("bogus", "threshold"):
            with pytest.raises(ValueError, match=f"Unknown model_type '{model_type}'"):
                self.engine.generate_single_forecast(
                            forecast_date="2018-06-11",
                    site="Newport",
                    task="regression",
                    model_type=model_type,
                )
            with pytest.raises(ValueError, match=f"Unknown model_type '{model_type}'"):
                self.engine.run_retrospective_evaluation(task="regression", model_type=model_type)

    def test_model_selection_has_no_catch_all(self, monkeypatch):
        """A model admitted by the whitelist but not handled by the selection chain
        raises instead of being served as the linear model."""
        from forecasting import raw_forecast_engine

        monkeypatch.setattr(raw_forecast_engine, "SUPPORTED_MODELS",
                            raw_forecast_engine.SUPPORTED_MODELS + ("unhandled",))
        with pytest.raises(ValueError, match="Unknown model_type 'unhandled'"):
            self.engine.generate_single_forecast(
                    forecast_date="2018-06-11",
                site="Newport",
                task="regression",
                model_type="unhandled",
            )

    def test_single_forecast_goes_through_the_point_function(self, monkeypatch):
        """The dashboard's forecast runs the per-point function the retrospective scores."""
        from forecasting.raw_forecast_engine import RawForecastEngine

        calls = []
        original = RawForecastEngine._point_forecast
        signature = inspect.signature(original)

        def spy(engine, *args, **kwargs):
            # bind, so the measurement is found however it is passed
            calls.append(signature.bind(engine, *args, **kwargs).arguments["raw_measurement"])
            return original(engine, *args, **kwargs)

        monkeypatch.setattr(RawForecastEngine, "_point_forecast", spy)
        result = self.engine.generate_single_forecast(
            forecast_date="2018-06-11",
            site="Newport",
            task="regression",
            model_type="ensemble",
        )

        assert result is not None
        assert len(calls) == 1
        assert calls[0]["site"] == "Newport"
        assert calls[0]["date"] == pd.Timestamp("2018-06-11")

    def test_single_forecast_trains_xgboost_on_one_thread(self, monkeypatch):
        """Every XGBoost model behind a single forecast (regressor and spike classifier)
        runs on one thread, as in the retrospective: with more threads the histogram
        sums can round differently, so the forecast would depend on the core count."""
        import xgboost

        from forecasting import raw_model_factory

        built = []

        def recording(cls):
            class Recording(cls):
                def __init__(self, **kwargs):
                    built.append((cls.__name__, kwargs.get("n_jobs")))
                    super().__init__(**kwargs)
            return Recording

        monkeypatch.setattr(raw_model_factory, "XGBRegressor", recording(xgboost.XGBRegressor))
        monkeypatch.setattr(xgboost, "XGBClassifier", recording(xgboost.XGBClassifier))
        result = self.engine.generate_single_forecast(
            forecast_date="2018-06-11",
            site="Newport",
            task="regression",
            model_type="ensemble",
        )

        assert result is not None
        assert {name for name, _ in built} == {"XGBRegressor", "XGBClassifier"}
        assert all(n_jobs == 1 for _, n_jobs in built), built

    def test_classification_task_is_rejected(self):
        """An unsupported task or model fails loudly instead of falling through to another."""
        for task, model_type, message in (("classification", "ensemble", "task 'classification'"),
                                          ("regression", "logistic", "'logistic'")):
            with pytest.raises(ValueError, match=message):
                self.engine.generate_single_forecast(
                            forecast_date="2018-06-11",
                    site="Twin Harbors",
                    task=task,
                    model_type=model_type,
                )
            with pytest.raises(ValueError, match=message):
                self.engine.run_retrospective_evaluation(task=task, model_type=model_type)

    def test_the_forest_raises_the_alert_not_xgboost(self, monkeypatch):
        """Forest 15, XGBoost 5, classifier quiet: the served forecast is above 12, so it alerts."""
        from forecasting import raw_forecast_engine

        class Fixed:
            def __init__(self, value):
                self.value = value

            def fit(self, X, y):
                self.feature_importances_ = np.ones(X.shape[1])

            def predict(self, X):
                return [self.value]

        monkeypatch.setattr(raw_forecast_engine, "build_rf_regressor", lambda: Fixed(15.0))
        monkeypatch.setattr(raw_forecast_engine, "build_xgb_regressor", lambda params: Fixed(5.0))
        monkeypatch.setattr(self.engine.classification_adapter, "predict_spike_probability",
                            lambda *args: 0.01)
        out = self.engine._point_forecast(
            {"date": pd.Timestamp("2018-06-11"), "site": "Newport", "da_raw": np.nan},
            self.engine._load_feature_frame())
        assert (out["predicted_da_rf"], out["predicted_da"]) == (15.0, 5.0)
        assert out["spike_probability"] == 0.01
        assert out["spike_alert"] is True

    def test_retrospective_columns_are_pinned(self):
        """The regression retrospective's columns, in order."""
        eval_df = self.engine.run_retrospective_evaluation(
            task="regression", model_type="ensemble", max_test_samples=3,
        )
        assert list(eval_df.columns) == [
            "date", "anchor_date", "site", "actual_da", "predicted_da", "predicted_da_rf",
            "naive_prediction", "predicted_da_linear", "training_samples", "feature_importance",
            "spike_probability", "spike_alert", "ensemble_prediction", "actual_category",
            "predicted_category",
        ]
        # The served forecast is the random forest alone
        assert (eval_df["predicted_da"] == eval_df["predicted_da_rf"]).all()
        assert (eval_df["ensemble_prediction"] == eval_df["predicted_da_rf"]).all()

    def test_spike_classifier_probability(self):
        """Verify that the dedicated spike binary classifier evaluates probability and triggers alerts."""
        forecast_date = "2018-06-11"
        site = "Twin Harbors"

        result = self.engine.generate_single_forecast(
            forecast_date=forecast_date,
            site=site,
            task="regression",
            model_type="ensemble"
        )

        assert "spike_probability" in result
        assert 0.0 <= result["spike_probability"] <= 1.0
        assert "spike_alert" in result
        assert isinstance(result["spike_alert"], bool)


def _site_days(rows):
    return set(zip(rows["site"], pd.to_datetime(rows["date"])))


def test_new_results_do_not_change_which_older_measurements_are_scored():
    """Every row of the committed all-years run is still scored, whatever is added after it."""
    raw = load_raw_da_measurements()
    committed = pd.read_parquet(_REPO_ROOT / "results" / "chronological" /
                                "chronological_regression_ensemble_20030101_20240101.parquet")
    scored = _site_days(_measurements_with_history(raw))
    assert _site_days(committed) <= scored

    old = raw[raw["date"] < "2023-12-01"]
    added = pd.concat([old.assign(date=old["date"] + pd.DateOffset(years=30)), raw], ignore_index=True)
    again = {day for day in _site_days(_measurements_with_history(added)) if day[1] <= raw["date"].max()}
    assert again == scored
    assert _site_days(_measurements_with_history(old)) == {d for d in scored if d[1] < pd.Timestamp("2023-12-01")}


def test_supported_models_are_pinned():
    """The engine admits exactly these models (``xgb`` is the eval scripts' alias for
    XGBoost); anything else, ``logistic`` included, is a ValueError."""
    from forecasting.raw_forecast_engine import SUPPORTED_MODELS, _require_regression

    assert SUPPORTED_MODELS == ("ensemble", "xgboost", "xgb", "rf", "naive", "linear")
    for model_type in SUPPORTED_MODELS:
        _require_regression("regression", model_type)
    with pytest.raises(ValueError, match="'logistic' was removed.*'linear'"):
        _require_regression("regression", "logistic")
    for model_type in ("threshold", "bogus", ""):
        with pytest.raises(ValueError, match="Unknown model_type"):
            _require_regression("regression", model_type)
