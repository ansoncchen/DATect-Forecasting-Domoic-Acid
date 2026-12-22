"""Every monitoring site: its config, its charts and one forecast; every model once."""

from itertools import cycle
from pathlib import Path
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent

from forecasting import ForecastEngine
from forecasting.per_site_models import (
    get_site_config,
    get_site_ensemble_weights,
    get_site_clip_params,
    apply_site_xgb_params,
    apply_site_rf_params,
)
from forecasting.oad_features import SITE_TO_REGION
from backend.visualizations import (
    generate_correlation_heatmap,
    generate_sensitivity_analysis,
    generate_time_series_comparison,
    generate_spectral_analysis,
)

# All 10 canonical monitoring sites
SITES = [
    "Kalaloch", "Quinault", "Copalis", "Twin Harbors", "Long Beach",
    "Clatsop Beach", "Cannon Beach", "Newport", "Coos Bay", "Gold Beach"
]

DATES = ["2018-06-11", "2019-09-16", "2020-07-20", "2021-01-11"]
MODELS = ["ensemble", "xgboost", "rf", "naive", "linear"]


@pytest.mark.usefixtures("fast_models")
class TestSiteParameterized:
    test_sample_fraction = 0.001

    @classmethod
    def setup_class(cls):
        cls.parquet_path = _REPO_ROOT / "data" / "processed" / "final_output.parquet"
        assert cls.parquet_path.exists()
        
        # Load data once for all visualization tests
        cls.df = pd.read_parquet(cls.parquet_path)

        cls.engine = ForecastEngine(data_file=str(cls.parquet_path), validate_on_init=True)

    @pytest.mark.parametrize("site", SITES)
    def test_site_config(self, site):
        """Every site has a full config block, weights that sum to 1, safe clip bounds,
        mergeable model parameters and an OAD region."""
        cfg = get_site_config(site)
        assert isinstance(cfg, dict)
        for key in ("xgb_params", "rf_params", "feature_subset",
                    "ensemble_weights", "prediction_clip_q", "prediction_clip_max"):
            assert key in cfg

        w = get_site_ensemble_weights(site)
        assert len(w) == 3
        assert sum(w) == pytest.approx(1.0)

        q, max_val = get_site_clip_params(site)
        if q is not None:
            assert 0.0 < q <= 1.0
        assert max_val is None or max_val > 0

        xgb = apply_site_xgb_params({"learning_rate": 0.05, "n_estimators": 10}, site)
        assert isinstance(xgb, dict) and "learning_rate" in xgb
        rf = apply_site_rf_params({"max_depth": 6}, site)
        assert isinstance(rf, dict) and "max_depth" in rf

        assert isinstance(SITE_TO_REGION[site], str)

    @pytest.mark.parametrize("site", SITES)
    def test_generate_correlation_heatmap_for_site(self, site):
        """Verify correlation heatmaps generate safely for each site."""
        plot = generate_correlation_heatmap(self.df, site=site)
        assert "data" in plot
        assert "layout" in plot

    @pytest.mark.parametrize("site", SITES)
    def test_generate_sensitivity_for_site(self, site):
        """Verify sensitivity analysis generates safely for each site."""
        plots = generate_sensitivity_analysis(self.df, site=site)
        assert len(plots) >= 1
        assert "data" in plots[0]

    @pytest.mark.parametrize("site", SITES)
    def test_generate_time_series_for_site(self, site):
        """Verify time-series comparisons generate safely for each site."""
        plot = generate_time_series_comparison(self.df, site=site)
        assert "data" in plot
        assert "layout" in plot

    @pytest.mark.parametrize("site", SITES)
    def test_generate_spectral_for_site(self, site):
        """Verify spectral analysis handles site subsets gracefully."""
        plots = generate_spectral_analysis(self.df, site=site)
        # Returns either an empty list (if N < 20 for test slice) or list of plots
        assert isinstance(plots, list)

    def _forecast(self, site, date, model):
        result = self.engine.generate_single_forecast(
            data_path=str(self.parquet_path),
            forecast_date=date,
            site=site,
            task="regression",
            model_type=model,
        )
        # Every site has years of history before these 2018-2021 dates
        assert isinstance(result, dict)
        assert result["site"] == site
        assert result["task"] == "regression"
        assert "predicted_da" in result and result["predicted_category"] in (0, 1, 2, 3)
        return result

    @pytest.mark.parametrize("site, date", zip(SITES, cycle(DATES)))
    def test_forecast_for_site(self, site, date):
        """Every site gets a forecast; the sites take turns through the dates."""
        assert "naive_prediction" in self._forecast(site, date, "ensemble")

    @pytest.mark.parametrize("model", MODELS)
    def test_forecast_for_model(self, model):
        """Every model can be asked for. One site is enough: the engine fits them all
        whichever is asked, and the name only picks the prediction to report."""
        result = self._forecast("Newport", DATES[0], model)
        assert result["model_type"] == model
        part = {"ensemble": "ensemble_prediction", "xgboost": "xgb_prediction",
                "rf": "rf_prediction", "naive": "naive_prediction"}.get(model)
        if part:  # the result carries no separate Ridge value
            assert result["predicted_da"] == result[part]
        else:
            assert result["predicted_da"] >= 0
