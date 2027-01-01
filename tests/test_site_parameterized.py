"""Every monitoring site: its OAD region and one forecast; every model once."""

from itertools import cycle
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent

from forecasting import ForecastEngine
from scripts.data.oad_features import SITE_TO_REGION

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
        cls.engine = ForecastEngine(data_file=str(cls.parquet_path))

    @pytest.mark.parametrize("site", SITES)
    def test_site_has_an_oad_region(self, site):
        assert isinstance(SITE_TO_REGION[site], str)

    def _forecast(self, site, date, model):
        result = self.engine.generate_single_forecast(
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
