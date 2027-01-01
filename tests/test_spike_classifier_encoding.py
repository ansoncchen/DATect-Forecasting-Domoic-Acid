"""The pooled spike classifier must score test rows on its own feature encoding.

It is trained on all sites' rows encoded by a pooled imputer/MinMax transformer.
Scoring a test row encoded by the per-site transformer (different scaling, site
feature subset, zero-filled gaps) silently skews the spike probability.
"""
import numpy as np
import pandas as pd
import pytest

from forecasting.raw_forecast_engine import RawForecastEngine


@pytest.mark.usefixtures("fast_models")
class TestPooledEncoding:
    def test_forecast_scores_the_row_the_pooled_transformer_encoded(self, monkeypatch):
        engine = RawForecastEngine()
        pooled, scored = [], []
        build = engine._build_pooled_spike_data
        predict = engine.classification_adapter.predict_spike_probability

        def spy_build(*args):
            X, y, transformer, columns = build(*args)
            encode = transformer.transform
            monkeypatch.setattr(transformer, "transform",
                                lambda row: pooled.append((X, encode(row))) or pooled[-1][1])
            return X, y, transformer, columns

        monkeypatch.setattr(engine, "_build_pooled_spike_data", spy_build)
        monkeypatch.setattr(engine.classification_adapter, "predict_spike_probability",
                            lambda result, X: scored.append(X) or predict(result, X))
        engine._point_forecast(
            {"date": pd.Timestamp("2020-06-08"), "site": "Copalis", "da_raw": np.nan},
            engine._load_feature_frame())

        (X_pooled, encoded), = pooled
        (received,) = scored
        assert list(received.columns) == list(X_pooled.columns)
        pd.testing.assert_frame_equal(received, encoded)
        assert received.notna().all().all()
