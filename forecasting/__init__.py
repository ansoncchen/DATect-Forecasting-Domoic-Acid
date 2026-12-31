"""
Domoic acid forecasting. ``ForecastEngine`` is the engine: one random forest serves
every beach, with XGBoost, Ridge and the last measured value as comparisons.

The public names are resolved lazily so that ``config.py`` can import
``forecasting.tuned_config`` without loading the engine (which itself imports
``config`` and would otherwise see a half-initialised module).
"""

__all__ = ['ForecastEngine']


def __getattr__(name):
    if name == 'ForecastEngine':
        from .raw_forecast_engine import RawForecastEngine
        return RawForecastEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
