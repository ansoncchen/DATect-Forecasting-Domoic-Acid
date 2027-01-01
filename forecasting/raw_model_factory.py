"""
Model factory for DATect raw forecasting.

Builders for the XGBoost, Random Forest and Ridge regressors.
"""

from __future__ import annotations

from typing import Optional

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

import config


def build_xgb_regressor(param_overrides: Optional[dict] = None) -> XGBRegressor:
    """
    Build an XGBoost regressor with config defaults.
    """
    base_params = dict(config.XGB_REGRESSION_PARAMS)
    params = {**base_params, **(param_overrides or {})}
    params.update(tree_method="hist", device="cpu")
    return XGBRegressor(**params, random_state=config.MODEL_SEED, verbosity=0)


def build_rf_regressor() -> RandomForestRegressor:
    """
    Build a Random Forest regressor with config defaults.
    """
    # One job: avoid nested parallelism with joblib
    return RandomForestRegressor(**config.RF_REGRESSION_PARAMS, n_jobs=1,
                                 random_state=config.MODEL_SEED)


def build_linear_regressor() -> Ridge:
    """Ridge regression for an interpretable baseline with regularization."""
    alpha = config.LINEAR_REGRESSION_ALPHA
    return Ridge(alpha=alpha, random_state=config.MODEL_SEED)
