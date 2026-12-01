"""Forecast models: log-target Ridge baseline and XGBoost regressor, as sklearn Pipelines.

Both predict log1p(sales) and invert with expm1, so effects are multiplicative
(store x item x weekday x month) and forecasts never go below -1 (clipped to 0 when served).
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from usecases.forecast.features import calendar, linear_preprocessor


def _log_target(regressor) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def build_models(cfg: dict, y_train=None) -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            [("prep", linear_preprocessor()), ("reg", _log_target(Ridge(**cfg["models"]["ridge"])))]
        ),
        "xgboost": Pipeline(
            [
                ("prep", calendar()),
                ("reg", _log_target(XGBRegressor(random_state=0, n_jobs=-1, **cfg["models"]["xgboost"]))),
            ]
        ),
    }
