"""Forecasting models, from naive baselines to feature-engineered gradient boosting.

| name               | family      | idea                                                       |
|--------------------|-------------|------------------------------------------------------------|
| naive              | baseline    | next weeks = last observed week                             |
| historical_average | baseline    | mean of the last N weeks (the "simple historical average")  |
| seasonal_naive     | baseline    | same week last year (falls back to historical average)      |
| ets                | statistical | damped-trend exponential smoothing, fitted per SKU          |
| ridge              | linear ML   | global linear model on engineered features                  |
| random_forest      | ML          | global bagged trees on engineered features                  |
| xgboost_lags_only  | ML          | gradient boosting on lag features only (ablation)           |
| xgboost            | ML          | gradient boosting on the full feature set                   |
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBRegressor

MODEL_FAMILY = {
    "naive": "baseline", "historical_average": "baseline", "seasonal_naive": "baseline",
    "ets": "statistical", "ridge": "linear", "random_forest": "ml", "xgboost_lags_only": "ml", "xgboost": "ml",
}
ML_FEATURE_SET = {"ridge": "full", "random_forest": "full", "xgboost_lags_only": "lags_only", "xgboost": "full"}
BASELINES = ("naive", "historical_average", "seasonal_naive")


def baseline_predict(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Baselines are read straight from the leakage-safe origin features."""
    if name == "naive":
        return rows["lag_1"].to_numpy()
    if name == "historical_average":
        return rows["hist_avg"].to_numpy()
    if name == "seasonal_naive":
        return rows["last_year"].to_numpy()  # already falls back to hist_avg without a year of history
    raise ValueError(name)


def ets_forecast(history: np.ndarray, horizon: int, fit_window: int) -> np.ndarray:
    """Damped additive-trend exponential smoothing on the most recent `fit_window` weeks.
    Seasonality is left to the seasonal-naive and ML models: estimating a 52-week seasonal ETS
    needs two full years per SKU, which most SKUs do not have at early backtest origins."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(history[-fit_window:], float)
    fallback = np.repeat(y[-12:].mean() if len(y) else 0.0, horizon)
    if len(y) < 12 or y.sum() == 0:
        return fallback
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated").fit()
            f = np.asarray(fit.forecast(horizon))
        if not np.all(np.isfinite(f)):
            return fallback
        return np.clip(f, 0, None)
    except (ValueError, np.linalg.LinAlgError):
        return fallback


def _signed_log1p(x):
    """Compress heavy right tails so a linear model is not driven by a few extreme demand ratios."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_ml_model(name: str, cfg: dict):
    seed = cfg["seed"]
    fc = cfg["forecasting"]
    if name == "ridge":
        return Pipeline([("slog", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
                         ("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    if name == "random_forest":
        return RandomForestRegressor(**fc["random_forest"], n_jobs=-1, random_state=seed)
    if name in ("xgboost", "xgboost_lags_only"):
        return XGBRegressor(**fc["xgboost"], objective="reg:squarederror", tree_method="hist", n_jobs=-1,
                            random_state=seed)
    raise ValueError(name)


def feature_importance(model, features: list[str]) -> pd.Series | None:
    est = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=features).sort_values(ascending=False)
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(est.coef_), index=features).sort_values(ascending=False)
    return None
