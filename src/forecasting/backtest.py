"""Rolling-origin (walk-forward) backtest.

At every origin week o in the test window each model forecasts weeks o+1..o+H using only data up
to o. ML models are re-trained every `retrain_every` weeks on all rows whose *target* week is <= o,
so no future information leaks into training. The same forecasts drive the inventory simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.features.demand import feature_sets
from src.forecasting.models import (BASELINES, ML_FEATURE_SET, baseline_predict, ets_forecast, feature_importance,
                                    make_ml_model)
from src.utils import get_logger

log = get_logger(__name__)
KEY = ["sku", "origin", "h", "target_week"]


@dataclass
class BacktestResult:
    forecasts: pd.DataFrame          # backtest: model, sku, origin, h, target_week, y_true, y_pred
    forecasts_all: pd.DataFrame      # as above incl. horizons that run past the data (for the simulation)
    future: pd.DataFrame             # forecasts from the last observed week (no actuals yet)
    final_models: dict = field(default_factory=dict)
    importances: dict = field(default_factory=dict)
    origins: list = field(default_factory=list)


def _ets_for_sku(sku: str, series: pd.Series, origins: list, horizon: int, fit_window: int) -> list[dict]:
    rows = []
    for o in origins:
        hist = series.loc[:o].to_numpy()
        f = ets_forecast(hist, horizon, fit_window)
        for h in range(1, horizon + 1):
            rows.append({"sku": sku, "origin": o, "h": h, "y_pred": f[h - 1]})
    return rows


def run_backtest(panel: pd.DataFrame, sup: pd.DataFrame, cfg: dict) -> BacktestResult:
    fc = cfg["forecasting"]
    H, test_weeks, retrain_every = fc["horizon"], fc["test_weeks"], fc["retrain_every"]
    weeks = sorted(panel["week"].unique())
    last = weeks[-1]
    origins = list(weeks[-(test_weeks + 1):-1])
    all_origins = origins + [last]
    fsets = feature_sets(cfg)
    rows = sup[sup["origin"].isin(all_origins)].copy()
    preds: list[pd.DataFrame] = []
    final_models, importances = {}, {}

    for name in fc["models"]:
        if name in BASELINES:
            preds.append(rows[KEY].assign(model=name, y_pred=baseline_predict(rows, name)))

        elif name == "ets":
            log.info("ETS: fitting %d SKUs x %d origins", panel["sku"].nunique(), len(all_origins))
            series = {s: g.set_index("week")["demand"] for s, g in panel.groupby("sku")}
            out = Parallel(n_jobs=-1)(delayed(_ets_for_sku)(s, ser, all_origins, H, fc["ets_fit_window"])
                                      for s, ser in series.items())
            ets = pd.DataFrame([r for chunk in out for r in chunk])
            preds.append(rows[KEY].merge(ets, on=["sku", "origin", "h"], how="left").assign(model="ets"))

        elif name in ML_FEATURE_SET:
            feats = fsets[ML_FEATURE_SET[name]]
            log.info("%s: walk-forward training on %d features", name, len(feats))
            # log1p target: WAPE is minimised by the median, and wholesale demand has huge one-off orders that
            # dominate a squared-error fit on the raw scale. Training on log1p(y/scale) is a robust, median-like fit.
            log_target = fc.get("target_transform", "log1p") == "log1p"
            fwd, inv = (np.log1p, np.expm1) if log_target else (lambda v: v, lambda v: v)
            model, parts = None, []
            for i, o in enumerate(all_origins):
                if model is None or i % retrain_every == 0 or o == last:
                    train = sup[(sup["target_week"] <= o) & sup["y_s"].notna()]
                    model = make_ml_model(name, cfg).fit(train[feats], fwd(train["y_s"]))
                test = rows[rows["origin"] == o]
                yhat = np.clip(inv(model.predict(test[feats])) * test["scale"].to_numpy(), 0, None)
                parts.append(test[KEY].assign(model=name, y_pred=yhat))
            preds.append(pd.concat(parts))
            final_models[name] = {"model": model, "features": feats}
            imp = feature_importance(model, feats)
            if imp is not None:
                importances[name] = imp
        else:
            raise ValueError(f"Unknown model '{name}' in config")

    allp = pd.concat(preds, ignore_index=True)
    allp = allp.merge(rows[KEY + ["y"]], on=KEY, how="left").rename(columns={"y": "y_true"})
    allp["y_pred"] = allp["y_pred"].astype(float).clip(lower=0)
    in_test = allp[allp["origin"] < last].reset_index(drop=True)
    backtest = in_test[in_test["y_true"].notna()].reset_index(drop=True)
    future = allp[allp["origin"] == last].drop(columns="y_true").reset_index(drop=True)
    return BacktestResult(forecasts=backtest, forecasts_all=in_test, future=future, final_models=final_models, importances=importances,
                          origins=origins)


def weekly_loss_series(forecasts: pd.DataFrame, model: str, h: int = 1) -> pd.Series:
    """Mean absolute error across SKUs per target week (the time series used for the DM test)."""
    f = forecasts[(forecasts["model"] == model) & (forecasts["h"] == h)]
    return (f["y_true"] - f["y_pred"]).abs().groupby(f["target_week"]).mean()
