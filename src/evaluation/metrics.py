"""Forecast accuracy metrics and a Diebold-Mariano test for comparing two forecasters."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|e| / sum|y|. Robust to zero-demand weeks, unlike MAPE,
    and weights SKUs by volume, which is what matters for inventory."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / denom) if denom > 0 else float("nan")


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """Signed bias as a share of actual demand (positive = over-forecasting)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = y.sum()
    return float((yhat - y).sum() / denom) if denom > 0 else float("nan")


def summarise(df: pd.DataFrame, by: list[str] | str = "model") -> pd.DataFrame:
    """Metrics per group of a long forecast table with columns y_true, y_pred."""
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"MAE": mae(g["y_true"], g["y_pred"]), "RMSE": rmse(g["y_true"], g["y_pred"]),
                          "WAPE": wape(g["y_true"], g["y_pred"]), "Bias": bias(g["y_true"], g["y_pred"]),
                          "n": len(g)})
    return df.groupby(by).apply(agg, include_groups=False).reset_index()


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 1) -> tuple[float, float]:
    """DM test of equal predictive accuracy (Harvey-Leybourne-Newbold small-sample correction).

    e1, e2: forecast errors of models 1 and 2 on the same targets, in time order.
    Returns (statistic, two-sided p-value). Negative statistic => model 1 is more accurate.
    """
    d = np.abs(np.asarray(e1)) ** power - np.abs(np.asarray(e2)) ** power
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d_bar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(p)
