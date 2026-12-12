"""Empirical prediction intervals from walk-forward backtest errors (split-conformal style).

Errors grow with a product's volume, so residuals are scaled by each SKU's average weekly demand *before the
backtest starts* (known at forecast time, no leakage). Per horizon h, the scaled-residual quantiles give the
interval:  [y_hat + q_lo(h) * scale,  y_hat + q_hi(h) * scale], clipped at zero.

Honest coverage: `coverage_check` calibrates the quantiles on the first half of forecast origins and measures how
often actual demand falls inside the interval on the second half, which the quantiles never saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = (0.80, 0.95)


def sku_scale(panel: pd.DataFrame, before: pd.Timestamp) -> pd.Series:
    """Average weekly demand per SKU using only weeks before `before`, floored at 1 unit."""
    hist = panel[panel["week"] < before]
    return hist.groupby("sku")["demand"].mean().clip(lower=1.0).rename("scale")


def residual_quantiles(bt: pd.DataFrame, scale: pd.Series, levels=LEVELS) -> pd.DataFrame:
    """Per-horizon quantiles of the scaled residual (y_true - y_pred) / scale."""
    d = bt.join(scale, on="sku")
    d = d[d["scale"].notna() & d["y_true"].notna()]
    r = (d["y_true"] - d["y_pred"]) / d["scale"]
    out = {}
    for lv in levels:
        a = (1 - lv) / 2
        g = r.groupby(d["h"])
        out[f"q_lo_{int(lv * 100)}"] = g.quantile(a)
        out[f"q_hi_{int(lv * 100)}"] = g.quantile(1 - a)
    return pd.DataFrame(out)


def add_intervals(df: pd.DataFrame, q: pd.DataFrame, scale: pd.Series, levels=LEVELS) -> pd.DataFrame:
    """Add lo_80/hi_80/lo_95/hi_95 columns to forecasts (needs sku, h, y_pred)."""
    d = df.join(scale, on="sku").join(q, on="h")
    for lv in levels:
        k = int(lv * 100)
        d[f"lo_{k}"] = (d["y_pred"] + d[f"q_lo_{k}"] * d["scale"]).clip(lower=0)
        d[f"hi_{k}"] = (d["y_pred"] + d[f"q_hi_{k}"] * d["scale"]).clip(lower=0)
    return d.drop(columns=[c for c in d.columns if c.startswith("q_")] + ["scale"])


def coverage_check(bt: pd.DataFrame, scale: pd.Series, levels=LEVELS) -> pd.DataFrame:
    """Calibrate on the earlier half of origins, report empirical coverage on the later half."""
    origins = np.sort(bt["origin"].unique())
    cut = origins[len(origins) // 2]
    calib, test = bt[bt["origin"] < cut], bt[bt["origin"] >= cut]
    q = residual_quantiles(calib, scale, levels)
    t = add_intervals(test, q, scale, levels)
    rows = []
    for lv in levels:
        k = int(lv * 100)
        inside = (t["y_true"] >= t[f"lo_{k}"]) & (t["y_true"] <= t[f"hi_{k}"])
        width = (t[f"hi_{k}"] - t[f"lo_{k}"]).mean()
        rows.append({"level": lv, "nominal": lv, "empirical": float(inside.mean()), "avg_width_units": width,
                     "n_test": int(len(t)), "calibration_origins": int((origins < cut).sum()),
                     "test_origins": int((origins >= cut).sum())})
    return pd.DataFrame(rows)
