"""Weekly demand panel and leakage-safe supervised features for direct multi-horizon forecasting.

Design
------
* Unit of forecasting: weekly units sold per SKU (daily data is too sparse for wholesale SKUs).
* Direct multi-horizon: one row per (sku, origin week o, horizon h). Every feature uses data up to
  and including week o only; the target is demand in week o + h. Calendar features describe the
  *target* week, which is known in advance. One global model learns all horizons (h is a feature).
* Scale-free targets: demand features and the target are divided by the SKU's recent level
  (12-week mean, floored at 1), so one global model can serve SKUs selling 10 or 1,000 units a week.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def week_start(ts: pd.Series) -> pd.Series:
    return ts.dt.to_period("W-SUN").dt.start_time  # weeks start on Monday


def build_weekly_panel(sales: pd.DataFrame, top_n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (panel[sku, week, demand, price], sku_info) for the top-N SKUs by revenue.

    Partial first/last weeks are dropped (they would look like demand crashes)."""
    rev = sales.groupby("stock_code")["revenue"].sum().sort_values(ascending=False)
    top = rev.index[:top_n]
    s = sales[sales["stock_code"].isin(top)].assign(week=lambda d: week_start(d["invoice_date"]))

    first_day, last_day = sales["invoice_date"].min().normalize(), sales["invoice_date"].max().normalize()
    weeks = pd.date_range(week_start(pd.Series([first_day])).iat[0], week_start(pd.Series([last_day])).iat[0],
                          freq="W-MON")
    if first_day > weeks[0]:
        weeks = weeks[1:]
    if last_day < weeks[-1] + pd.Timedelta(days=4):  # need at least Mon..Fri of the last week
        weeks = weeks[:-1]

    agg = s.groupby(["stock_code", "week"]).agg(demand=("quantity", "sum"), revenue=("revenue", "sum"))
    grid = pd.MultiIndex.from_product([top, weeks], names=["stock_code", "week"])
    panel = agg.reindex(grid).fillna({"demand": 0, "revenue": 0}).reset_index()
    panel["price"] = (panel["revenue"] / panel["demand"].replace(0, np.nan))
    panel["price"] = panel.groupby("stock_code")["price"].transform(lambda p: p.ffill().bfill())
    panel = panel.rename(columns={"stock_code": "sku"}).drop(columns="revenue")
    panel["demand"] = panel["demand"].astype(float)

    info = (sales[sales["stock_code"].isin(top)].groupby("stock_code")
            .agg(description=("description", "first"), category=("category", "first"),
                 unit_price=("price", "median"), revenue=("revenue", "sum"))
            .loc[top].reset_index().rename(columns={"stock_code": "sku"}))
    info["revenue_rank"] = np.arange(1, len(info) + 1)
    return panel.sort_values(["sku", "week"]).reset_index(drop=True), info


def _calendar(target_week: pd.Series) -> pd.DataFrame:
    woy = target_week.dt.isocalendar().week.astype(int).to_numpy()
    xmas = pd.to_datetime(target_week.dt.year.astype(str) + "-12-25")
    days_to_xmas = (xmas - target_week).dt.days.to_numpy()
    return pd.DataFrame({
        "woy_sin": np.sin(2 * np.pi * woy / 52.18),
        "woy_cos": np.cos(2 * np.pi * woy / 52.18),
        "month": target_week.dt.month.to_numpy(),
        "weeks_to_xmas": np.clip(days_to_xmas / 7, -2, 52),
        "is_peak_season": target_week.dt.month.isin([9, 10, 11]).astype(int).to_numpy(),
    }, index=target_week.index)


def make_supervised(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fc = cfg["forecasting"]
    H, lags, windows = fc["horizon"], fc["lags"], fc["rolling_windows"]
    p = panel.sort_values(["sku", "week"]).copy()
    g = p.groupby("sku", sort=False)["demand"]

    base = p[["sku", "week", "demand", "price"]].rename(columns={"week": "origin"}).copy()
    for k in lags:  # lag_1 is the last observed week (the origin itself)
        base[f"lag_{k}"] = g.shift(k - 1)
    for w in windows:
        base[f"roll_mean_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=w).mean())
        base[f"roll_std_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=w).std())
    hw = fc["historical_average_window"]
    base["hist_avg"] = g.transform(lambda s: s.rolling(hw, min_periods=1).mean())
    base["ewm_03"] = g.transform(lambda s: s.ewm(alpha=0.3, adjust=False).mean())
    base["expanding_mean"] = g.transform(lambda s: s.expanding().mean())
    base["zero_share_12"] = g.transform(lambda s: (s == 0).astype(float).rolling(12, min_periods=12).mean())
    sold = (p["demand"] > 0).astype(int)
    grp = sold.groupby(p["sku"]).cumsum()
    base["weeks_since_sale"] = p.groupby([p["sku"], grp]).cumcount().where(grp > 0, 99).clip(upper=52)
    pr = p.groupby("sku", sort=False)["price"]
    base["price_ratio"] = p["price"] / pr.transform(lambda s: s.rolling(12, min_periods=1).mean())
    base["history_len"] = g.cumcount() + 1
    # Level used to make SKUs comparable. "expanding" (lifetime mean to date) is stable for seasonal SKUs;
    # a rolling mean collapses towards 0 while a SKU is dormant, turning its restart into a huge ratio.
    level = base["expanding_mean"] if fc.get("scale", "expanding") == "expanding" else base["hist_avg"]
    base["scale"] = np.maximum(level, 1.0)

    frames = []
    for h in range(1, H + 1):
        f = base.copy()
        f["h"] = h
        f["target_week"] = f["origin"] + pd.Timedelta(weeks=h)
        f["y"] = g.shift(-h)
        f["last_year"] = g.shift(52 - h)  # demand in (target week - 52), observed at the origin
        frames.append(f)
    sup = pd.concat(frames, ignore_index=True)
    sup = pd.concat([sup, _calendar(sup["target_week"])], axis=1)

    sup["has_last_year"] = sup["last_year"].notna().astype(int)
    sup["last_year"] = sup["last_year"].fillna(sup["hist_avg"])
    demand_cols = [f"lag_{k}" for k in lags] + [f"roll_mean_{w}" for w in windows] + \
                  [f"roll_std_{w}" for w in windows] + ["ewm_03", "expanding_mean", "last_year"]
    for c in demand_cols:
        sup[f"{c}_s"] = sup[c] / sup["scale"]
    sup["log_scale"] = np.log(sup["scale"])
    sup["y_s"] = sup["y"] / sup["scale"]

    sup = sup[sup["history_len"] >= max(fc["min_history_weeks"], max(lags), max(windows))]
    return sup.sort_values(["origin", "sku", "h"]).reset_index(drop=True)


def feature_sets(cfg: dict) -> dict[str, list[str]]:
    fc = cfg["forecasting"]
    lag_s = [f"lag_{k}_s" for k in fc["lags"]]
    full = lag_s + [f"roll_mean_{w}_s" for w in fc["rolling_windows"]] + \
        [f"roll_std_{w}_s" for w in fc["rolling_windows"]] + \
        ["ewm_03_s", "expanding_mean_s", "last_year_s", "has_last_year", "zero_share_12", "weeks_since_sale",
         "price_ratio", "log_scale", "woy_sin", "woy_cos", "month", "weeks_to_xmas", "is_peak_season", "h"]
    return {"lags_only": lag_s + ["h"], "full": full}
