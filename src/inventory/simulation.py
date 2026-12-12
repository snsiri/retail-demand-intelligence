"""Inventory simulation: does a better forecast lead to better stock decisions?

Policy: periodic review, order-up-to level (R, S), lost sales, fixed lead time L.

    every R weeks:  S = forecast demand over the next L+R weeks + mean past error + z * sigma_{L+R}
                    order max(0, S - inventory position), rounded up to the MOQ,
                    with S capped by a storage limit (max weeks of average annual demand)

sigma_{L+R} and the bias correction are the standard deviation and mean of *that model's own* past
errors on cumulative L+R-week demand, using only errors already observable at the decision time
(fallback: demand volatility, no bias correction).
A model therefore earns lower safety stock only by actually being more accurate.

All models start from the same opening stock and face the same actual demand, so differences in
fill rate, stockout rate, inventory held and cost come only from the forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

PERFECT = "perfect_foresight"


@dataclass
class InventoryParams:
    lead_time_weeks: int = 1
    review_period_weeks: int = 1
    service_level: float = 0.95
    holding_rate_weekly: float = 0.005
    margin_rate: float = 0.40
    min_order_qty: int = 12
    max_cover_weeks: float = 10
    min_errors_for_sigma: int = 4

    @classmethod
    def from_config(cls, cfg: dict, **overrides) -> "InventoryParams":
        p = {k: v for k, v in cfg["inventory"].items() if k in cls.__dataclass_fields__}
        p.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**p)


@dataclass
class SimulationResult:
    model: str
    summary: dict
    weekly: pd.DataFrame   # one row per sku-week
    per_sku: pd.DataFrame


def _matrices(forecasts_all: pd.DataFrame, panel: pd.DataFrame, model: str, horizon: int):
    origins = np.sort(forecasts_all["origin"].unique())
    skus = np.sort(panel["sku"].unique())
    sim_weeks = origins + np.timedelta64(7, "D")
    demand = panel.pivot(index="week", columns="sku", values="demand").reindex(columns=skus)
    D = demand.reindex(sim_weeks).to_numpy()                              # (T, n_sku) actual demand

    if model == PERFECT:  # forecast = what actually happened (unknown future beyond the data -> last value)
        full = demand.reindex(pd.DatetimeIndex(sim_weeks).append(
            pd.date_range(sim_weeks[-1] + np.timedelta64(7, "D"), periods=horizon, freq="W-MON"))).ffill()
        A = full.to_numpy()
        F = np.stack([A[i:i + horizon].T for i in range(len(sim_weeks))])  # (T, n_sku, H)
    else:
        f = forecasts_all[forecasts_all["model"] == model]
        F = (f.pivot_table(index=["origin", "sku"], columns="h", values="y_pred")
             .reindex(pd.MultiIndex.from_product([origins, skus], names=["origin", "sku"])))
        F = F.T.ffill().T.to_numpy().reshape(len(origins), len(skus), -1)  # missing far horizons -> last one
    pre = demand.loc[demand.index < sim_weeks[0]].tail(26)
    avg_d = pre.mean().to_numpy()
    F = np.where(np.isnan(F), avg_d[None, :, None], F)  # SKU too new to forecast at an origin -> recent average
    # Storage capacity is physical, not seasonal: size it on a full year so Christmas lines are not capped
    # by their (near-zero) spring demand.
    annual_d = demand.loc[demand.index < sim_weeks[0]].tail(52).mean().to_numpy()
    return skus, sim_weeks, D, F, avg_d, pre.std().to_numpy(), annual_d


def simulate(forecasts_all: pd.DataFrame, panel: pd.DataFrame, unit_price: pd.Series, model: str,
             params: InventoryParams, horizon: int) -> SimulationResult:
    L, R = int(params.lead_time_weeks), int(params.review_period_weeks)
    P = L + R
    if L < 1 or P > horizon:
        raise ValueError(f"Need lead time >= 1 and lead time + review period <= forecast horizon ({horizon})")
    skus, weeks, D, F, avg_d, std_d, annual_d = _matrices(forecasts_all, panel, model, horizon)
    T, n = D.shape
    price = unit_price.reindex(skus).to_numpy()
    z = 0.0 if model == PERFECT else norm.ppf(params.service_level)
    fallback_sigma = np.nan_to_num(std_d) * np.sqrt(P)
    cap = np.maximum(params.max_cover_weeks * annual_d, params.min_order_qty)

    mu_P = F[:, :, :P].sum(axis=2)                                         # forecast of L+R-week demand
    actual_P = np.array([D[i:i + P].sum(axis=0) if i + P <= T else np.full(n, np.nan) for i in range(T)])
    err_P = actual_P - mu_P                                                # observable once i + P <= now

    on_hand = np.ceil(avg_d * L + norm.ppf(params.service_level) * fallback_sigma)  # identical for all policies
    arrivals = np.zeros((T + L + 1, n))
    log = []
    for i in range(T):
        on_hand = on_hand + arrivals[i]
        order = np.zeros(n)
        if i % R == 0:
            known = err_P[: max(i - P + 1, 0)]
            if len(known) >= params.min_errors_for_sigma and model != PERFECT:
                sigma = np.nanstd(known, axis=0, ddof=1)
                bias_adj = np.nanmean(known, axis=0)  # correct the model's own observed systematic bias
            else:
                sigma, bias_adj = fallback_sigma, 0.0
            S = np.minimum(np.maximum(mu_P[i] + bias_adj, 0) + z * sigma, cap)
            position = on_hand + arrivals[i + 1:i + L + 1].sum(axis=0)
            need = S - position
            order = np.where(need > 0, np.ceil(np.maximum(need, params.min_order_qty)), 0.0)
            arrivals[i + L] += order
        d = D[i]
        sales = np.minimum(on_hand, d)
        lost = d - sales
        on_hand = on_hand - sales
        log.append(pd.DataFrame({"week": weeks[i], "sku": skus, "demand": d, "sales": sales, "lost": lost,
                                 "order_qty": order, "on_hand_end": on_hand,
                                 "holding_cost": on_hand * price * params.holding_rate_weekly,
                                 "stockout_cost": lost * price * params.margin_rate}))
    weekly = pd.concat(log, ignore_index=True)
    weekly["inventory_value"] = weekly["on_hand_end"] * weekly["sku"].map(unit_price)
    return SimulationResult(model=model, summary=_summary(weekly, model), weekly=weekly,
                            per_sku=_per_sku(weekly))


def _summary(w: pd.DataFrame, model: str) -> dict:
    demand_weeks = w[w["demand"] > 0]
    return {
        "model": model,
        "fill_rate": w["sales"].sum() / w["demand"].sum(),
        "stockout_rate": (demand_weeks["lost"] > 0).mean(),
        "lost_units": w["lost"].sum(),
        "avg_inventory_units": w.groupby("week")["on_hand_end"].sum().mean(),
        "avg_inventory_value": w.groupby("week")["inventory_value"].sum().mean(),
        "weeks_of_cover": w["on_hand_end"].sum() / max(w["demand"].sum(), 1),
        "holding_cost": w["holding_cost"].sum(),
        "stockout_cost": w["stockout_cost"].sum(),
        "total_cost": w["holding_cost"].sum() + w["stockout_cost"].sum(),
        "n_orders": int((w["order_qty"] > 0).sum()),
    }


def _per_sku(w: pd.DataFrame) -> pd.DataFrame:
    g = w.groupby("sku")
    return pd.DataFrame({
        "fill_rate": g["sales"].sum() / g["demand"].sum().replace(0, np.nan),
        "stockout_weeks": g["lost"].apply(lambda s: int((s > 0).sum())),
        "avg_on_hand": g["on_hand_end"].mean(),
        "total_cost": g["holding_cost"].sum() + g["stockout_cost"].sum(),
    }).reset_index()


def compare_policies(forecasts_all: pd.DataFrame, panel: pd.DataFrame, unit_price: pd.Series,
                     params: InventoryParams, horizon: int, models: list[str] | None = None,
                     include_perfect: bool = True) -> tuple[pd.DataFrame, dict[str, SimulationResult]]:
    models = list(models or forecasts_all["model"].unique())
    if include_perfect:
        models.append(PERFECT)
    results = {m: simulate(forecasts_all, panel, unit_price, m, params, horizon) for m in models}
    table = pd.DataFrame([r.summary for r in results.values()]).sort_values("total_cost").reset_index(drop=True)
    return table, results


def recommend_orders(future: pd.DataFrame, backtest: pd.DataFrame, panel: pd.DataFrame, sku_info: pd.DataFrame,
                     model: str, params: InventoryParams, current_stock: pd.Series | None = None) -> pd.DataFrame:
    """Actionable output: next week's order-up-to level and suggested order per SKU, using the chosen
    model's latest forecast and its backtest error for safety stock. `current_stock` defaults to one
    week of average demand when no stock feed is connected."""
    P = params.lead_time_weeks + params.review_period_weeks
    f = future[(future["model"] == model) & (future["h"] <= P)].groupby("sku")["y_pred"].sum()
    b = backtest[(backtest["model"] == model) & (backtest["h"] <= P)]
    errs = b.assign(e=b["y_true"] - b["y_pred"]).groupby(["sku", "origin"])["e"].sum().groupby("sku")
    cum_err, mean_err = errs.std(ddof=1), errs.mean()
    by_week = panel.sort_values("week").groupby("sku")
    recent = by_week.tail(12).groupby("sku")["demand"].mean()
    annual = by_week.tail(52).groupby("sku")["demand"].mean()
    z = norm.ppf(params.service_level)
    safety = (z * cum_err).reindex(f.index).fillna(0)
    cap = np.maximum(params.max_cover_weeks * annual, params.min_order_qty).reindex(f.index)
    S = np.minimum(np.maximum(f + mean_err.reindex(f.index).fillna(0), 0) + safety, cap)
    stock = (current_stock if current_stock is not None else recent).reindex(f.index).fillna(0)
    need = S - stock
    order = np.where(need > 0, np.ceil(np.maximum(need, params.min_order_qty)), 0)
    out = pd.DataFrame({"sku": f.index, "forecast_next_period": f.round(1).to_numpy(),
                        "safety_stock": safety.round(1).to_numpy(), "order_up_to": np.ceil(S).to_numpy(),
                        "assumed_stock": stock.round(0).to_numpy(), "suggested_order": order})
    return sku_info[["sku", "description", "category", "unit_price"]].merge(out, on="sku") \
        .assign(order_value=lambda d: (d["suggested_order"] * d["unit_price"]).round(2)) \
        .sort_values("order_value", ascending=False).reset_index(drop=True)
