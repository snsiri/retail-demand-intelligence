"""Inventory Intelligence: stock policy replayed against actual demand, risk matrix and the next order plan."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (MODEL_COLORS, MODEL_LABELS, MODEL_ORDER, NEUTRAL, SERIES, SURFACE, TEXT_2, card,  # noqa: E402
                       card_label, config, kpi_cards, load, metrics, page_header, require)
from src.forecasting.intervals import add_intervals, residual_quantiles, sku_scale  # noqa: E402
from src.inventory.simulation import PERFECT, InventoryParams, compare_policies, recommend_orders  # noqa: E402

page_header("Inventory Intelligence", "How much stock, where is the risk?",
            "A periodic-review order-up-to policy replayed against actual demand, so each forecasting model "
            "earns lower stock only by actually being more accurate.")
if not require("backtest_forecasts_all", "weekly_panel", "sku_info"):
    st.stop()

cfg = config()
H = cfg["forecasting"]["horizon"]
fa = load("backtest_forecasts_all")
bt = load("backtest_forecasts")
fut = load("future_forecasts")
panel = load("weekly_panel")
info = load("sku_info")
price = info.set_index("sku")["unit_price"]

d = InventoryParams.from_config(cfg)
with st.expander("Policy assumptions (change them and every policy is re-simulated)", icon=":material/tune:"):
    a1, a2, a3, a4 = st.columns(4)
    lead = a1.slider("Lead time (weeks)", 1, H - 2, min(d.lead_time_weeks, H - 2))
    review = a2.slider("Review period (weeks)", 1, H - lead, min(d.review_period_weeks, H - lead))
    sl = a3.slider("Target service level", 0.80, 0.995, d.service_level, 0.005, format="%.3f")
    hold = a4.slider("Holding cost (% of price per week)", 0.1, 2.0, d.holding_rate_weekly * 100, 0.1) / 100
    b1, b2, b3, _ = st.columns(4)
    margin = b1.slider("Lost margin per unit short (% of price)", 10, 80, int(d.margin_rate * 100), 5) / 100
    moq = b2.number_input("Minimum order quantity", 0, 500, d.min_order_qty, step=6)
    cover = b3.slider("Storage cap (weeks of average demand)", 2, 26, int(d.max_cover_weeks))

params = InventoryParams(lead_time_weeks=lead, review_period_weeks=review, service_level=sl,
                         holding_rate_weekly=hold, margin_rate=margin, min_order_qty=int(moq),
                         max_cover_weeks=cover, min_errors_for_sigma=d.min_errors_for_sigma)


@st.cache_data(show_spinner="Simulating every policy...")
def run(p: InventoryParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    table, results = compare_policies(fa, panel, price, p, H)
    weekly = pd.concat([r.weekly.assign(model=m) for m, r in results.items()])
    return table, weekly


table, weekly = run(params)
deployable = table[table["model"] != PERFECT]
best = deployable.iloc[0]
base = table.set_index("model").loc["historical_average"]
rec_best = recommend_orders(fut, bt, panel, info, best["model"], params)
to_order = rec_best[rec_best["suggested_order"] > 0]

kpi_cards([
    dict(label="Cost saving vs 12-week average", value=float(1 - best["total_cost"] / base["total_cost"]), fmt="pct",
         icon="trend", color=SERIES[2], note=f"{MODEL_LABELS[best['model']]} policy · holding + lost margin"),
    dict(label="Fill rate", value=float(best["fill_rate"]), fmt="pct", icon="shield", color=SERIES[0],
         note=f"{(best['fill_rate'] - base['fill_rate']) * 100:+.1f} pts vs 12-week average"),
    dict(label="Average stock value", value=float(best["avg_inventory_value"]), fmt="gbp_compact", icon="package",
         color=SERIES[3], note=f"{best['avg_inventory_value'] / base['avg_inventory_value'] - 1:+.0%} capital tied up"),
    dict(label="Products to reorder now", value=float(len(to_order)), fmt="int", icon="cart", color=SERIES[6],
         note=f"£{to_order['order_value'].sum():,.0f} of stock to buy"),
], key="inv")
st.write("")

tab_policy, tab_risk, tab_plan = st.tabs(["Policy comparison", "Inventory risk", "Order plan"])

with tab_policy:
    c1, c2 = st.columns(2)
    with c1:
        t = table.sort_values("total_cost", ascending=False)
        fig = go.Figure()
        fig.add_bar(y=[MODEL_LABELS[m] for m in t["model"]], x=t["holding_cost"], name="Holding cost",
                    orientation="h", marker_color=SERIES[0], hovertemplate="%{y}<br>holding £%{x:,.0f}<extra></extra>")
        fig.add_bar(y=[MODEL_LABELS[m] for m in t["model"]], x=t["stockout_cost"], name="Lost-margin cost",
                    orientation="h", marker_color=SERIES[1], hovertemplate="%{y}<br>lost margin £%{x:,.0f}<extra></extra>")
        fig.update_layout(barmode="stack", title="Total cost by forecasting model", height=420, xaxis_title="£")
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = go.Figure()
        for r in table.itertuples():
            fig.add_scatter(x=[r.avg_inventory_value], y=[r.fill_rate], mode="markers", name=MODEL_LABELS[r.model],
                            marker=dict(size=12, color=MODEL_COLORS[r.model], line=dict(width=2, color=SURFACE)),
                            hovertemplate=f"{MODEL_LABELS[r.model]}<br>" + "stock £%{x:,.0f}<br>fill rate %{y:.1%}"
                                          "<extra></extra>")
        fig.update_layout(title="Service vs capital tied up (up and to the left is better)", height=460,
                          xaxis_title="Average stock value (£)", yaxis_title="Fill rate", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    show = table.copy()
    show["model"] = show["model"].map(MODEL_LABELS)
    st.dataframe(show[["model", "fill_rate", "stockout_rate", "lost_units", "avg_inventory_value", "weeks_of_cover",
                       "holding_cost", "stockout_cost", "total_cost", "n_orders"]],
                 column_config={"fill_rate": st.column_config.NumberColumn(format="percent"),
                                "stockout_rate": st.column_config.NumberColumn("stockout rate", format="percent"),
                                "avg_inventory_value": st.column_config.NumberColumn("avg stock £", format="£%.0f"),
                                "weeks_of_cover": st.column_config.NumberColumn(format="%.2f"),
                                "holding_cost": st.column_config.NumberColumn(format="£%.0f"),
                                "stockout_cost": st.column_config.NumberColumn(format="£%.0f"),
                                "total_cost": st.column_config.NumberColumn(format="£%.0f"),
                                "lost_units": st.column_config.NumberColumn(format="%.0f")},
                 hide_index=True, width="stretch")
    st.caption("Stockout rate = share of SKU-weeks with unmet demand. Perfect foresight is an unattainable lower bound "
               "(it knows actual demand), shown to size the remaining opportunity.")

    st.subheader("Stock trajectory for one SKU")
    labels = {r.sku: f"#{r.revenue_rank} {r.sku} - {r.description}" for r in info.itertuples()}
    f1, f2 = st.columns([3, 3])
    sku = f1.selectbox("SKU", info["sku"], format_func=labels.get)
    models = f2.multiselect("Policies", [m for m in MODEL_ORDER + [PERFECT] if m in set(table["model"])],
                            default=[best["model"], "historical_average"], max_selections=3,
                            format_func=MODEL_LABELS.get)
    w = weekly[weekly["sku"] == sku]
    fig = go.Figure()
    dem = w[w["model"] == models[0]] if models else w.iloc[0:0]
    fig.add_bar(x=dem["week"], y=dem["demand"], name="Actual demand", marker_color="rgba(148,163,184,0.35)",
                hovertemplate="%{x|%d %b}<br>demand %{y:,.0f}<extra></extra>")
    for m in models:
        d_ = w[w["model"] == m]
        fig.add_scatter(x=d_["week"], y=d_["on_hand_end"], mode="lines", name=f"{MODEL_LABELS[m]} - stock on hand",
                        line=dict(color=MODEL_COLORS[m], width=2, shape="hv"),
                        hovertemplate=f"{MODEL_LABELS[m]}<br>" + "%{x|%d %b}: %{y:,.0f} on hand<extra></extra>")
        lost = d_[d_["lost"] > 0]
        fig.add_scatter(x=lost["week"], y=[0] * len(lost), mode="markers", showlegend=False,
                        marker=dict(symbol="x", size=10, color=MODEL_COLORS[m]),
                        customdata=lost["lost"], hovertemplate=f"{MODEL_LABELS[m]} stockout<br>" +
                        "%{x|%d %b}: %{customdata:,.0f} units lost<extra></extra>")
    fig.update_layout(height=400, yaxis_title="Units", title="End-of-week stock (lines) vs demand (bars); x = stockout")
    st.plotly_chart(fig, width="stretch")


with tab_risk:
    @st.cache_data(show_spinner="Scoring inventory risk...")
    def risk_table(model: str) -> pd.DataFrame:
        scale = sku_scale(panel, bt["origin"].min())
        q = residual_quantiles(bt[bt["model"] == model], scale)
        f = add_intervals(fut[fut["model"] == model], q, scale)
        g = f.groupby("sku").agg(forecast=("y_pred", "sum"), lo=("lo_80", "sum"), hi=("hi_80", "sum"))
        g = g.join(info.set_index("sku")[["description", "category", "unit_price"]])
        err = load("forecast_metrics_by_sku")
        g = g.join(err[err["model"] == model].set_index("sku")["WAPE"].rename("uncertainty"))
        g["value_at_stake"] = (g["forecast"] * g["unit_price"]).clip(lower=1)
        return g.reset_index().dropna(subset=["uncertainty"])

    risk_model = metrics().get("forecasting", {}).get("best_model", "ets")
    rk = risk_table(risk_model)
    v_cut, u_cut = rk["value_at_stake"].median(), rk["uncertainty"].median()
    hi_v, hi_u = rk["value_at_stake"] >= v_cut, rk["uncertainty"] >= u_cut
    rk["zone"] = np.select([hi_v & hi_u, hi_v & ~hi_u, ~hi_v & hi_u], ["Critical", "Core", "Volatile"], "Routine")
    ACTION = {"Critical": "Hold extra safety stock and review weekly",
              "Core": "Keep lean; automate the reorder",
              "Volatile": "Order small and often; avoid big buys",
              "Routine": "Auto-replenish; check monthly"}
    ZONE_COLOR = {"Critical": SERIES[7], "Core": SERIES[0], "Volatile": SERIES[3], "Routine": NEUTRAL}
    rk["action"] = rk["zone"].map(ACTION)
    c1, c2 = st.columns([3, 2])
    with c1:
        with card("risk_matrix", glow=True):
            card_label("Inventory risk matrix", f"next 4 weeks · {MODEL_LABELS[risk_model]} (most accurate forecaster)",
                       "alert")
            fig = go.Figure()
            plot = rk[rk["forecast"] >= 1]
            for z in ["Critical", "Core", "Volatile", "Routine"]:
                dz = plot[plot["zone"] == z]
                fig.add_scatter(x=dz["value_at_stake"], y=dz["uncertainty"], mode="markers", name=z,
                                marker=dict(size=np.sqrt(dz["forecast"]) / 2 + 6, color=ZONE_COLOR[z], opacity=0.85,
                                            line=dict(width=1, color=SURFACE)),
                                customdata=np.c_[dz["description"], dz["forecast"], dz["lo"], dz["hi"]],
                                hovertemplate="%{customdata[0]}<br>£%{x:,.0f} of demand in 4 weeks<br>"
                                              "forecast %{customdata[1]:,.0f} units (80%: %{customdata[2]:,.0f}–"
                                              "%{customdata[3]:,.0f})<extra>" + z + "</extra>")
            fig.add_vline(x=v_cut, line_dash="dot", line_color=TEXT_2, line_width=1)
            fig.add_hline(y=u_cut, line_dash="dot", line_color=TEXT_2, line_width=1)
            for x, y, t, xa, ya in [(1, 1, "CRITICAL", "right", "top"), (0, 1, "VOLATILE", "left", "top"),
                                    (1, 0, "CORE", "right", "bottom"), (0, 0, "ROUTINE", "left", "bottom")]:
                fig.add_annotation(x=x, y=y, xref="paper", yref="paper", text=t, showarrow=False, xanchor=xa,
                                   yanchor=ya, font=dict(color=TEXT_2, size=11))
            fig.update_layout(height=440, xaxis=dict(type="log", dtick=1, tickprefix="£", title="Value at stake, next 4 weeks (£, log)"),
                              yaxis=dict(title="Forecast error for this product (backtest WAPE, log)", type="log",
                                         tickformat=".0%", tickvals=[0.25, 0.5, 1, 2, 4]),
                              legend=dict(orientation="h", y=1.08), margin=dict(t=30))
            st.plotly_chart(fig, width="stretch")
            st.caption("Bubble size = forecast units. Dotted lines are the medians across the 50 products. "
                       "Uncertainty = how wrong this model was for this product over the 26 backtest weeks; the "
                       "80% range in the hover and table comes from split-conformal intervals."
                       + (f" {len(rk) - len(plot)} product(s) forecast at zero are listed in the register only."
                          if len(rk) > len(plot) else ""))
    with c2:
        with card("risk_zones"):
            card_label("What to do in each zone", "", "bulb")
            z = rk.groupby("zone").agg(products=("sku", "size"), value=("value_at_stake", "sum"))
            for name in ["Critical", "Core", "Volatile", "Routine"]:
                if name in z.index:
                    st.markdown(
                        f'<div class="ri-insight" style="--c:{ZONE_COLOR[name]};margin-bottom:10px">'
                        f'<div class="tag">{name} · {int(z.loc[name, "products"])} products · '
                        f'£{z.loc[name, "value"]:,.0f}</div><div class="body">{ACTION[name]}</div></div>',
                        unsafe_allow_html=True)
    with card("risk_table"):
        card_label("Risk register", "highest value at stake first", "receipt")
        st.dataframe(rk.sort_values("value_at_stake", ascending=False)[
                         ["zone", "description", "category", "forecast", "lo", "hi", "uncertainty",
                          "value_at_stake", "action"]],
                     column_config={"forecast": st.column_config.NumberColumn("forecast (4w)", format="%.0f"),
                                    "lo": st.column_config.NumberColumn("80% low", format="%.0f"),
                                    "hi": st.column_config.NumberColumn("80% high", format="%.0f"),
                                    "uncertainty": st.column_config.NumberColumn("backtest WAPE", format="percent"),
                                    "value_at_stake": st.column_config.NumberColumn("value at stake", format="£%.0f")},
                     hide_index=True, width="stretch", height=380)

with tab_plan:
    chosen = st.selectbox("Forecast model", [m for m in MODEL_ORDER if m in set(fut["model"])],
                          index=[m for m in MODEL_ORDER if m in set(fut["model"])].index(best["model"]),
                          format_func=MODEL_LABELS.get)
    rec = recommend_orders(fut, bt, panel, info, chosen, params)
    st.caption("Assumed current stock = one week of recent average demand (connect a stock feed to replace it).")
    st.dataframe(rec, column_config={"unit_price": st.column_config.NumberColumn(format="£%.2f"),
                                     "order_value": st.column_config.NumberColumn(format="£%.0f")},
                 hide_index=True, width="stretch")
    st.download_button("Download order plan (CSV)", rec.to_csv(index=False), "order_recommendations.csv")
