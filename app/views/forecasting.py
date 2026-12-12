"""Demand Forecasting: future demand with prediction intervals, and actual vs predicted."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (MODEL_COLORS, MODEL_LABELS, MODEL_ORDER, SERIES, TEXT_2, card, card_label,  # noqa: E402
                       kpi_cards, load, metrics, page_header, require)
from src.forecasting.intervals import add_intervals, coverage_check, residual_quantiles, sku_scale  # noqa: E402

page_header("Demand Forecasting", "What will sell next, and how sure are we?",
            "Weekly demand for the 50 top-revenue products, with 80% and 95% prediction intervals.")
if not require("backtest_forecasts", "future_forecasts", "weekly_panel", "sku_info"):
    st.stop()

bt = load("backtest_forecasts")
fut = load("future_forecasts")
panel = load("weekly_panel")
info = load("sku_info")
fc_m = metrics().get("forecasting", {})
best = fc_m.get("best_model", "ets")
models = [m for m in MODEL_ORDER if m in set(bt["model"])]


@st.cache_data(show_spinner="Calibrating prediction intervals...")
def intervals(model: str):
    scale = sku_scale(panel, bt["origin"].min())
    b = bt[bt["model"] == model]
    q = residual_quantiles(b, scale)
    return (add_intervals(b, q, scale), add_intervals(fut[fut["model"] == model], q, scale),
            coverage_check(b, scale), q)


f1, f2, f3 = st.columns([4, 3, 2])
labels = {r.sku: f"#{r.revenue_rank}  {r.description}" for r in info.itertuples()}
sku = f1.selectbox("Product", info["sku"], format_func=labels.get)
model = f2.selectbox("Model", models, index=models.index(best), format_func=lambda m: MODEL_LABELS[m] +
                     ("  (best)" if m == best else ""))
h = f3.segmented_control("Backtest horizon", [1, 2, 3, 4], default=1, format_func=lambda x: f"{x}w")
h = h or 1

bt_i, fut_i, cov, q = intervals(model)
cov = cov.set_index("level")
next4 = fut_i.groupby("sku")["y_pred"].sum()
b_all = bt_i[bt_i["h"] == 1]
wape = (b_all["y_pred"] - b_all["y_true"]).abs().sum() / b_all["y_true"].abs().sum()

kpi_cards([
    dict(label="Next 4 weeks, all 50 products", value=float(next4.sum()), fmt="int", icon="package",
         note="units forecast (point estimate)", color=SERIES[0]),
    dict(label=f"{MODEL_LABELS[model]}: 1-week WAPE", value=float(wape), fmt="pct", icon="target",
         note="weighted absolute % error, backtest", color=SERIES[2]),
    dict(label="80% interval: real coverage", value=float(cov.loc[0.8, "empirical"]), fmt="pct", icon="shield",
         note=f"on {int(cov.loc[0.8, 'test_origins'])} held-out weeks (target 80%)", color=SERIES[6]),
    dict(label="95% interval: real coverage", value=float(cov.loc[0.95, "empirical"]), fmt="pct", icon="shield",
         note=f"on {int(cov.loc[0.95, 'test_origins'])} held-out weeks (target 95%)", color=SERIES[3]),
], key="fc")
st.write("")


def band(fig, x, lo, hi, color, opacity, name, show=True):
    fig.add_scatter(x=x, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty", name=name, showlegend=show,
                    fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{opacity})",
                    hoverinfo="skip")


with card("forecast_chart", glow=True):
    hist = panel[panel["sku"] == sku]
    b = bt_i[(bt_i["sku"] == sku) & (bt_i["h"] == h)].sort_values("target_week")
    f = fut_i[fut_i["sku"] == sku].sort_values("target_week")
    color = MODEL_COLORS.get(model, SERIES[0])
    card_label(f"{labels[sku]}", f"{MODEL_LABELS[model]} · {h}-week-ahead backtest, then the next 4 weeks",
               "trend")
    fig = go.Figure()
    band(fig, b["target_week"], b["lo_95"], b["hi_95"], color, 0.12, "95% interval")
    band(fig, b["target_week"], b["lo_80"], b["hi_80"], color, 0.24, "80% interval")
    band(fig, f["target_week"], f["lo_95"], f["hi_95"], color, 0.12, "", show=False)
    band(fig, f["target_week"], f["lo_80"], f["hi_80"], color, 0.24, "", show=False)
    fig.add_scatter(x=hist["week"], y=hist["demand"], mode="lines", name="Actual demand",
                    line=dict(color=MODEL_COLORS["actual"], width=1.6),
                    hovertemplate="%{x|%d %b %Y}<br>actual %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=b["target_week"], y=b["y_pred"], mode="lines", name=f"Forecast ({h}w ahead)",
                    line=dict(color=color, width=2.2),
                    customdata=np.c_[b["lo_80"], b["hi_80"]],
                    hovertemplate="%{x|%d %b %Y}<br>forecast %{y:,.0f}<br>80%: %{customdata[0]:,.0f}–"
                                  "%{customdata[1]:,.0f}<extra></extra>")
    fig.add_scatter(x=f["target_week"], y=f["y_pred"], mode="lines+markers", name="Next 4 weeks",
                    line=dict(color=color, width=2.2, dash="dot"), marker=dict(size=8, color=color),
                    customdata=np.c_[f["lo_80"], f["hi_80"], f["lo_95"], f["hi_95"]],
                    hovertemplate="week of %{x|%d %b %Y}<br>forecast %{y:,.0f}<br>80%: %{customdata[0]:,.0f}–"
                                  "%{customdata[1]:,.0f}<br>95%: %{customdata[2]:,.0f}–%{customdata[3]:,.0f}"
                                  "<extra></extra>")
    if len(b):
        fig.add_vrect(x0=b["target_week"].min(), x1=hist["week"].max(), fillcolor="rgba(148,163,184,0.06)",
                      line_width=0, layer="below")
        fig.add_annotation(x=b["target_week"].min(), y=1.04, yref="paper", text="backtest window", showarrow=False,
                           xanchor="left", font=dict(color=TEXT_2, size=11))
    fig.update_layout(height=430, yaxis_title="Units per week", hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    sk = b.dropna(subset=["y_true"])
    if len(sk):
        inside = ((sk["y_true"] >= sk["lo_80"]) & (sk["y_true"] <= sk["hi_80"])).mean()
        sw = (sk["y_pred"] - sk["y_true"]).abs().sum() / max(sk["y_true"].abs().sum(), 1e-9)
        st.caption(f"This product: WAPE {sw:.0%} at {h} week(s) ahead; actual demand fell inside the 80% band in "
                   f"{inside:.0%} of backtest weeks. Bands widen with the horizon (errors compound).")

c1, c2 = st.columns([3, 2])
with c1:
    with card("avp"):
        card_label("Actual vs predicted", f"all 50 products · {h}-week-ahead · {MODEL_LABELS[model]}", "target")
        d = bt_i[(bt_i["h"] == h)].dropna(subset=["y_true"])
        mx = float(max(d["y_true"].max(), d["y_pred"].max()))
        fig = go.Figure()
        fig.add_scatter(x=[1, mx], y=[1, mx], mode="lines", line=dict(color=TEXT_2, dash="dot", width=1),
                        name="Perfect forecast", hoverinfo="skip")
        fig.add_scattergl(x=d["y_pred"].clip(lower=1), y=d["y_true"].clip(lower=1), mode="markers",
                          name="Product-week", marker=dict(size=6, color=SERIES[0], opacity=0.35),
                          customdata=d["sku"].map(lambda s: labels.get(s, s)),
                          hovertemplate="%{customdata}<br>predicted %{x:,.0f} · actual %{y:,.0f}<extra></extra>")
        fig.update_layout(height=380, xaxis=dict(type="log", dtick=1, title="Predicted units (log)"),
                          yaxis=dict(type="log", dtick=1, title="Actual units (log)"), margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Points above the dotted line: demand beat the forecast (under-forecast); below: over-forecast.")
with c2:
    with card("bands"):
        card_label("Interval width by horizon", "scaled to each product's average week", "shield")
        qq = q.reset_index()
        fig = go.Figure()
        fig.add_bar(x=[f"{int(x)}w" for x in qq["h"]], y=qq["q_hi_95"] - qq["q_lo_95"], name="95% interval",
                    marker_color=SERIES[6], hovertemplate="%{x}: ±%{y:.2f}x avg week (total width)<extra></extra>")
        fig.add_bar(x=[f"{int(x)}w" for x in qq["h"]], y=qq["q_hi_80"] - qq["q_lo_80"], name="80% interval",
                    marker_color=SERIES[0], hovertemplate="%{x}: %{y:.2f}x avg week (total width)<extra></extra>")
        fig.update_layout(height=300, barmode="group", yaxis_title="Width (x avg weekly demand)",
                          margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Split-conformal check: quantiles calibrated on the first half of backtest weeks, coverage "
                   "measured on the second half. Coverage dips below target because the held-out half contains "
                   "the Christmas peak, which the calibration half never saw.")

with card("plan"):
    card_label("Next 4 weeks for every product", "point forecast with 80% interval", "calendar")
    t = fut_i.copy()
    t["cell"] = t.apply(lambda r: f"{r.y_pred:,.0f}  ({r.lo_80:,.0f}–{r.hi_80:,.0f})", axis=1)
    t["week"] = t["target_week"].dt.strftime("w/c %d %b")
    wide = t.pivot(index="sku", columns="week", values="cell")
    wide = wide[[pd.Timestamp(w).strftime("w/c %d %b") for w in sorted(t["target_week"].unique())]]
    wide.insert(0, "product", wide.index.map(lambda s: labels.get(s, s)))
    wide.insert(1, "total (point)", next4.reindex(wide.index).round().astype(int))
    st.dataframe(wide.sort_values("total (point)", ascending=False), hide_index=True, width="stretch", height=360)
    st.download_button("Download forecasts with intervals (CSV)",
                       fut_i[["sku", "target_week", "h", "y_pred", "lo_80", "hi_80", "lo_95", "hi_95"]]
                       .to_csv(index=False), f"forecast_{model}.csv")
