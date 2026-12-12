"""Model Performance: compare forecasting models, errors and experiments; data quality and run registry."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (MODEL_COLORS, MODEL_LABELS, MODEL_ORDER, NEUTRAL, ROOT, SERIES, TEXT_2, card,  # noqa: E402
                       card_label, config, kpi_cards, load, metrics, page_header, require)
from src.models.registry import list_runs  # noqa: E402

page_header("Model Performance", "Which model should we trust?",
            "Eight forecasters in a 26-week walk-forward backtest, retrained every 4 weeks on data available "
            "at each origin; plus data quality and every pipeline run.")
if not require("forecast_metrics", "backtest_forecasts"):
    st.stop()

fm = load("forecast_metrics")
by_h = load("forecast_metrics_by_h")
by_sku = load("forecast_metrics_by_sku")
imp = load("feature_importance")
dm = load("dm_tests")
fc_m = metrics().get("forecasting", {})
best = fm.iloc[0]["model"]
base_w = fm.loc[fm["model"] == "historical_average", "WAPE"].iat[0]
dmi = dm.set_index("model") if not dm.empty else pd.DataFrame()

kpi_cards([
    dict(label="Error of the best model (WAPE)", value=float(fm.iloc[0]["WAPE"]), fmt="pct", icon="target", color=MODEL_COLORS[best],
         note=f"{MODEL_LABELS[best]} · lower is better"),
    dict(label="Improvement vs 12-week average", value=float(1 - fm.iloc[0]["WAPE"] / base_w), fmt="pct",
         icon="trend", color=SERIES[2], note="relative WAPE reduction"),
    dict(label="Diebold-Mariano p-value", value=float(dmi.loc[best, "p_value"]) if best in dmi.index else 0.0,
         fmt="dec3", icon="shield", color=SERIES[6],
         note="best vs baseline, 1-week ahead" + (" · significant at 5%" if best in dmi.index and
                                                 dmi.loc[best, "p_value"] < 0.05 else "")),
    dict(label="Models compared", value=float(len(fm)), fmt="int", icon="package", color=SERIES[3],
         note=f"{fc_m.get('n_skus', 50)} products × {fc_m.get('test_weeks', 26)} origins × 4 horizons"),
], key="mp")
st.write("")

tab_cmp, tab_err, tab_exp = st.tabs(["Model comparison", "Forecast errors", "Experiments & data quality"])

with tab_cmp:
    metric = st.segmented_control("Metric", ["WAPE", "MAE", "RMSE", "Bias"], default="WAPE") or "WAPE"
    c1, c2 = st.columns([3, 2])
    with c1:
        with card("cmp"):
            card_label(f"{metric} by model", "lower is better · best and baseline highlighted", "target")
            t = fm.sort_values(metric, key=lambda s: s.abs() if metric == "Bias" else s, ascending=False)
            base = t.loc[t["model"] == "historical_average", metric].iat[0]
            colors = [MODEL_COLORS[m] if m in ("historical_average", best) else NEUTRAL for m in t["model"]]
            pct = metric in ("WAPE", "Bias")
            fig = go.Figure(go.Bar(y=[MODEL_LABELS[m] for m in t["model"]], x=t[metric], orientation="h",
                                   marker_color=colors,
                                   text=t[metric].map(lambda v: f"{v:.1%}" if pct else f"{v:,.1f}"),
                                   textposition="outside", textfont=dict(color=TEXT_2),
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            fig.add_vline(x=base, line_dash="dot", line_color=TEXT_2, annotation_text="historical average",
                          annotation_position="bottom right", annotation_font_color=TEXT_2)
            fig.update_layout(height=380, xaxis_tickformat=".0%" if pct else None, margin=dict(t=10, r=50))
            st.plotly_chart(fig, width="stretch")
    with c2:
        with card("cmp_table"):
            card_label("Scoreboard", "all metrics", "receipt")
            show = fm.copy()
            show["vs_hist_avg"] = show["WAPE"] / base_w - 1
            show["model"] = show["model"].map(MODEL_LABELS)
            st.dataframe(show[["model", "family", "WAPE", "MAE", "RMSE", "Bias", "vs_hist_avg"]],
                         column_config={"WAPE": st.column_config.NumberColumn(format="%.3f"),
                                        "MAE": st.column_config.NumberColumn(format="%.2f"),
                                        "RMSE": st.column_config.NumberColumn(format="%.2f"),
                                        "Bias": st.column_config.NumberColumn(format="%.3f"),
                                        "vs_hist_avg": st.column_config.NumberColumn("WAPE vs hist. avg",
                                                                                     format="percent")},
                         hide_index=True, width="stretch", height=330)
    c1, c2 = st.columns(2)
    with c1:
        with card("dm"):
            card_label("Is the difference real?", "Diebold-Mariano test vs historical average", "shield")
            if not dm.empty:
                d = dm.copy()
                d["model"] = d["model"].map(MODEL_LABELS)
                d["verdict"] = d.apply(lambda r: ("better" if r["dm_stat"] < 0 else "worse") +
                                       (" (significant)" if r["p_value"] < 0.05 else " (not significant)"), axis=1)
                st.dataframe(d[["model", "dm_stat", "p_value", "verdict"]].round(4), hide_index=True,
                             width="stretch")
                st.caption("1-week-ahead weekly mean absolute error, Harvey-Leybourne-Newbold correction. "
                           "Negative statistic = more accurate than the historical average.")
    with c2:
        with card("imp"):
            card_label("What drives the ML models", "feature importance of the final model", "bulb")
            if not imp.empty:
                opts = [m for m in MODEL_ORDER if m in set(imp["model"])]
                mdl = st.selectbox("Model", opts, index=opts.index("xgboost") if "xgboost" in opts else 0,
                                   format_func=MODEL_LABELS.get, label_visibility="collapsed")
                d = imp[imp["model"] == mdl].nlargest(10, "importance").iloc[::-1]
                fig = go.Figure(go.Bar(y=d["feature"], x=d["importance"], orientation="h",
                                       marker_color=MODEL_COLORS.get(mdl, SERIES[0]),
                                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
                fig.update_layout(height=300, margin=dict(t=10))
                st.plotly_chart(fig, width="stretch")

with tab_err:
    c1, c2 = st.columns(2)
    with c1:
        with card("byh"):
            card_label("Accuracy decays with horizon", "WAPE by weeks ahead", "trend")
            fig = go.Figure()
            for m in MODEL_ORDER:
                d = by_h[by_h["model"] == m]
                if not d.empty:
                    fig.add_scatter(x=d["h"], y=d["WAPE"], mode="lines+markers", name=MODEL_LABELS[m],
                                    line=dict(color=MODEL_COLORS[m]),
                                    hovertemplate=f"{MODEL_LABELS[m]}<br>" + "h=%{x}: WAPE %{y:.1%}<extra></extra>")
            fig.update_layout(height=400, xaxis_title="Weeks ahead", yaxis_tickformat=".0%", xaxis_dtick=1,
                              legend=dict(y=-0.22), margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
    with c2:
        with card("dist"):
            card_label("Spread of error across products", "WAPE per product, each dot one product", "package")
            fig = go.Figure()
            for m in [m for m in MODEL_ORDER if m in set(by_sku["model"])]:
                d = by_sku[by_sku["model"] == m]
                fig.add_box(y=d["WAPE"], name=MODEL_LABELS[m], marker_color=MODEL_COLORS[m], boxpoints="all",
                            jitter=0.4, pointpos=0, marker=dict(size=4, opacity=0.6), line=dict(width=1.5),
                            hovertemplate="%{y:.0%}<extra></extra>", showlegend=False)
            fig.update_layout(height=400, yaxis_tickformat=".0%", yaxis_title="WAPE", margin=dict(t=10),
                              xaxis=dict(tickangle=-30))
            st.plotly_chart(fig, width="stretch")
    with card("hard"):
        card_label("Hardest products to forecast", f"{MODEL_LABELS[best]}", "alert")
        info = load("sku_info")
        hard = by_sku[by_sku["model"] == best].merge(info[["sku", "description", "category"]], on="sku")
        st.dataframe(hard.sort_values("WAPE", ascending=False)[["sku", "description", "category", "WAPE", "MAE",
                                                                 "Bias"]].round(3),
                     hide_index=True, width="stretch", height=300)

with tab_exp:
    pv = ROOT / "reports" / "preprocessing_validation.csv"
    with card("exp_pre"):
        card_label("Preprocessing experiment", "chosen on a validation window, never on the test window",
                   "calendar")
        if pv.exists():
            st.dataframe(pd.read_csv(pv), hide_index=True, width="stretch")
        else:
            st.caption("Run `python scripts/validate_preprocessing.py` to regenerate this experiment table.")
        st.caption("Scale (rolling vs expanding mean) and target transform (raw vs log1p) were compared on the 26 "
                   "weeks before the test window; expanding + log1p won for every ML model.")
    log = load("cleaning_log")
    val = load("validation_report")
    dq = metrics().get("data", {})
    c1, c2 = st.columns([3, 2])
    with c1:
        with card("dq_log"):
            card_label("Cleaning audit trail",
                       f"{dq.get('raw_rows', 0):,} raw rows → {dq.get('clean_rows', 0):,} clean sales lines",
                       "shield")
            if not log.empty:
                fig = go.Figure(go.Bar(x=log["rows_removed"], y=log["step"], orientation="h",
                                       marker_color=SERIES[1], customdata=log["note"],
                                       hovertemplate="%{y}: %{x:,} rows<br>%{customdata}<extra></extra>"))
                fig.update_layout(height=300, yaxis=dict(autorange="reversed"), xaxis_title="Rows removed",
                                  margin=dict(t=10))
                st.plotly_chart(fig, width="stretch")
    with c2:
        with card("dq_val"):
            card_label("Automated validation", "hard checks stop the pipeline", "shield")
            if not val.empty:
                v = val.copy()
                v["status"] = v.apply(lambda r: "✅ pass" if r["passed"] else
                                      ("⛔ fail" if r["severity"] == "error" else "⚠️ warn"), axis=1)
                st.dataframe(v[["stage", "check", "status", "detail"]], hide_index=True, width="stretch",
                             height=300)
    with card("runs"):
        card_label("Model registry", "every pipeline run with code, config and data fingerprints", "clock")
        runs = list_runs(config()["paths"]["models_dir"])
        if runs:
            rows = [{"run_id": r["run_id"], "data_source": r.get("data", {}).get("source"),
                     "data_hash": r.get("data", {}).get("data_hash"), "config_hash": r.get("config_hash"),
                     "git_commit": r.get("git_commit"), "best_forecaster": r.get("forecasting", {}).get("best_model"),
                     "artifacts": ", ".join(r.get("artifacts", []))} for r in runs]
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("No saved runs yet.")
