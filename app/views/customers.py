from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (CATEGORY_COLORS, NEUTRAL, SEQUENTIAL, SERIES, _sales, card, card_label, config,  # noqa: E402
                       first_customdata, kpi_cards, load, metrics, page_header, require, segment_colors)
from src.models.segmentation import segment_action  # noqa: E402

page_header("Customer Intelligence", "Who buys, how often, and who is slipping away",
            "RFM features clustered with K-Means; click a segment or lasso customers to focus.")
if not require("customers", "segment_profile", "segmentation_k_scores"):
    st.stop()

customers = load("customers")
profile = load("segment_profile")
k_scores = load("segmentation_k_scores")
seg_m = metrics().get("segmentation", {})
colors = segment_colors(profile["segment"])
order = profile["segment"].tolist()

kpi_cards([
    dict(label="Identified customers", value=float(len(customers)), fmt="int", icon="users", color=SERIES[4],
         note=f"{customers['country'].nunique()} countries"),
    dict(label="Segments (K-Means)", value=float(seg_m.get("k", 0)), fmt="int", icon="target", color=SERIES[0],
         note="k chosen by silhouette in 3–8"),
    dict(label="Silhouette score", value=float(seg_m.get("silhouette", 0)), fmt="dec3", icon="shield",
         color=SERIES[2], note="cluster separation (−1 to 1)"),
    dict(label="Agreement with RFM rules", value=float(seg_m.get("ari_vs_rfm_rules", 0)), fmt="dec3",
         icon="link", color=SERIES[6], note="adjusted Rand index"),
], key="cu")
st.write("")

c1, c2 = st.columns([1, 1.25])
with c1:
    with card("seg_bars", glow=True):
        card_label("Segments", "click a segment to focus the page", "users")
        fig = go.Figure()
        for col, name, color in [("customer_share", "Share of customers", NEUTRAL),
                                 ("revenue_share", "Share of revenue", None)]:
            fig.add_bar(y=profile["segment"], x=profile[col], name=name, orientation="h",
                        marker_color=color or [colors[sgm] for sgm in profile["segment"]],
                        customdata=profile["segment"],
                        hovertemplate="%{y}<br>" + name + ": %{x:.1%}<br><i>click to focus</i><extra></extra>")
        fig.update_layout(barmode="group", height=360, xaxis_tickformat=".0%", yaxis=dict(autorange="reversed"),
                          margin=dict(t=6), clickmode="event+select", legend=dict(y=-0.12))
        ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="seg_click")
pts = ev.selection.points if ev and ev.selection else []
focus = first_customdata(pts[0]) if pts else None
view = customers[customers["segment"] == focus] if focus else customers
with c2:
    with card("rfm_scatter"):
        card_label("Recency vs spend", (f"{focus}: {len(view):,} customers" if focus else
                                        f"all {len(customers):,} customers") + " · lasso to select", "target")
        fig = px.scatter(view, x="recency", y="monetary", color="segment", color_discrete_map=colors,
                         category_orders={"segment": order}, log_y=True, opacity=0.6, render_mode="webgl",
                         custom_data=["customer_id"],
                         hover_data={"customer_id": True, "frequency": True, "recency": True, "monetary": ":,.0f"},
                         labels={"recency": "Days since last purchase", "monetary": "Total spend (£, log)",
                                 "customer_id": "customer"})
        fig.update_traces(marker=dict(size=6, line=dict(width=0)))
        fig.update_layout(height=372, legend_title_text="", dragmode="lasso", legend=dict(y=-0.25),
                          margin=dict(t=6), yaxis=dict(dtick=1, tickprefix="£"))
        sel = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode=("lasso", "box"),
                              key=f"rfm_select_{focus}")

if focus:
    row = profile.set_index("segment").loc[focus]
    with card("spotlight", glow=True):
        card_label(f"Spotlight: {focus}", "double-click the segment chart to clear", "bulb")
        sp = _sales()
        spc = sp[sp["customer_id"].isin(view["customer_id"])]
        k = st.columns(5)
        k[0].metric("Customers", f"{int(row['customers']):,}", f"{row['customer_share']:.0%} of base",
                    delta_color="off")
        k[1].metric("Revenue share", f"{row['revenue_share']:.0%}")
        k[2].metric("Median spend", f"£{row['monetary_median']:,.0f}")
        k[3].metric("Median orders", f"{row['frequency_median']:.0f}")
        k[4].metric("Median days since order", f"{row['recency_median']:.0f}")
        st.info(f"**Recommended action:** {segment_action(focus)}")
        a1, a2 = st.columns(2)
        with a1:
            cat = spc.groupby("category")["revenue"].sum().sort_values()
            fig = go.Figure(go.Bar(y=cat.index, x=cat.values / cat.sum(), orientation="h",
                                   marker_color=[CATEGORY_COLORS.get(c, NEUTRAL) for c in cat.index],
                                   hovertemplate="%{y}: %{x:.1%} of their spend<extra></extra>"))
            fig.update_layout(title="What they buy", height=300, xaxis_tickformat=".0%", margin=dict(t=40))
            st.plotly_chart(fig, width="stretch")
        with a2:
            ctry = view["country"].value_counts().head(8).sort_values()
            fig = go.Figure(go.Bar(y=ctry.index, x=ctry.values, orientation="h", marker_color=colors[focus],
                                   hovertemplate="%{y}: %{x:,} customers<extra></extra>"))
            fig.update_layout(title="Where they are", height=300, margin=dict(t=40))
            st.plotly_chart(fig, width="stretch")

picked_ids = [first_customdata(p) for p in (sel.selection.points if sel and sel.selection else [])]
picked_ids = [int(i) for i in picked_ids if i is not None]
if picked_ids:
    picked = customers[customers["customer_id"].isin(picked_ids)]
    with card("lasso"):
        card_label(f"Your selection: {len(picked):,} customers", "from the lasso / box on the scatter", "target")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Revenue", f"£{picked['monetary'].sum():,.0f}",
                  f"{picked['monetary'].sum() / customers['monetary'].sum():.1%} of all customer revenue",
                  delta_color="off")
        s2.metric("Median spend", f"£{picked['monetary'].median():,.0f}")
        s3.metric("Median orders", f"{picked['frequency'].median():.0f}")
        s4.metric("Median days since last order", f"{picked['recency'].median():.0f}")
        s5.metric("Top country", picked["country"].mode().iat[0])
        mix = picked["segment"].value_counts(normalize=True).reindex(order).dropna()
        st.caption("Segment mix: " + " · ".join(f"{sg} {v:.0%}" for sg, v in mix.items()))
        st.download_button(f"Download these {len(picked):,} customers (CSV)", picked.to_csv(index=False),
                           "selected_customers.csv")
else:
    st.caption("Tip: click a segment to focus, or draw a lasso (or a box, from the chart toolbar) around dots in "
               "the scatter to profile and export exactly those customers. Double-click a chart to clear.")

st.subheader("Segment profiles and recommended actions")
show = profile.copy()
show["recommended_action"] = show["segment"].map(segment_action)
st.dataframe(show[["segment", "customers", "customer_share", "revenue_share", "recency_median", "frequency_median",
                   "monetary_median", "avg_order_value", "recommended_action"]],
             column_config={"customer_share": st.column_config.ProgressColumn("customers %", format="percent",
                                                                              min_value=0, max_value=1),
                            "revenue_share": st.column_config.ProgressColumn("revenue %", format="percent",
                                                                             min_value=0, max_value=1),
                            "monetary_median": st.column_config.NumberColumn("median spend", format="£%.0f"),
                            "avg_order_value": st.column_config.NumberColumn("median AOV", format="£%.0f"),
                            "recency_median": st.column_config.NumberColumn("median recency (days)"),
                            "frequency_median": st.column_config.NumberColumn("median orders")},
             hide_index=True, width="stretch")

# ---- what-if: is a retention campaign worth it? -------------------------------------------------
st.subheader("What-if: campaign planner")
st.caption("Pick a segment and campaign assumptions; the payoff updates instantly. Spend per reactivated customer "
           "uses the segment's median annual spend (total spend scaled to a 365-day year of tenure).")
w1, w2, w3, w4 = st.columns(4)
seg_names = profile["segment"].tolist()
target = w1.selectbox("Target segment", seg_names,
                      index=seg_names.index(focus) if focus in seg_names else
                      (seg_names.index("At Risk") if "At Risk" in seg_names else 0))
win = w2.slider("Customers who respond", 0, 50, 15, format="%d%%") / 100
cost = w3.slider("Cost per customer contacted (£)", 0.0, 20.0, 2.0, step=0.5)
margin = w4.slider("Gross margin", 10, 80, int(config()["inventory"]["margin_rate"] * 100), format="%d%%") / 100

grp = customers[customers["segment"] == target]
annual = (grp["monetary"] / grp["tenure_days"].clip(lower=90) * 365).median()
reached = len(grp)
responders = reached * win
extra_rev = responders * annual
profit = extra_rev * margin - reached * cost
roi = profit / (reached * cost) if cost > 0 else float("nan")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers contacted", f"{reached:,}", f"{responders:,.0f} respond", delta_color="off")
m2.metric("Extra revenue / year", f"£{extra_rev:,.0f}", f"£{annual:,.0f} per responder", delta_color="off")
m3.metric("Campaign cost", f"£{reached * cost:,.0f}")
m4.metric("Profit after campaign cost", f"£{profit:,.0f}",
          f"ROI {roi:.0%}" if cost > 0 else "free campaign")
breakeven = (cost / (annual * margin)) if annual > 0 else float("nan")
st.caption(f"Break-even response rate: **{breakeven:.1%}** of {target} customers. Assumes responders return to "
           "their own past spending pace for a year; treat it as an upper bound without a control group.")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Model selection**")
    fig = go.Figure(go.Scatter(x=k_scores["k"], y=k_scores["silhouette"], mode="lines+markers",
                               line=dict(color=SERIES[0]), name="Silhouette",
                               hovertemplate="k=%{x}<br>silhouette %{y:.3f}<extra></extra>"))
    best = k_scores.loc[k_scores["silhouette"].idxmax()]
    fig.add_annotation(x=best["k"], y=best["silhouette"], text=f"chosen k={int(best['k'])}", showarrow=True,
                       arrowhead=0, ay=-30)
    fig.update_layout(height=300, xaxis_title="k (clusters)", yaxis_title="Silhouette score", xaxis_dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(k_scores.round(3), hide_index=True, width="stretch")
with c2:
    st.markdown("**K-Means segments vs classic RFM rules**")
    ct = (customers.groupby(["segment", "rfm_segment"]).size().unstack(fill_value=0))
    ct = ct.div(ct.sum(axis=1), axis=0).reindex(order)
    fig = go.Figure(go.Heatmap(z=ct.to_numpy(), x=ct.columns, y=ct.index, colorscale=SEQUENTIAL, zmin=0, zmax=1,
                               xgap=2, ygap=2, text=np.round(ct.to_numpy() * 100).astype(int),
                               texttemplate="%{text}%", hovertemplate="%{y} -> %{x}: %{z:.0%}<extra></extra>"))
    fig.update_layout(height=380, xaxis_title="RFM-rule segment", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Rows: share of each K-Means segment falling in each rule-based RFM segment.")

st.subheader("Retention")
cohort = load("cohort_retention")
if not cohort.empty:
    cohort.columns = [int(c) for c in cohort.columns]
    view = cohort.iloc[:, :13]
    fig = go.Figure(go.Heatmap(z=view.to_numpy(), x=[f"M+{c}" for c in view.columns], y=view.index,
                               colorscale=SEQUENTIAL, zmin=0, zmax=0.6, xgap=1, ygap=1,
                               hovertemplate="cohort %{y}, %{x}: %{z:.0%} active<extra></extra>",
                               colorbar=dict(tickformat=".0%")))
    fig.update_layout(title="Monthly cohort retention (share of cohort purchasing again)", height=520,
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
ret = metrics().get("data", {}).get("retention", {})
if ret:
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Repeat-customer rate", f"{ret['repeat_customer_rate']:.1%}")
    r2.metric("Active in last 90 days", f"{ret['active_last_90d_share']:.1%}")
    r3.metric("Avg month-1 retention", f"{ret['month1_retention_avg']:.1%}")
    r4.metric("Guest (no ID) revenue share", f"{ret['guest_revenue_share']:.1%}")

nvr = load("new_vs_returning")
if not nvr.empty:
    fig = go.Figure()
    for i, col in enumerate(["Returning", "New"]):
        if col in nvr:
            fig.add_bar(x=nvr["month"], y=nvr[col], name=f"{col} customers", marker_color=SERIES[i],
                        hovertemplate="%{x}<br>" + col + ": £%{y:,.0f}<extra></extra>")
    fig.update_layout(barmode="stack", title="Revenue from new vs returning customers", height=340,
                      yaxis_title="Revenue (£)")
    st.plotly_chart(fig, width="stretch")

st.download_button("Download customer segments (CSV)", customers.to_csv(index=False), "customer_segments.csv")
