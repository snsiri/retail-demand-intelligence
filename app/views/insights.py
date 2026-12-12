"""Insights Lab: findings computed from the data and written as plain-English sentences."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (CATEGORY_COLORS, MODEL_LABELS, SERIES, TEXT_2, _sales, card, card_label,  # noqa: E402
                       config, insight_card, load, page_header, product_names, require)
from src.analytics.insights import generate  # noqa: E402

page_header("Insights Lab", "What is the data telling us?",
            "Findings computed from the data and written automatically. Every number traces back to the dataset; "
            "nothing is free-text generated.")
if not require("sales", "products", "customers"):
    st.stop()

TOPIC_COLOR = {"Sales": SERIES[0], "Customers": SERIES[4], "Products": SERIES[2], "Forecasting": SERIES[6],
               "Inventory": SERIES[3], "Operations": SERIES[1]}


@st.cache_data(show_spinner="Mining the data for findings...")
def findings():
    ins = generate(_sales(), load("products"), load("customers"), load("segment_profile"), load("seasonality"),
                   load("basket_rules"), product_names(), load("cancellations"), load("forecast_metrics"),
                   load("dm_tests"), load("inventory_comparison"), MODEL_LABELS,
                   config()["cleaning"].get("product_code_pattern", r"^\d{5}[A-Z]{0,2}$"))
    return [i.__dict__ for i in ins]


ins = findings()
topics = ["All"] + [t for t in TOPIC_COLOR if any(i["topic"] == t for i in ins)]
topic = st.segmented_control("Topic", topics, default="All", label_visibility="collapsed") or "All"
shown = [i for i in ins if topic == "All" or i["topic"] == topic]
st.caption(f"{len(shown)} findings · ranked by how notable they are")

# ---- featured finding with its evidence ---------------------------------------------------------
top = shown[0] if shown else None
if top:
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown(insight_card(f"Top finding · {top['topic']}", top["headline"], top["body"], top["big"],
                                 top["icon"], TOPIC_COLOR[top["topic"]]), unsafe_allow_html=True)
    with c2:
        with card("featured", glow=True):
            d = top["data"]
            fig = None
            if "index" in d:                     # seasonality
                card_label("Seasonality index", "1.0 = average month", "calendar")
                xs, ys = list(d["index"]), list(d["index"].values())
                fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=[SERIES[1] if v == max(ys) else SERIES[0] for v in ys],
                                       hovertemplate="%{x}: %{y:.2f}x<extra></extra>"))
                fig.add_hline(y=1, line_dash="dot", line_color=TEXT_2)
            elif "category_growth" in d:
                card_label("Growth by category", d.get("label", ""), "trend")
                g = d["category_growth"]
                fig = go.Figure(go.Bar(y=list(g), x=list(g.values()), orientation="h",
                                       marker_color=[SERIES[0] if v >= 0 else SERIES[7] for v in g.values()],
                                       hovertemplate="%{y}: %{x:+.0%}<extra></extra>"))
                fig.update_layout(xaxis_tickformat="+.0%")
            elif "growth" in d:
                card_label("Revenue gain by export market", "absolute change, £", "globe")
                g = d["growth"]
                fig = go.Figure(go.Bar(y=list(g), x=list(g.values()), orientation="h", marker_color=SERIES[0],
                                       hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
            elif "hour" in d:
                card_label("Revenue by hour of day", "", "clock")
                hh = d["hour"]
                fig = go.Figure(go.Bar(x=[f"{h}:00" for h in hh], y=list(hh.values()), marker_color=SERIES[0],
                                       hovertemplate="%{x}: £%{y:,.0f}<extra></extra>"))
            if fig is None:                      # generic: the topic's KPI trend
                card_label("Monthly revenue", "context", "trend")
                s = _sales().set_index("invoice_date")["revenue"].resample("MS").sum()
                fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=SERIES[0], width=2),
                                           fill="tozeroy", fillcolor="rgba(51,140,237,0.15)",
                                           hovertemplate="%{x|%b %Y}: £%{y:,.0f}<extra></extra>"))
            fig.update_layout(height=270, margin=dict(t=6, b=6), showlegend=False)
            st.plotly_chart(fig, width="stretch")

    # ---- the rest as a card grid -----------------------------------------------------------------
    rest = shown[1:]
    for row in range(0, len(rest), 3):
        cols = st.columns(3)
        for col, i in zip(cols, rest[row:row + 3]):
            col.markdown(insight_card(i["topic"], i["headline"], i["body"], i["big"], i["icon"],
                                      TOPIC_COLOR[i["topic"]]), unsafe_allow_html=True)
        st.write("")

    # ---- evidence board --------------------------------------------------------------------------
    st.markdown("### Evidence board")
    c1, c2 = st.columns(2)
    yoy = next((i for i in ins if i["key"] == "yoy"), None)
    with c1:
        with card("ev_cat"):
            if yoy:
                card_label("Which categories are growing?", yoy["data"]["label"], "trend")
                g = yoy["data"]["category_growth"]
                fig = go.Figure(go.Bar(y=list(g), x=list(g.values()), orientation="h",
                                       marker_color=[CATEGORY_COLORS.get(c, SERIES[0]) for c in g],
                                       hovertemplate="%{y}: %{x:+.1%}<extra></extra>"))
                fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
                fig.update_layout(height=320, xaxis_tickformat="+.0%", margin=dict(t=6))
                st.plotly_chart(fig, width="stretch")
    with c2:
        with card("ev_hour"):
            rh = next((i for i in ins if i["key"] == "rhythm"), None)
            if rh:
                card_label("The trading day", "revenue by hour (all days)", "clock")
                hh = rh["data"]["hour"]
                peak = max(hh, key=hh.get)
                fig = go.Figure(go.Bar(x=[f"{h}:00" for h in hh], y=list(hh.values()),
                                       marker_color=[SERIES[1] if h == peak else SERIES[0] for h in hh],
                                       hovertemplate="%{x}: £%{y:,.0f}<extra></extra>"))
                fig.update_layout(height=320, margin=dict(t=6), yaxis_title="Revenue (£)")
                st.plotly_chart(fig, width="stretch")
    st.caption("How it works: `src/analytics/insights.py` runs a set of analyses (year-on-year growth over months "
               "complete in both years, seasonality, segment value, basket rules, returns, forecasting and "
               "inventory results), skips any the data cannot support, ranks the rest and fills sentence "
               "templates with the computed numbers.")
else:
    st.info("No findings for this topic.")
