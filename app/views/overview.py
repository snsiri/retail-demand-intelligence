"""Overview: command-centre view of revenue, orders, growth and business health."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (ACCENT, CATEGORY_COLORS, GOLD, PIN_RING, TOOLTIP_BG, WARN, rgba, COUNTRY_DISPLAY, COUNTRY_ISO3, GOOD, MODEL_LABELS,  # noqa: E402
                       SERIES, TEXT, TEXT_2, _sales, card, card_label, compact, config, icon_svg, insight_card,
                       kpi_cards, load, metrics, money, monthly_kpis, page_header, period_selector, product_names,
                       require, segment_color)
from src.analytics.insights import generate  # noqa: E402

page_header("Command centre", "Business at a glance",
            "Revenue, orders, growth and business health for a UK online gift wholesaler, Dec 2009 – Dec 2011.")
if not require("sales", "products", "customers"):
    st.stop()

mk = monthly_kpis()
months = list(mk.index)
a, b = period_selector(months)
cur = mk.loc[a:b]
span_n = len(cur)
prev_a, prev_b = a - pd.DateOffset(years=1), b - pd.DateOffset(years=1)
prev = mk.loc[prev_a:prev_b] if prev_a >= months[0] else pd.DataFrame()
has_prev = len(prev) == span_n and span_n > 0


@st.cache_data(show_spinner=False)
def period_stats(a: pd.Timestamp, b: pd.Timestamp) -> dict:
    s = _sales()
    end = b + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
    p = s[(s["invoice_date"] >= a) & (s["invoice_date"] < end)]
    return {"revenue": p["revenue"].sum(), "orders": p["invoice"].nunique(),
            "customers": p["customer_id"].nunique(), "products": p["stock_code"].nunique(),
            "country": p.groupby("country")["revenue"].sum(), "category": p.groupby("category")["revenue"].sum()}


now = period_stats(a, b)
was = period_stats(prev_a, prev_b) if has_prev else None


def delta(key):
    if not was or not was[key]:
        return None, None
    g = now[key] / was[key] - 1
    return f"{g:+.1%} vs {prev_a:%b %Y}–{prev_b:%b %Y}" if span_n > 1 else f"{g:+.1%} vs {prev_a:%b %Y}", g >= 0


aov_now = now["revenue"] / max(now["orders"], 1)
period_txt = f"{a:%b %Y} – {b:%b %Y}" if a != b else f"{a:%B %Y}"
cards = []
for label, key, value, fmt, icon, color, spark in [
        ("Revenue", "revenue", now["revenue"], "gbp_compact", "trend", SERIES[0], cur["revenue"]),
        ("Orders", "orders", now["orders"], "int", "receipt", SERIES[2], cur["orders"]),
        ("Avg order value", None, aov_now, "gbp", "cart", SERIES[3], cur["revenue"] / cur["orders"]),
        ("Active customers", "customers", now["customers"], "int", "users", SERIES[4], cur["customers"]),
        ("Products sold", "products", now["products"], "int", "package", SERIES[6], cur["products"])]:
    if key:
        d, good = delta(key)
    elif was:
        g = aov_now / (was["revenue"] / max(was["orders"], 1)) - 1
        d, good = f"{g:+.1%} vs prior year", g >= 0
    else:
        d, good = None, None
    cards.append(dict(label=label, value=float(value), fmt=fmt, icon=icon, color=color, spark=list(spark),
                      delta=d, good=good, note=period_txt if not d else ""))
kpi_cards(cards, key="ov")
if not has_prev:
    st.caption("Year-on-year deltas appear when the same months a year earlier are in the data "
               "(e.g. choose 2011 or Last 6 months).")
st.write("")

# ---- row 1: sales trend + business health --------------------------------------------------------
c1, c2 = st.columns([2.1, 1])
with c1:
    with card("trend", glow=True):
        peak = cur["revenue"].idxmax() if span_n else None
        card_label("Sales performance", f"monthly revenue · {period_txt}", "trend")
        fig = go.Figure()
        if has_prev:
            fig.add_scatter(x=cur.index, y=prev["revenue"].values, mode="lines", name="Same month last year",
                            line=dict(color=TEXT_2, width=1.5, dash="dot"),
                            hovertemplate="last year: £%{y:,.0f}<extra></extra>")
        fig.add_scatter(x=cur.index, y=cur["revenue"], mode="lines", name="Revenue", line=dict(color=ACCENT,
                        width=7, shape="spline", smoothing=0.6), opacity=0.18, hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=cur.index, y=cur["revenue"], mode="lines+markers", name="Revenue",
                        line=dict(color=ACCENT, width=2.4, shape="spline", smoothing=0.6),
                        marker=dict(size=6, color=ACCENT), fill="tozeroy", fillcolor=rgba(ACCENT, 0.10),
                        hovertemplate="%{x|%b %Y}: £%{y:,.0f}<extra></extra>")
        if peak is not None and span_n > 2:
            fig.add_annotation(x=peak, y=cur.loc[peak, "revenue"], text=f"Peak {peak:%b %Y}<br>"
                               f"{compact(cur.loc[peak, 'revenue'], '£')}", showarrow=True, arrowhead=0, ay=-42,
                               ax=-30, font=dict(color=TEXT, size=11), bgcolor=TOOLTIP_BG,
                               bordercolor=rgba(ACCENT, 0.5), borderpad=5, arrowcolor=ACCENT)
        if b == months[-1]:
            fig.add_annotation(x=b, y=cur["revenue"].iloc[-1], text="partial month", showarrow=False, yshift=-16,
                               font=dict(color=TEXT_2, size=10))
        fig.update_layout(height=360, margin=dict(t=10, b=10), hovermode="x unified", yaxis_tickprefix="£",
                          showlegend=has_prev, legend=dict(y=1.08, yanchor="bottom", x=0))
        st.plotly_chart(fig, width="stretch")
with c2:
    with card("health"):
        card_label("Business health", "all-time · rule-of-thumb thresholds", "shield")
        ret = metrics().get("data", {}).get("retention", {})
        fc = load("forecast_metrics")
        inv = load("inventory_comparison")
        canc = load("cancellations")
        pat = config()["cleaning"].get("product_code_pattern", r"^\d{5}[A-Z]{0,2}$")
        canc = canc[canc["stock_code"].astype(str).str.match(pat)] if not canc.empty else canc
        ret_rate = (canc["quantity"].abs() * canc["price"]).sum() / max(_sales()["revenue"].sum(), 1)
        best_inv = inv[inv["model"] != "perfect_foresight"].sort_values("total_cost").iloc[0] if not inv.empty else None
        rows = [("Repeat customers", ret.get("repeat_customer_rate", np.nan), 0.60, True,
                 "bought more than once"),
                ("Active in last 90 days", ret.get("active_last_90d_share", np.nan), 0.40, True,
                 "share of all customers"),
                ("Month-1 retention", ret.get("month1_retention_avg", np.nan), 0.20, True,
                 "new customers back next month"),
                ("Product return rate", ret_rate, 0.05, False, "value returned / sold"),
                ("Forecast accuracy", 1 - fc.iloc[0]["WAPE"] if not fc.empty else np.nan, 0.50, True,
                 f"1 − WAPE, {MODEL_LABELS.get(fc.iloc[0]['model'], '') if not fc.empty else ''}"),
                ("Fill rate", best_inv["fill_rate"] if best_inv is not None else np.nan, 0.95, True,
                 "demand served from stock")]
        html = ""
        for name, v, thr, higher_good, note in rows:
            if v != v:
                continue
            ok = v >= thr if higher_good else v <= thr
            col = GOOD if ok else WARN
            status = "Healthy" if ok else "Watch"
            mark = "✓" if ok else "!"
            width = min(v / (thr * 1.6) if not higher_good else v, 1) * 100
            html += (f'<div style="margin:10px 0 12px"><div style="display:flex;justify-content:space-between;'
                     f'align-items:baseline"><span style="color:{TEXT};font-size:.86rem">{name}</span>'
                     f'<span style="color:{TEXT};font-weight:700;font-size:.95rem">{v:.1%} '
                     f'<span style="font-size:.7rem;font-weight:650;color:{col};background:{col}22;padding:2px 7px;'
                     f'border-radius:999px;margin-left:4px">{mark} {status}</span></span></div>'
                     f'<div style="height:6px;border-radius:6px;background:rgba(148,163,184,.14);margin-top:6px">'
                     f'<div style="height:6px;width:{width:.0f}%;border-radius:6px;background:linear-gradient(90deg,'
                     f'{col}88,{col})"></div></div><div style="color:{TEXT_2};font-size:.72rem;margin-top:3px">'
                     f'{note} · target {"≥" if higher_good else "≤"} {thr:.0%}</div></div>')
        st.markdown(html, unsafe_allow_html=True)

# ---- row 2: map + categories + segments ----------------------------------------------------------
c1, c2, c3 = st.columns([1.6, 1, 1])
with c1:
    with card("map"):
        geo = now["country"].rename("revenue").reset_index()
        geo["iso3"] = geo["country"].map(COUNTRY_ISO3)
        geo = geo.dropna(subset=["iso3"])
        geo["name"] = geo["country"].map(lambda c: COUNTRY_DISPLAY.get(c, c))
        geo["share"] = geo["revenue"] / now["revenue"]
        card_label("Global footprint", f"{len(geo)} countries · bubble = revenue", "globe")
        size = 6 + 34 * np.sqrt(geo["revenue"] / geo["revenue"].max())
        fig = go.Figure()
        fig.add_scattergeo(locations=geo["iso3"], locationmode="ISO-3", mode="markers", hoverinfo="skip",
                           marker=dict(size=size * 1.9, color=rgba(GOLD, 0.15), line=dict(width=0)),
                           showlegend=False)
        fig.add_scattergeo(locations=geo["iso3"], locationmode="ISO-3", mode="markers", text=geo["name"],
                           customdata=np.c_[geo["revenue"], geo["share"]],
                           marker=dict(size=size, color=GOLD, opacity=0.9,
                                       line=dict(width=1.5, color=PIN_RING)),
                           hovertemplate="<b>%{text}</b><br>£%{customdata[0]:,.0f} (%{customdata[1]:.1%})"
                                         "<extra></extra>", showlegend=False)
        fig.update_geos(projection_type="natural earth", lataxis_range=[-45, 75], lonaxis_range=[-130, 160])
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
        top3 = geo.nlargest(4, "revenue")
        st.caption(" · ".join(f"{r['name']} {r['share']:.1%}" for _, r in top3.iterrows()))
with c2:
    with card("cats"):
        cat = now["category"].sort_values(ascending=True)
        card_label("Revenue by category", period_txt, "package")
        fig = go.Figure(go.Bar(y=cat.index, x=cat.values, orientation="h",
                               marker_color=[CATEGORY_COLORS.get(c, SERIES[0]) for c in cat.index],
                               hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
        fig.update_layout(height=345, margin=dict(t=0, b=0, l=0), xaxis=dict(tickprefix="£", nticks=4))
        st.plotly_chart(fig, width="stretch")
with c3:
    with card("segs"):
        prof = load("segment_profile")
        card_label("Customer segments", "share of customers vs revenue", "users")
        html = ""
        for _, r in prof.iterrows():
            colr = segment_color(r["segment"])
            html += (f'<div style="margin:9px 0 13px"><div style="display:flex;justify-content:space-between">'
                     f'<span style="color:{TEXT};font-size:.86rem"><span style="display:inline-block;width:9px;'
                     f'height:9px;border-radius:3px;background:{colr};margin-right:7px"></span>{r["segment"]}</span>'
                     f'<span style="color:{TEXT_2};font-size:.78rem">{int(r["customers"]):,} customers</span></div>'
                     f'<div style="display:flex;gap:6px;align-items:center;margin-top:6px">'
                     f'<div style="flex:1;height:6px;border-radius:6px;background:rgba(148,163,184,.14)">'
                     f'<div style="height:6px;width:{r["revenue_share"] * 100:.0f}%;border-radius:6px;'
                     f'background:{colr}"></div></div><span style="color:{TEXT};font-weight:700;font-size:.82rem;'
                     f'width:46px;text-align:right">{r["revenue_share"]:.0%}</span></div>'
                     f'<div style="color:{TEXT_2};font-size:.72rem;margin-top:2px">of revenue · '
                     f'{r["customer_share"]:.0%} of customers</div></div>')
        st.markdown(html, unsafe_allow_html=True)
        st.page_link("views/customers.py", label="Explore segments", icon=":material/arrow_forward:")

# ---- row 3: insights + actions -------------------------------------------------------------------
st.markdown("### What stands out")


@st.cache_data(show_spinner="Mining the data for findings...")
def top_findings():
    ins = generate(_sales(), load("products"), load("customers"), load("segment_profile"), load("seasonality"),
                   load("basket_rules"), product_names(), load("cancellations"), load("forecast_metrics"),
                   load("dm_tests"), load("inventory_comparison"), MODEL_LABELS,
                   config()["cleaning"].get("product_code_pattern", r"^\d{5}[A-Z]{0,2}$"))
    return [i.__dict__ for i in ins[:3]]


colors = [SERIES[0], SERIES[4], SERIES[3]]
for col, i, colr in zip(st.columns(3), top_findings(), colors):
    col.markdown(insight_card(i["topic"], i["headline"], i["body"], i["big"], i["icon"], colr),
                 unsafe_allow_html=True)
st.page_link("views/insights.py", label="See every finding in the Insights Lab", icon=":material/lightbulb:")

st.markdown("### Today's actions")
rec = load("order_recommendations")
cust = load("customers")
at_risk = cust[cust["segment"] == "At Risk"]
fut = load("future_forecasts")
best = load("forecast_metrics").iloc[0]["model"] if not load("forecast_metrics").empty else "ets"
nxt = fut[(fut["model"] == best) & (fut["h"] == 1)]["y_pred"].sum() if not fut.empty else 0
acts = [
    ("package", SERIES[3], "Place replenishment orders",
     f"{int((rec['suggested_order'] > 0).sum()) if not rec.empty else 0} of 50 products need an order, worth "
     f"{money(rec['order_value'].sum()) if not rec.empty else '£0'}.", "views/inventory.py", "Open order plan"),
    ("users", SERIES[4], "Win back drifting customers",
     f"{len(at_risk):,} At Risk customers, median {at_risk['recency'].median():.0f} days since their last order.",
     "views/customers.py", "Plan a campaign"),
    ("trend", SERIES[0], "Prepare for next week's demand",
     f"{MODEL_LABELS.get(best, best)} expects {nxt:,.0f} units across the top 50 products next week.",
     "views/forecasting.py", "See the forecast"),
]
for col, (ic, colr, head, body, page, link) in zip(st.columns(3), acts):
    with col:
        with card(f"act_{ic}"):
            st.markdown(f'<div style="display:flex;gap:12px;align-items:flex-start">'
                        f'<div style="min-width:38px;height:38px;border-radius:11px;display:grid;place-items:center;'
                        f'background:{colr}22">{icon_svg(ic, colr, 19)}</div><div><div style="color:{TEXT};'
                        f'font-weight:650">{head}</div><div style="color:{TEXT_2};font-size:.86rem;margin-top:3px">'
                        f'{body}</div></div></div>', unsafe_allow_html=True)
            st.page_link(page, label=link, icon=":material/arrow_forward:")
