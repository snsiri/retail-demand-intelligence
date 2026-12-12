from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (SURFACE, kpi_cards, page_header, CATEGORY_COLORS, CATEGORY_ORDER, COUNTRY_DISPLAY, COUNTRY_ISO3, ROOT, SEQUENTIAL,  # noqa: E402
                       SERIES, _sales, compact, config, first_customdata, load, money, product_names, query,
                       require)
from src.analytics.basket import unique_pairs  # noqa: E402

page_header("Sales Intelligence", "Sales trends, product performance and geography",
            "Click a bar or a country to drill in; the period is shared with the Overview.")
if not require("sales", "products"):
    st.stop()

monthly = query("monthly_revenue")
cat_month = query("category_monthly")
products = load("products")
seasonality = load("seasonality")
names = product_names()


@st.cache_data(show_spinner="Aggregating sales...")
def month_category_products() -> pd.DataFrame:
    s = _sales()
    return (s.assign(month=s["invoice_date"].dt.strftime("%Y-%m"))
             .groupby(["month", "category", "stock_code"], observed=True)
             .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("invoice", "nunique"))
             .reset_index())


@st.cache_data(show_spinner="Aggregating countries...")
def country_stats() -> pd.DataFrame:
    s = _sales()
    g = (s.groupby("country").agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"),
                                  customers=("customer_id", "nunique")).reset_index())
    g["aov"] = g["revenue"] / g["orders"]
    g["share"] = g["revenue"] / g["revenue"].sum()
    g["iso3"] = g["country"].map(COUNTRY_ISO3)
    g["display"] = g["country"].map(lambda c: COUNTRY_DISPLAY.get(c, c))
    return g.sort_values("revenue", ascending=False, ignore_index=True)


# ---- filters (one row, apply to the Trends and Products tabs) ----------------------------------
f1, f2 = st.columns([2, 3])
months = monthly["month"].tolist()
_shared = st.session_state.get("period")
_default = ((f"{_shared[0]:%Y-%m}", f"{_shared[1]:%Y-%m}") if _shared and f"{_shared[0]:%Y-%m}" in months
            and f"{_shared[1]:%Y-%m}" in months else (months[0], months[-1]))
start, end = f1.select_slider("Period", options=months, value=_default)
st.session_state["period"] = (pd.Timestamp(start + "-01"), pd.Timestamp(end + "-01"))
st.session_state["period_preset"] = "Custom" if (start, end) != (months[0], months[-1]) else "All time"
cats_present = [c for c in CATEGORY_ORDER + ["Other"] if c in set(cat_month["category"])]
chosen = f2.multiselect("Categories", cats_present, default=cats_present)
cm = cat_month[(cat_month["month"] >= start) & (cat_month["month"] <= end) & cat_month["category"].isin(chosen)]
mm = monthly[(monthly["month"] >= start) & (monthly["month"] <= end)]

cm_month = cm.groupby("month")[["revenue", "units"]].sum()
kpi_cards([
    dict(label="Revenue (selected categories)", value=float(cm["revenue"].sum()), fmt="gbp_compact", icon="trend",
         color=SERIES[0], spark=list(cm_month["revenue"]), note=f"{start} – {end}"),
    dict(label="Orders (all categories)", value=float(mm["orders"].sum()), fmt="int", icon="receipt",
         color=SERIES[2], spark=list(mm["orders"]), note=f"{len(mm)} months"),
    dict(label="Avg order value", value=float(mm["revenue"].sum() / max(mm["orders"].sum(), 1)), fmt="gbp",
         icon="cart", color=SERIES[3], spark=list(mm["revenue"] / mm["orders"]), note="revenue / orders"),
    dict(label="Units (selected categories)", value=float(cm["units"].sum()), fmt="int", icon="package",
         color=SERIES[6], spark=list(cm_month["units"]), note=f"{len(chosen)} categories"),
], key="sa")
st.write("")

tab_trends, tab_geo, tab_products, tab_basket = st.tabs(["Trends", "Geography", "Products", "Bought together"])

# ================================================================================================
with tab_trends:
    fig = px.bar(cm, x="month", y="revenue", color="category", color_discrete_map=CATEGORY_COLORS,
                 category_orders={"category": cats_present}, custom_data=["category"],
                 labels={"revenue": "Revenue (£)", "month": ""}, title="Monthly revenue by category")
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: £%{y:,.0f}<br><i>click to drill down</i>"
                                    "<extra></extra>")
    fig.update_layout(height=440, barmode="stack", legend_title_text="", clickmode="event+select",
                      xaxis=dict(type="category", nticks=13))   # keep "YYYY-MM" as text so clicks return it
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="month_cat")

    points = event.selection.points if event and event.selection else []
    if points:
        month, category = points[0]["x"], first_customdata(points[0])
        d = month_category_products()
        d = d[(d["month"] == month) & (d["category"] == category)].sort_values("revenue", ascending=False)
        whole_month = cat_month.loc[cat_month["month"] == month, "revenue"].sum()
        prev = cat_month[(cat_month["month"] < month) & (cat_month["category"] == category)].tail(1)
        st.markdown(f"#### Drill-down: {category}, {month}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Revenue", money(d["revenue"].sum()),
                  f"{d['revenue'].sum() / prev['revenue'].iat[0] - 1:+.0%} vs previous month" if len(prev) else None)
        d2.metric("Share of the month", f"{d['revenue'].sum() / whole_month:.0%}")
        d3.metric("Products sold", f"{len(d):,}")
        d4.metric("Units", compact(d["units"].sum()))
        top = d.head(10).assign(description=lambda x: x["stock_code"].map(names))
        fig = go.Figure(go.Bar(y=top["description"], x=top["revenue"], orientation="h",
                               marker_color=CATEGORY_COLORS.get(category, SERIES[0]),
                               customdata=top[["units", "orders"]],
                               hovertemplate="%{y}<br>£%{x:,.0f} · %{customdata[0]:,} units · "
                                             "%{customdata[1]:,} orders<extra></extra>"))
        fig.update_layout(title=f"Top 10 products: {category}, {month}", height=380,
                          yaxis=dict(autorange="reversed"), xaxis_title="Revenue (£)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Click any bar segment to drill into that month and category. Double-click the chart to clear.")

    c1, c2 = st.columns(2)
    with c1:
        s = seasonality.copy()
        fig = go.Figure(go.Bar(x=s["month_name"], y=s["seasonality_index"], marker_color=SERIES[0],
                               hovertemplate="%{x}: %{y:.2f}x average month<extra></extra>"))
        fig.add_hline(y=1, line_dash="dot", line_color="#8c8c8c", annotation_text="average month",
                      annotation_position="top left")
        fig.update_layout(title="Seasonality index (complete months only)", height=340,
                          yaxis_title="x average month")
        st.plotly_chart(fig, width="stretch")
    with c2:
        wh = query("weekday_hour")
        days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        grid = wh.pivot(index="weekday", columns="hour", values="revenue").reindex(range(7)).fillna(0)
        fig = go.Figure(go.Heatmap(z=grid.to_numpy(), x=grid.columns, y=days, colorscale=SEQUENTIAL,
                                   hovertemplate="%{y} %{x}:00<br>£%{z:,.0f}<extra></extra>", xgap=2, ygap=2,
                                   colorbar=dict(title="£")))
        fig.update_layout(title="When orders happen (revenue by weekday and hour)", height=340,
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

# ================================================================================================
with tab_geo:
    geo = country_stats()
    uk_share = geo.loc[geo["country"] == "United Kingdom", "share"].sum()
    g1, g2, g3 = st.columns([2, 2, 3])
    measure = g1.radio("Colour by", ["Revenue", "Customers", "Avg order value"], horizontal=True)
    region = g2.radio("Region", ["World", "Europe"], horizontal=True)
    excl_uk = g3.toggle(f"Exclude UK ({uk_share:.0%} of revenue)", value=True,
                        help="The UK is so dominant that it would wash out the colour of every other country.")

    col = {"Revenue": "revenue", "Customers": "customers", "Avg order value": "aov"}[measure]
    g = geo[geo["iso3"].notna()]
    if excl_uk:
        g = g[g["country"] != "United Kingdom"]
    log_scale = col != "aov"                     # revenue and customers span 4 orders of magnitude
    z = np.log10(g[col].clip(lower=1)) if log_scale else g[col]
    if log_scale:
        ticks = [v for v in (1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7) if g[col].min() / 10 <= v <= g[col].max() * 10]
        colorbar = dict(title=measure, tickvals=np.log10(ticks),
                        ticktext=[compact(v, "£" if col == "revenue" else "") for v in ticks])
    else:
        colorbar = dict(title=measure, tickprefix="£")
    fig = go.Figure(go.Choropleth(
        locations=g["iso3"], z=z, text=g["display"], colorscale=SEQUENTIAL, marker_line_color=SURFACE,
        marker_line_width=0.6, colorbar=colorbar,
        customdata=g[["revenue", "customers", "orders", "aov", "share"]],
        hovertemplate="<b>%{text}</b><br>Revenue £%{customdata[0]:,.0f} (%{customdata[4]:.1%})<br>"
                      "Customers %{customdata[1]:,}<br>Orders %{customdata[2]:,}<br>"
                      "Avg order £%{customdata[3]:,.0f}<br><i>click for profile</i><extra></extra>"))
    fig.update_geos(showframe=False, showcoastlines=False, showland=True, projection_type="natural earth",
                    scope="europe" if region == "Europe" else "world",
                    **({"lataxis_range": [34, 68], "lonaxis_range": [-25, 40]} if region == "Europe" else {}))
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), clickmode="event+select")
    ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="map")
    unmapped = geo.loc[geo["iso3"].isna(), "country"].tolist()
    st.caption(f"Colour scale is logarithmic for revenue and customers. Not on the map: {', '.join(unmapped)}.")

    options = geo["country"].tolist()
    clicked = None
    if ev and ev.selection and ev.selection.points:
        iso = ev.selection.points[0].get("location")
        clicked = next((c for c, i in COUNTRY_ISO3.items() if i == iso), None)
    default = clicked or next(c for c in options if c != "United Kingdom")
    country = st.selectbox("Country profile (or click a country on the map)", options,
                           index=options.index(default), format_func=lambda c: COUNTRY_DISPLAY.get(c, c))
    row = geo[geo["country"] == country].iloc[0]
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Revenue", compact(row["revenue"], "£"))
    p2.metric("Share of revenue", f"{row['share']:.1%}")
    p3.metric("Customers", f"{row['customers']:,}")
    p4.metric("Orders", f"{row['orders']:,}")
    avg_aov = geo["revenue"].sum() / geo["orders"].sum()
    p5.metric("Avg order value", money(row["aov"]), f"{row['aov'] / avg_aov - 1:+.0%} vs all countries")

    cs = _sales()
    cs = cs[cs["country"] == country]
    c1, c2 = st.columns(2)
    with c1:
        cat = cs.groupby("category")["revenue"].sum().sort_values(ascending=False)
        fig = go.Figure(go.Bar(y=cat.index, x=cat.values, orientation="h",
                               marker_color=[CATEGORY_COLORS.get(c, "#8c8c8c") for c in cat.index],
                               hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
        fig.update_layout(title=f"What {COUNTRY_DISPLAY.get(country, country)} buys", height=340,
                          yaxis=dict(autorange="reversed"), xaxis_title="Revenue (£)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        tp = (cs.groupby("stock_code").agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
                .nlargest(10, "revenue").reset_index())
        tp.insert(1, "product", tp["stock_code"].map(names))
        st.markdown(f"**Top products in {COUNTRY_DISPLAY.get(country, country)}**")
        st.dataframe(tp, hide_index=True, width="stretch", height=320,
                     column_config={"revenue": st.column_config.NumberColumn(format="£%.0f")})

# ================================================================================================
with tab_products:
    st.subheader("Product portfolio (ABC / Pareto)")
    c1, c2 = st.columns([3, 2])
    with c1:
        p = products.reset_index(drop=True)
        p["product_rank_pct"] = (p.index + 1) / len(p)
        fig = go.Figure(go.Scatter(x=p["product_rank_pct"], y=p["cumulative_share_pct"] / 100, mode="lines",
                                   line=dict(color=SERIES[0], width=2), name="Cumulative revenue share",
                                   customdata=p[["description"]],
                                   hovertemplate="Top %{x:.0%} of products<br>%{y:.0%} of revenue<br>"
                                                 "e.g. %{customdata[0]}<extra></extra>"))
        a_cut = (p["abc_class"] == "A").mean()
        fig.add_vline(x=a_cut, line_dash="dot", line_color="#8c8c8c",
                      annotation_text=f"A class: top {a_cut:.0%} of products = 80% revenue")
        fig.update_layout(title="Revenue concentration", height=360, xaxis_tickformat=".0%",
                          yaxis_tickformat=".0%", xaxis_title="Share of products (ranked by revenue)",
                          yaxis_title="Share of revenue", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        abc = products.groupby("abc_class").agg(products=("stock_code", "size"), revenue=("revenue", "sum"))
        abc["revenue_share"] = abc["revenue"] / abc["revenue"].sum()
        st.dataframe(abc.style.format({"revenue": "£{:,.0f}", "revenue_share": "{:.1%}"}), width="stretch")
        st.caption("A items deserve tight forecasting and replenishment control; C items can run on simple rules.")

    st.subheader("Product performance heatmap")
    h1, h2 = st.columns([2, 3])
    n_heat = h1.slider("Products", 10, 40, 20, step=5, key="heat_n")
    mode = h2.segmented_control("Colour shows", ["Revenue", "Share of the product's own year (seasonality)"],
                                default="Revenue", key="heat_mode") or "Revenue"
    mcp = month_category_products()
    mcp = mcp[(mcp["month"] >= start) & (mcp["month"] <= end) & mcp["category"].isin(chosen)]
    top_codes = mcp.groupby("stock_code")["revenue"].sum().nlargest(n_heat).index
    hm = (mcp[mcp["stock_code"].isin(top_codes)].pivot_table(index="stock_code", columns="month", values="revenue",
                                                              aggfunc="sum").reindex(top_codes).fillna(0))
    z = hm.div(hm.sum(axis=1), axis=0) if mode != "Revenue" else hm
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=hm.columns, y=[f"{names.get(c, c)[:34]}" for c in hm.index], colorscale=SEQUENTIAL,
        xgap=2, ygap=2, customdata=hm.to_numpy(),
        hovertemplate="%{y}<br>%{x}: £%{customdata:,.0f}" + ("<br>%{z:.1%} of its period total" if mode != "Revenue"
                                                             else "") + "<extra></extra>",
        colorbar=dict(title="£" if mode == "Revenue" else "share", tickformat=".0%" if mode != "Revenue" else None)))
    fig.update_layout(height=max(360, 22 * n_heat + 80), yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
                      xaxis=dict(type="category", nticks=13), margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Top products by revenue in the selected period and categories. Switch to seasonality to compare "
               "each product's shape regardless of size: Christmas lines light up in Sep–Nov.")

    q1, q2 = st.columns([3, 1])
    search = q1.text_input("Search products", placeholder="e.g. heart, lunch bag, christmas")
    n = q2.slider("Show", 10, 100, 20, step=10)
    top = products[products["category"].isin(chosen)]
    if search:
        top = top[top["description"].str.contains(search, case=False, na=False)]
    st.dataframe(top.head(n)[["revenue_rank", "stock_code", "description", "category", "revenue", "units",
                              "orders", "revenue_share_pct", "abc_class"]],
                 column_config={"revenue": st.column_config.NumberColumn(format="£%.0f"),
                                "revenue_share_pct": st.column_config.NumberColumn("share %", format="%.2f")},
                 hide_index=True, width="stretch")
    st.page_link("views/explorer.py", label="Open any product in the Explorer for its full story")

    with st.expander("Returns: products with the highest return rate"):
        st.dataframe(query("return_rate_by_product").head(20), hide_index=True, width="stretch")
    with st.expander("Monthly KPI table (SQL window functions)"):
        st.dataframe(mm, hide_index=True, width="stretch")
        st.code((ROOT / "sql" / "monthly_revenue.sql").read_text(), language="sql")

# ================================================================================================
with tab_basket:
    rules = load("basket_rules")
    if rules.empty:
        st.warning("Basket rules not found. Re-run `python -m src.pipeline --steps data`.")
    else:
        pairs = unique_pairs(rules)
        pairs["product_a"] = pairs["antecedent"].map(names)
        pairs["product_b"] = pairs["consequent"].map(names)
        st.markdown("Pairs of products that land in the **same order** more often than chance. "
                    "**Lift** = how many times more often than if customers picked products independently "
                    "(1x = no relationship). Use strong, frequent pairs for bundles, cross-sell prompts and "
                    "shelf/page placement.")
        b1, b2 = st.columns([2, 3])
        min_orders = b1.slider("Bought together in at least N orders", 20, 600, 200, step=10)
        sort_by = b2.radio("Rank by", ["Most frequent", "Strongest lift"], horizontal=True)
        view = pairs[pairs["pair_orders"] >= min_orders]

        fig = go.Figure(go.Scattergl(
            x=view["pair_orders"], y=view["lift"], mode="markers",
            marker=dict(size=7, color=SERIES[0], opacity=0.35, line=dict(width=0)),
            customdata=view[["product_a", "product_b", "support"]],
            hovertemplate="<b>%{customdata[0]}</b><br>+ <b>%{customdata[1]}</b><br>"
                          "together in %{x:,} orders (%{customdata[2]:.2%} of all)<br>lift %{y:.1f}x"
                          "<extra></extra>"))
        fig.update_layout(title=f"Bundle map: {len(view):,} pairs (top-right = frequent and strong)", height=420,
                          xaxis=dict(type="log", title="Orders containing both (log)",
                                     tickvals=[20, 50, 100, 200, 500, 1000, 2000]),
                          yaxis=dict(type="log", title="Lift (log)", tickvals=[1, 2, 5, 10, 20, 50, 100, 200],
                                     ticksuffix="x"), showlegend=False)
        st.plotly_chart(fig, width="stretch")

        ranked = view.sort_values("pair_orders" if sort_by == "Most frequent" else "lift", ascending=False)
        st.dataframe(ranked.head(30)[["product_a", "product_b", "pair_orders", "support", "lift"]],
                     column_config={"product_a": "Product", "product_b": "Bought with",
                                    "pair_orders": st.column_config.NumberColumn("Orders together", format="%d"),
                                    "support": st.column_config.NumberColumn("Share of all orders",
                                                                             format="percent"),
                                    "lift": st.column_config.NumberColumn("Lift", format="%.1fx")},
                     hide_index=True, width="stretch")
        st.caption(f"{len(pairs):,} pairs computed exactly from {config().get('basket', {}).get('top_n_products', 500)} most "
                   "frequently ordered products (sparse order x product matrix).")
