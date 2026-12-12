"""Explorer: the full story of any single product or customer, with click-through navigation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.utils import (SURFACE, page_header, CATEGORY_COLORS, COUNTRY_DISPLAY, MODEL_COLORS, MODEL_LABELS, NEUTRAL, SERIES,  # noqa: E402
                       compact, load, metrics, money, product_names, require,
                       sales_by_customer, sales_by_product, segment_color)
from src.models.segmentation import segment_action  # noqa: E402

page_header("Explorer", "The full story of any product or customer", "Search a product or a customer; click table rows to jump between products.")
if not require("sales", "products", "customers"):
    st.stop()

products = load("products")
customers = load("customers").sort_values("monetary", ascending=False, ignore_index=True)
rules = load("basket_rules")
names = product_names()
info = load("sku_info")
panel = load("weekly_panel")
bt = load("backtest_forecasts")
fut = load("future_forecasts")
best_model = metrics().get("forecasting", {}).get("best_model", "ets")

codes = products["stock_code"].tolist()                      # ranked by revenue
code_set = set(codes)
cust_ids = customers["customer_id"].astype(int).tolist()
cust_set = set(cust_ids)
cust_by_id = customers.set_index("customer_id")

# ---- navigation state: resolved before any widget is drawn ------------------------------------
if "product_pick" not in st.session_state:
    q = st.query_params.get("product")
    st.session_state["product_pick"] = q if q in code_set else codes[0]
if "customer_pick" not in st.session_state:
    q = st.query_params.get("customer")
    st.session_state["customer_pick"] = int(q) if q and q.isdigit() and int(q) in cust_set else cust_ids[0]
if "explorer_view" not in st.session_state:
    st.session_state["explorer_view"] = "Customer" if "customer" in st.query_params else "Product"


def go_to_product(table_key: str, row_codes: list[str]) -> None:
    """Row click in a table -> open that product (runs as a callback, before the next rerun)."""
    rows = st.session_state[table_key].selection.rows
    if rows:
        st.session_state["product_pick"] = row_codes[rows[0]]
        st.session_state["explorer_view"] = "Product"


def surprise_me() -> None:
    seg = st.session_state.get("seg_filter", "All segments")
    pool = customers if seg == "All segments" else customers[customers["segment"] == seg]
    st.session_state["customer_pick"] = int(pool["customer_id"].sample(1).iat[0])


view = st.segmented_control("View", ["Product", "Customer"], key="explorer_view", label_visibility="collapsed")
st.caption("Pick any product or customer. In tables marked \"click a row\", clicking a row opens that product; "
           "the URL updates, so any view can be shared as a link.")


# ================================================================================================
def product_view() -> None:
    code = st.selectbox("Product (type to search)", codes, key="product_pick",
                        format_func=lambda c: f"{names.get(c, c)}  ·  {c}")
    st.query_params["product"] = code
    st.query_params.pop("customer", None)
    prow = products.loc[products["stock_code"] == code].iloc[0]
    ps = sales_by_product().get(code, pd.DataFrame(columns=["invoice", "quantity", "revenue", "customer_id",
                                                             "invoice_date", "price", "country"]))

    st.markdown(f"### {prow['description']}")
    st.caption(f"{prow['category']}  ·  ABC class {prow['abc_class']}  ·  revenue rank #{int(prow['revenue_rank'])} "
               f"of {len(products):,}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Revenue", compact(prow["revenue"], "£"))
    k2.metric("Units sold", compact(prow["units"]))
    k3.metric("Orders", f"{int(prow['orders']):,}")
    k4.metric("Customers", f"{ps['customer_id'].nunique():,}")
    k5.metric("Avg unit price", f"£{prow['revenue'] / max(prow['units'], 1):,.2f}")

    # -- demand over time, with the forecast where this SKU was in the backtest --------------------
    in_panel = code in set(info["sku"])
    if in_panel:
        actual = panel[panel["sku"] == code].set_index("week")["demand"]
    else:
        actual = (ps.set_index("invoice_date")["quantity"].resample("W-MON", label="left", closed="left").sum()
                  if len(ps) else pd.Series(dtype=float))
    fig = go.Figure(go.Scatter(x=actual.index, y=actual.values, mode="lines", name="Actual weekly units",
                               line=dict(color=MODEL_COLORS["actual"], width=2),
                               hovertemplate="week of %{x|%d %b %Y}<br>%{y:,.0f} units<extra></extra>"))
    if in_panel:
        b = bt[(bt["sku"] == code) & (bt["model"] == best_model) & (bt["h"] == 1)].sort_values("target_week")
        f = fut[(fut["sku"] == code) & (fut["model"] == best_model)].sort_values("target_week")
        label = MODEL_LABELS.get(best_model, best_model)
        fig.add_scatter(x=b["target_week"], y=b["y_pred"], mode="lines", name=f"{label}: 1-week-ahead backtest",
                        line=dict(color=MODEL_COLORS.get(best_model, SERIES[3]), width=2),
                        hovertemplate="week of %{x|%d %b %Y}<br>forecast %{y:,.0f}<extra></extra>")
        fig.add_scatter(x=f["target_week"], y=f["y_pred"], mode="lines+markers", name=f"{label}: next 4 weeks",
                        line=dict(color=MODEL_COLORS.get(best_model, SERIES[3]), width=2, dash="dot"),
                        marker=dict(size=8), hovertemplate="week of %{x|%d %b %Y}<br>forecast %{y:,.0f}"
                                                           "<extra></extra>")
        wape = (b["y_pred"] - b["y_true"]).abs().sum() / max(b["y_true"].abs().sum(), 1e-9)
        title = f"Weekly demand and forecast (backtest WAPE for this product: {wape:.0%})"
    else:
        title = "Weekly units sold (not one of the 50 forecast SKUs)"
    fig.update_layout(title=title, height=380, yaxis_title="Units", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        if len(ps):
            m = ps.assign(m=ps["invoice_date"].dt.month).groupby("m")["quantity"].sum().reindex(range(1, 13),
                                                                                                fill_value=0)
            share = m / max(m.sum(), 1)
            peak = int(share.idxmax())
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            fig = go.Figure(go.Bar(x=months, y=share.values,
                                   marker_color=[SERIES[1] if i + 1 == peak else SERIES[0] for i in range(12)],
                                   hovertemplate="%{x}: %{y:.1%} of units<extra></extra>"))
            fig.update_layout(title=f"When it sells (peak: {months[peak - 1]})", height=320,
                              yaxis_tickformat=".0%", yaxis_title="Share of units", showlegend=False)
            st.plotly_chart(fig, width="stretch")
    with c2:
        if len(ps):
            seg = ps[["customer_id", "revenue"]].merge(cust_by_id[["segment"]], left_on="customer_id",
                                                       right_index=True, how="left")
            seg["segment"] = seg["segment"].astype(object).fillna("Guest (no customer ID)")
            by = seg.groupby("segment")["revenue"].sum().sort_values(ascending=False)
            share = by / by.sum()
            fig = go.Figure(go.Bar(y=share.index, x=share.values, orientation="h",
                                   marker_color=[segment_color(s) if not s.startswith("Guest") else NEUTRAL
                                                 for s in share.index],
                                   hovertemplate="%{y}: %{x:.0%} of revenue<extra></extra>"))
            fig.update_layout(title="Who buys it (share of its revenue by customer segment)", height=320,
                              xaxis_tickformat=".0%", yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")

    st.markdown("#### Customers who bought this also bought")
    comp = rules[rules["antecedent"] == code].sort_values(["confidence", "lift"], ascending=False).head(10)
    if comp.empty:
        st.caption("Not enough shared orders: basket rules cover the most frequently ordered products only.")
    else:
        comp = comp.assign(product=comp["consequent"].map(names))
        key = f"companions_{code}"
        st.dataframe(comp[["product", "confidence", "lift", "pair_orders"]],
                     column_config={"product": "Product (click a row to open it)",
                                    "confidence": st.column_config.ProgressColumn(
                                        "Share of this product's orders that include it", format="percent",
                                        min_value=0, max_value=1),
                                    "lift": st.column_config.NumberColumn("Lift", format="%.1fx"),
                                    "pair_orders": st.column_config.NumberColumn("Orders together", format="%d")},
                     hide_index=True, width="stretch", key=key, selection_mode="single-row",
                     on_select=lambda k=key, c=comp["consequent"].tolist(): go_to_product(k, c))


# ================================================================================================
def customer_view() -> None:
    f1, f2, f3 = st.columns([2, 4, 1])
    segs = ["All segments"] + sorted(customers["segment"].unique())
    seg = f1.selectbox("Segment", segs, key="seg_filter")
    pool = customers if seg == "All segments" else customers[customers["segment"] == seg]
    ids = pool["customer_id"].astype(int).tolist()
    if st.session_state["customer_pick"] not in set(ids):
        st.session_state["customer_pick"] = ids[0]
    labels = {int(r.customer_id): f"{int(r.customer_id)}  ·  {r.segment}  ·  £{r.monetary:,.0f}  ·  "
                                  f"{COUNTRY_DISPLAY.get(r.country, r.country)}" for r in pool.itertuples()}
    cid = f2.selectbox("Customer (ranked by total spend; type an ID to search)", ids, key="customer_pick",
                       format_func=labels.get)
    f3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    f3.button("Surprise me", on_click=surprise_me, width="stretch")
    st.query_params["customer"] = str(cid)
    st.query_params.pop("product", None)

    c = cust_by_id.loc[cid]
    cs = sales_by_customer().get(cid)
    if cs is None or cs.empty:
        st.warning("No transactions found for this customer.")
        return

    st.markdown(f"### Customer {cid}")
    st.caption(f"{COUNTRY_DISPLAY.get(c['country'], c['country'])}  ·  segment **{c['segment']}**  ·  "
               f"classic RFM: {c['rfm_segment']} (R{c['R']} F{c['F']} M{c['M']})")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total spend", money(c["monetary"]))
    k2.metric("Orders", f"{int(c['frequency']):,}")
    k3.metric("Avg order value", money(c["avg_order_value"]))
    days = int(c["recency"])
    k4.metric("Last purchase", f"{days} day{'' if days == 1 else 's'} ago")
    k5.metric("Customer for", f"{int(c['tenure_days'])} days")
    st.info(f"**Recommended action ({c['segment']}):** {segment_action(c['segment'])}")

    c1, c2 = st.columns([2, 3])
    with c1:
        pct = pd.Series({
            "Recency (more recent is better)": (customers["recency"] > c["recency"]).mean(),
            "Frequency (orders)": (customers["frequency"] < c["frequency"]).mean(),
            "Monetary (total spend)": (customers["monetary"] < c["monetary"]).mean(),
            "Product variety": (customers["n_products"] < c["n_products"]).mean(),
        })
        fig = go.Figure(go.Bar(y=pct.index, x=pct.values, orientation="h", marker_color=SERIES[0],
                               hovertemplate="%{y}<br>better than %{x:.0%} of customers<extra></extra>"))
        fig.add_vline(x=0.5, line_dash="dot", line_color="#8c8c8c", annotation_text="median customer",
                      annotation_position="top")
        fig.update_layout(title="Compared with all customers (percentile)", height=320,
                          xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    with c2:
        orders = (cs.groupby("invoice").agg(date=("invoice_date", "min"), value=("revenue", "sum"),
                                            items=("stock_code", "nunique")).sort_values("date"))
        fig = go.Figure(go.Scatter(x=orders["date"], y=orders["value"], mode="markers",
                                   marker=dict(size=9, color=segment_color(c["segment"]),
                                               line=dict(width=2, color=SURFACE)),
                                   customdata=np.c_[orders.index.to_numpy(), orders["items"].to_numpy()],
                                   hovertemplate="%{x|%d %b %Y}<br>order %{customdata[0]}: £%{y:,.0f}<br>"
                                                 "%{customdata[1]} different products<extra></extra>"))
        fig.update_layout(title=f"Every order ({len(orders)}), value in £", height=320, showlegend=False,
                          yaxis_title="Order value (£)")
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        cat = cs.groupby("category")["revenue"].sum().sort_values(ascending=False)
        fig = go.Figure(go.Bar(y=cat.index, x=cat.values, orientation="h",
                               marker_color=[CATEGORY_COLORS.get(x, NEUTRAL) for x in cat.index],
                               hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
        fig.update_layout(title="What they buy (spend by category)", height=320, yaxis=dict(autorange="reversed"),
                          xaxis_title="Spend (£)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        fav = (cs.groupby("stock_code").agg(spend=("revenue", "sum"), units=("quantity", "sum"),
                                            orders=("invoice", "nunique"))
                 .nlargest(10, "spend").reset_index())
        fav.insert(0, "product", fav["stock_code"].map(names))
        st.markdown("**Favourite products** (click a row to open it)")
        key = f"fav_{cid}"
        st.dataframe(fav[["product", "spend", "units", "orders"]], hide_index=True, width="stretch", height=300,
                     column_config={"spend": st.column_config.NumberColumn(format="£%.0f")},
                     key=key, selection_mode="single-row",
                     on_select=lambda k=key, cc=fav["stock_code"].tolist(): go_to_product(k, cc))

    st.markdown("#### Recommended next products")
    bought = set(cs["stock_code"])
    cand = rules[rules["antecedent"].isin(bought) & ~rules["consequent"].isin(bought)]
    if cand.empty:
        st.caption("No basket rules link this customer's products to new ones yet.")
        return
    best = cand.loc[cand.groupby("consequent")["confidence"].idxmax()]
    support_n = cand.groupby("consequent").size().rename("signals")
    rec = (best.join(support_n, on="consequent").sort_values(["confidence", "signals"], ascending=False).head(8))
    rec = rec.assign(product=rec["consequent"].map(names), because=rec["antecedent"].map(names))
    key = f"rec_{cid}"
    st.dataframe(rec[["product", "because", "confidence", "lift", "signals"]], hide_index=True, width="stretch",
                 column_config={"product": "Recommend (click a row to open it)",
                                "because": "Because they bought",
                                "confidence": st.column_config.ProgressColumn(
                                    "Buyers of that item who also buy this", format="percent",
                                    min_value=0, max_value=1),
                                "lift": st.column_config.NumberColumn("Lift", format="%.1fx"),
                                "signals": st.column_config.NumberColumn(
                                    "Signals", help="How many of their past products point to this one")},
                 key=key, selection_mode="single-row",
                 on_select=lambda k=key, cc=rec["consequent"].tolist(): go_to_product(k, cc))
    st.caption("Item-to-item recommendations from the basket rules: products this customer has never bought that "
               "are most often bought alongside products they have.")


if view == "Customer":
    customer_view()
else:
    product_view()
