"""Business analytics that are clearer in pandas than SQL: seasonality indices, cohort retention,
new-vs-returning revenue and ABC classification."""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_revenue(sales: pd.DataFrame) -> pd.DataFrame:
    d = sales.set_index("invoice_date").resample("D").agg({"revenue": "sum", "invoice": "nunique", "quantity": "sum"})
    return d.rename(columns={"invoice": "orders", "quantity": "units"}).reset_index()


def seasonality_index(sales: pd.DataFrame) -> pd.DataFrame:
    """Average revenue per calendar month relative to the overall monthly average (1.0 = average).
    Only complete months are used so the partial last month does not distort December."""
    m = sales.set_index("invoice_date")["revenue"].resample("MS").sum()
    last = sales["invoice_date"].max()
    if last < (last + pd.offsets.MonthEnd(0)).normalize():
        m = m.iloc[:-1]
    idx = m.groupby(m.index.month).mean() / m.mean()
    return pd.DataFrame({"month": idx.index, "seasonality_index": idx.to_numpy(),
                         "month_name": pd.to_datetime(idx.index, format="%m").strftime("%b")})


def cohort_retention(sales: pd.DataFrame) -> pd.DataFrame:
    """Share of each monthly acquisition cohort that purchases again k months later."""
    known = sales.dropna(subset=["customer_id"])[["customer_id", "invoice_date"]].copy()
    known["order_month"] = known["invoice_date"].dt.to_period("M")
    known["cohort"] = known.groupby("customer_id")["order_month"].transform("min")
    known["months_since"] = (known["order_month"] - known["cohort"]).apply(lambda p: p.n)
    counts = known.groupby(["cohort", "months_since"])["customer_id"].nunique().unstack(fill_value=0)
    retention = counts.div(counts[0], axis=0)
    retention.index = retention.index.astype(str)
    return retention


def retention_indicators(sales: pd.DataFrame) -> dict[str, float]:
    known = sales.dropna(subset=["customer_id"])
    per_cust = known.groupby("customer_id")["invoice"].nunique()
    last = known["invoice_date"].max()
    last_buy = known.groupby("customer_id")["invoice_date"].max()
    ret = cohort_retention(sales)
    return {
        "repeat_customer_rate": float((per_cust > 1).mean()),
        "active_last_90d_share": float((last_buy >= last - pd.Timedelta(days=90)).mean()),
        "avg_orders_per_customer": float(per_cust.mean()),
        "month1_retention_avg": float(ret[1].replace(0, np.nan).iloc[:-1].mean()) if 1 in ret else float("nan"),
        "month3_retention_avg": float(ret[3].replace(0, np.nan).iloc[:-3].mean()) if 3 in ret else float("nan"),
        "guest_revenue_share": float(sales.loc[sales["is_guest"], "revenue"].sum() / sales["revenue"].sum()),
    }


def new_vs_returning(sales: pd.DataFrame) -> pd.DataFrame:
    known = sales.dropna(subset=["customer_id"]).copy()
    known["month"] = known["invoice_date"].dt.to_period("M")
    first = known.groupby("customer_id")["month"].transform("min")
    known["customer_type"] = np.where(known["month"] == first, "New", "Returning")
    out = known.groupby(["month", "customer_type"])["revenue"].sum().unstack(fill_value=0).reset_index()
    out["month"] = out["month"].astype(str)
    return out


def abc_classification(product_revenue: pd.DataFrame, a: float = 0.8, b: float = 0.95) -> pd.DataFrame:
    """A = products making the first 80% of revenue, B = next 15%, C = the long tail."""
    p = product_revenue.sort_values("revenue", ascending=False).copy()
    cum = p["revenue"].cumsum() / p["revenue"].sum()
    p["abc_class"] = np.where(cum <= a, "A", np.where(cum <= b, "B", "C"))
    return p
