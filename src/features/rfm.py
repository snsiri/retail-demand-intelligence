"""Customer-level RFM features (Recency, Frequency, Monetary) plus classic quintile scoring."""
from __future__ import annotations

import pandas as pd


def compute_rfm(sales: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per identified customer.

    recency   - days since last purchase (relative to the day after the last transaction)
    frequency - number of distinct invoices
    monetary  - total revenue
    """
    known = sales.dropna(subset=["customer_id"])
    snapshot = snapshot or (known["invoice_date"].max().normalize() + pd.Timedelta(days=1))
    g = known.groupby("customer_id")
    rfm = pd.DataFrame({
        "recency": (snapshot - g["invoice_date"].max().dt.normalize()).dt.days,  # whole calendar days, >= 1
        "frequency": g["invoice"].nunique(),
        "monetary": g["revenue"].sum(),
        "tenure_days": (snapshot - g["invoice_date"].min()).dt.days,
        "n_products": g["stock_code"].nunique(),
        "country": g["country"].agg(lambda s: s.mode().iat[0]),
    })
    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]
    rfm.index = rfm.index.astype("int64")
    return rfm


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Classic 1-5 quintile scores and rule-based segment names (the interpretable benchmark
    against which the K-Means segmentation is compared)."""
    out = rfm.copy()
    # rank(method="first") breaks ties so qcut always finds 5 distinct bins
    out["R"] = pd.qcut(out["recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F"] = pd.qcut(out["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M"] = pd.qcut(out["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["rfm_score"] = out["R"] * 100 + out["F"] * 10 + out["M"]

    def label(r: int, f: int) -> str:
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal"
        if r >= 4 and f <= 2:
            return "New / Promising"
        if r <= 2 and f >= 3:
            return "At Risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        return "Needs Attention"

    out["rfm_segment"] = [label(r, f) for r, f in zip(out["R"], out["F"])]
    return out
