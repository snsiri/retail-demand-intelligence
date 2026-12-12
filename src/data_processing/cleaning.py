"""Cleaning rules for retail transactions. Every rule is logged so the data-quality page can show
exactly how many rows each step removed (an audit trail rather than silent filtering)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CleaningResult:
    sales: pd.DataFrame            # clean sales lines (one row per invoice line)
    cancellations: pd.DataFrame    # cancelled / returned lines, kept for return-rate analysis
    log: list[dict] = field(default_factory=list)

    def log_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)


def categorise(descriptions: pd.Series, categories: dict[str, list[str]]) -> pd.Series:
    """Map product descriptions to a category by keyword (token match, simple plural handling)."""
    def one(desc: str) -> str:
        tokens = set(re.split(r"[^A-Z0-9\-]+", str(desc).upper()))
        tokens |= {t[:-1] for t in tokens if t.endswith("S")}
        for cat, keywords in categories.items():
            if tokens.intersection(keywords):
                return cat
        return "Other"

    uniques = descriptions.dropna().unique()
    mapping = {d: one(d) for d in uniques}
    return descriptions.map(mapping).fillna("Other")


def clean_transactions(raw: pd.DataFrame, cfg: dict) -> CleaningResult:
    ccfg = cfg["cleaning"]
    log: list[dict] = []
    df = raw.copy()

    def record(step: str, before: int, after: int, note: str) -> None:
        log.append({"step": step, "rows_before": before, "rows_removed": before - after, "rows_after": after,
                    "note": note})

    n = len(df)
    df = df.dropna(subset=["invoice", "stock_code", "invoice_date", "quantity", "price"])
    record("drop_missing_keys", n, len(df), "rows missing invoice, stock code, date, quantity or price")

    # One canonical description per stock code (fills missing ones and unifies spelling variants),
    # done before de-duplication so rows differing only by a missing description are caught.
    canonical = (df.dropna(subset=["description"]).groupby("stock_code")["description"]
                 .agg(lambda s: s.str.strip().mode().iat[0]))
    df["description"] = df["stock_code"].map(canonical).fillna("UNKNOWN")

    n = len(df)
    df = df.drop_duplicates()
    record("drop_exact_duplicates", n, len(df), "identical lines (double-scanned rows)")

    is_cancel = df["invoice"].str.startswith("C")
    cancellations = df[is_cancel].copy()
    n = len(df)
    df = df[~is_cancel]
    record("separate_cancellations", n, len(df), "invoices starting with 'C' moved to a returns table")

    n = len(df)
    df = df[(df["quantity"] > 0) & (df["price"] > 0)]
    record("drop_non_positive", n, len(df), "quantity <= 0 (stock adjustments) or price <= 0 (free / write-offs)")

    n = len(df)
    df = df[df["stock_code"].str.match(ccfg["product_code_pattern"])]
    record("drop_non_product_codes", n, len(df), "postage, fees, manual adjustments, bank charges, test codes")

    n = len(df)
    q_cap = df["quantity"].quantile(ccfg["quantity_upper_quantile"])
    df = df[df["quantity"] <= q_cap]
    record("drop_quantity_outliers", n, len(df), f"quantity above the {ccfg['quantity_upper_quantile']:.2%} "
                                                 f"quantile ({q_cap:,.0f} units)")

    df["revenue"] = df["quantity"] * df["price"]
    df["category"] = categorise(df["description"], cfg["categories"])
    df["is_guest"] = df["customer_id"].isna()
    df = df.sort_values("invoice_date", kind="stable").reset_index(drop=True)
    return CleaningResult(sales=df, cancellations=cancellations.reset_index(drop=True), log=log)
