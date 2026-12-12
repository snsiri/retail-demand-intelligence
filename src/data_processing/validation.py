"""Automated data validation. Hard checks stop the pipeline; soft checks are reported as warnings.

Kept dependency-free (plain pandas) on purpose; the same checks map one-to-one onto
pandera / Great Expectations if the project grows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

REQUIRED_RAW = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]


class DataValidationError(Exception):
    pass


@dataclass
class ValidationReport:
    stage: str
    checks: list[dict] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "", hard: bool = True) -> None:
        self.checks.append({"stage": self.stage, "check": name, "passed": bool(passed),
                            "severity": "error" if hard else "warning", "detail": detail})

    @property
    def failed_hard(self) -> list[dict]:
        return [c for c in self.checks if not c["passed"] and c["severity"] == "error"]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)

    def raise_if_failed(self) -> None:
        if self.failed_hard:
            msgs = "; ".join(f"{c['check']}: {c['detail']}" for c in self.failed_hard)
            raise DataValidationError(f"[{self.stage}] validation failed -> {msgs}")


def validate_raw(df: pd.DataFrame) -> ValidationReport:
    r = ValidationReport("raw")
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    r.add("required_columns", not missing, f"missing: {missing}" if missing else "all present")
    if missing:
        return r
    r.add("non_empty", len(df) > 0, f"{len(df):,} rows")
    r.add("invoice_date_is_datetime", pd.api.types.is_datetime64_any_dtype(df["invoice_date"]),
          str(df["invoice_date"].dtype))
    r.add("quantity_numeric", pd.api.types.is_numeric_dtype(df["quantity"]), str(df["quantity"].dtype))
    r.add("price_numeric", pd.api.types.is_numeric_dtype(df["price"]), str(df["price"].dtype))
    span = (df["invoice_date"].max() - df["invoice_date"].min()).days
    r.add("date_span_at_least_one_year", span >= 365, f"{span} days (seasonality needs >= 1 year)")
    miss_cust = df["customer_id"].isna().mean()
    r.add("customer_id_missing_rate", miss_cust < 0.4, f"{miss_cust:.1%} missing", hard=False)
    return r


def validate_clean(df: pd.DataFrame) -> ValidationReport:
    r = ValidationReport("clean")
    key_cols = ["invoice", "stock_code", "invoice_date", "quantity", "price", "revenue", "category"]
    nulls = df[key_cols].isna().sum()
    r.add("no_nulls_in_key_columns", nulls.sum() == 0, str(nulls[nulls > 0].to_dict()) if nulls.sum() else "none")
    r.add("quantity_positive", (df["quantity"] > 0).all(), f"min={df['quantity'].min()}")
    r.add("price_positive", (df["price"] > 0).all(), f"min={df['price'].min()}")
    r.add("no_cancellations", not df["invoice"].str.startswith("C").any(), "")
    r.add("no_exact_duplicates", not df.duplicated(subset=["invoice", "stock_code", "quantity", "price",
                                                            "invoice_date"]).any(),
          "repeated identical lines within an invoice", hard=False)
    err = (df["revenue"] - df["quantity"] * df["price"]).abs().max()
    r.add("revenue_consistent", err < 1e-6, f"max abs error {err:.2e}")
    other = (df["category"] == "Other").mean()
    r.add("category_coverage", other < 0.6, f"{other:.1%} of lines uncategorised", hard=False)
    r.add("dates_sorted", df["invoice_date"].is_monotonic_increasing, "")
    return r
