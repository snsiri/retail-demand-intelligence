"""SQLite storage layer. Clean data is loaded into a star-like schema and the business KPIs used by
the dashboard are computed with the SQL files in `sql/` (kept as plain .sql so they read like
analyst queries and port to PostgreSQL unchanged)."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.utils import ROOT

SQL_DIR = ROOT / "sql"


def connect(db_path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


def load_to_database(sales: pd.DataFrame, cancellations: pd.DataFrame, db_path: str | Path) -> None:
    """(Re)build the database: fact_sales, fact_returns, dim_product, dim_customer."""
    Path(db_path).unlink(missing_ok=True)
    with closing(connect(db_path)) as con, con:  # closing() releases the file (matters on Windows)
        con.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
        fact = sales.assign(invoice_date=sales["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                            customer_id=sales["customer_id"].astype("float"))
        fact[["invoice", "stock_code", "quantity", "price", "revenue", "invoice_date", "customer_id", "country"]] \
            .to_sql("fact_sales", con, if_exists="append", index=False)
        ret = cancellations.assign(invoice_date=cancellations["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                                   customer_id=cancellations["customer_id"].astype("float"),
                                   revenue=cancellations["quantity"] * cancellations["price"])
        ret[["invoice", "stock_code", "quantity", "price", "revenue", "invoice_date", "customer_id", "country"]] \
            .to_sql("fact_returns", con, if_exists="append", index=False)
        products = (sales.groupby("stock_code")
                    .agg(description=("description", "first"), category=("category", "first"),
                         median_price=("price", "median"))
                    .reset_index())
        products.to_sql("dim_product", con, if_exists="append", index=False)
        cust = sales.dropna(subset=["customer_id"]).groupby("customer_id").agg(
            country=("country", lambda s: s.mode().iat[0]),
            first_purchase=("invoice_date", "min"), last_purchase=("invoice_date", "max")).reset_index()
        cust["customer_id"] = cust["customer_id"].astype("float")
        cust["first_purchase"] = cust["first_purchase"].dt.strftime("%Y-%m-%d %H:%M:%S")
        cust["last_purchase"] = cust["last_purchase"].dt.strftime("%Y-%m-%d %H:%M:%S")
        cust.to_sql("dim_customer", con, if_exists="append", index=False)


def run_query(db_path: str | Path, name: str, params: dict | None = None) -> pd.DataFrame:
    """Run sql/<name>.sql and return the result."""
    sql = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    with closing(connect(db_path)) as con:
        return pd.read_sql_query(sql, con, params=params or {})


def list_queries() -> list[str]:
    return sorted(p.stem for p in SQL_DIR.glob("*.sql") if p.stem != "schema")
