"""Load raw transactions from the UCI Online Retail II file, or generate a synthetic stand-in."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data_processing.synthetic import generate_transactions
from src.utils import get_logger

log = get_logger(__name__)

RAW_COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def _find_uci_file(cfg: dict) -> Path | None:
    raw_dir = Path(cfg["paths"]["raw_dir"])
    for name in cfg["data"]["uci_filenames"]:
        if (raw_dir / name).exists():
            return raw_dir / name
    return None


def _read_uci(path: Path) -> pd.DataFrame:
    """Read the UCI file. The .xlsx has one sheet per year and is slow to parse, so cache it as parquet."""
    cache = path.with_suffix(".parquet")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        log.info("Reading cached %s", cache.name)
        return pd.read_parquet(cache)
    log.info("Parsing %s (first run only, can take a few minutes)", path.name)
    if path.suffix == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str}, encoding="unicode_escape")
    # Excel stores some descriptions/codes as numbers; make text columns uniformly text (keeping NaN).
    for col in ("Invoice", "StockCode", "Description", "Country"):
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    df.to_parquet(cache, index=False)
    return df


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RAW_COLUMNS)
    missing = set(RAW_COLUMNS.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    df = df[list(RAW_COLUMNS.values())].copy()
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    return df


def load_raw(cfg: dict) -> tuple[pd.DataFrame, str]:
    """Return (raw transactions with standardised column names, data source label)."""
    source = cfg["data"]["source"]
    uci_path = _find_uci_file(cfg)
    if source == "uci" and uci_path is None:
        raise FileNotFoundError("data.source is 'uci' but no UCI file was found in data/raw. "
                                "Run `python scripts/download_data.py` first.")
    if source in ("auto", "uci") and uci_path is not None:
        return standardise_columns(_read_uci(uci_path)), "uci_online_retail_ii"

    log.warning("UCI Online Retail II not found in data/raw - generating SYNTHETIC data with the same schema. "
                "Run `python scripts/download_data.py` to use the real dataset.")
    s = cfg["data"]["synthetic"]
    key = hashlib.sha256(json.dumps({**s, "seed": cfg["seed"]}, sort_keys=True).encode()).hexdigest()[:10]
    cache = Path(cfg["paths"]["raw_dir"]) / f"synthetic_{key}.parquet"
    if cache.exists():
        log.info("Using cached synthetic data %s", cache.name)
        return standardise_columns(pd.read_parquet(cache)), "synthetic"
    raw = generate_transactions(n_customers=s["n_customers"], n_products=s["n_products"], n_invoices=s["n_invoices"],
                                start=s["start"], end=s["end"], seed=cfg["seed"])
    raw.to_parquet(cache, index=False)
    return standardise_columns(raw), "synthetic"
