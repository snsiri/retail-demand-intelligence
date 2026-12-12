import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_processing.ingestion import standardise_columns  # noqa: E402
from src.data_processing.synthetic import generate_transactions  # noqa: E402
from src.utils import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["forecasting"].update({"top_n_skus": 8, "test_weeks": 8, "retrain_every": 4})
    c["forecasting"]["random_forest"]["n_estimators"] = 30
    c["forecasting"]["xgboost"]["n_estimators"] = 40
    c["segmentation"]["k_range"] = [3, 4]
    return c


@pytest.fixture(scope="session")
def raw_small():
    """Small synthetic data set (fast) with all the real-data quality problems injected."""
    return standardise_columns(generate_transactions(n_customers=400, n_products=60, n_invoices=2500, seed=7))


@pytest.fixture
def tiny_raw():
    """Hand-made rows covering each cleaning rule."""
    rows = [
        ("100", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 6, "2010-01-04 10:00", 2.55, 13085, "United Kingdom"),
        ("100", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 6, "2010-01-04 10:00", 2.55, 13085, "United Kingdom"),
        ("C101", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", -6, "2010-01-05 10:00", 2.55, 13085, "United Kingdom"),
        ("102", "POST", "POSTAGE", 1, "2010-01-05 11:00", 18.0, 12345, "Germany"),
        ("103", "22423", "REGENCY CAKESTAND 3 TIER", 2, "2010-01-06 12:00", 0.0, 13085, "United Kingdom"),
        ("104", "22423", None, 4, "2010-01-06 12:00", 12.75, np.nan, "United Kingdom"),
        ("105", "22423", "REGENCY CAKESTAND 3 TIER", 1, "2010-01-07 12:00", 12.75, 14000, "France"),
        ("106", "21232", "STRAWBERRY CERAMIC TRINKET BOX", -3, "2010-01-08 09:00", 1.25, 14000, "France"),
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                                     "Customer ID", "Country"])
    return standardise_columns(df)
