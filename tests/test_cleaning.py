import pytest

from src.data_processing.cleaning import categorise, clean_transactions
from src.data_processing.validation import DataValidationError, validate_clean, validate_raw


def test_each_cleaning_rule(tiny_raw, cfg):
    cfg = {**cfg, "cleaning": {**cfg["cleaning"], "quantity_upper_quantile": 1.0}}
    res = clean_transactions(tiny_raw, cfg)
    steps = res.log_frame().set_index("step")["rows_removed"]
    assert steps["drop_exact_duplicates"] == 1
    assert steps["separate_cancellations"] == 1
    assert steps["drop_non_positive"] == 2          # price 0 and quantity -3
    assert steps["drop_non_product_codes"] == 1     # POST
    assert len(res.cancellations) == 1
    assert set(res.sales["invoice"]) == {"100", "104", "105"}


def test_missing_description_is_filled_from_stock_code(tiny_raw, cfg):
    res = clean_transactions(tiny_raw, cfg)
    assert (res.sales.loc[res.sales["invoice"] == "104", "description"] == "REGENCY CAKESTAND 3 TIER").all()


def test_guest_flag_and_revenue(tiny_raw, cfg):
    s = clean_transactions(tiny_raw, cfg).sales
    assert s.loc[s["invoice"] == "104", "is_guest"].all()
    assert (s["revenue"] == s["quantity"] * s["price"]).all()


def test_clean_output_passes_validation(raw_small, cfg):
    res = clean_transactions(raw_small, cfg)
    validate_raw(raw_small).raise_if_failed()
    validate_clean(res.sales).raise_if_failed()


def test_validation_catches_bad_data(raw_small, cfg):
    s = clean_transactions(raw_small, cfg).sales.copy()
    s.loc[s.index[0], "quantity"] = -5
    with pytest.raises(DataValidationError):
        validate_clean(s).raise_if_failed()


def test_validation_requires_columns(raw_small):
    report = validate_raw(raw_small.drop(columns=["price"]))
    assert report.failed_hard


@pytest.mark.parametrize("desc,expected", [
    ("WHITE HANGING HEART T-LIGHT HOLDER", "Candles & Lighting"),
    ("JUMBO BAG RED RETROSPOT", "Bags & Storage"),
    ("PAPER CHAIN KIT 50'S CHRISTMAS", "Christmas & Seasonal"),
    ("ASSORTED COLOUR BIRD ORNAMENT", "Home Decor"),
    ("GREETING CARD", "Stationery & Gifts"),       # contains 'TIN' as a substring - must not be 'Bags'
    ("SOMETHING UNRELATED", "Other"),
])
def test_categorise(cfg, desc, expected):
    import pandas as pd
    assert categorise(pd.Series([desc]), cfg["categories"]).iat[0] == expected
