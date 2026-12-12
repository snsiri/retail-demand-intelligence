import numpy as np
import pandas as pd
import pytest

from src.data_processing.cleaning import clean_transactions
from src.features.demand import build_weekly_panel, feature_sets, make_supervised
from src.features.rfm import compute_rfm, rfm_scores


@pytest.fixture(scope="module")
def sales(raw_small, cfg):
    return clean_transactions(raw_small, cfg).sales


@pytest.fixture(scope="module")
def panel_sup(sales, cfg):
    panel, info = build_weekly_panel(sales, cfg["forecasting"]["top_n_skus"])
    return panel, info, make_supervised(panel, cfg)


def test_panel_is_complete_grid(panel_sup, cfg):
    panel, info, _ = panel_sup
    n_weeks = panel["week"].nunique()
    assert len(panel) == n_weeks * cfg["forecasting"]["top_n_skus"]
    assert (panel["week"].dt.dayofweek == 0).all()          # weeks start on Monday
    assert (panel["demand"] >= 0).all() and panel["price"].notna().all()
    assert list(info["revenue_rank"]) == list(range(1, len(info) + 1))


def test_panel_matches_transactions(sales, panel_sup):
    panel, _, _ = panel_sup
    sku = panel["sku"].iat[0]
    week = panel.loc[(panel["sku"] == sku) & (panel["demand"] > 0), "week"].iat[0]
    s = sales[(sales["stock_code"] == sku) & (sales["invoice_date"] >= week) &
              (sales["invoice_date"] < week + pd.Timedelta(days=7))]
    assert panel.loc[(panel["sku"] == sku) & (panel["week"] == week), "demand"].iat[0] == s["quantity"].sum()


def test_no_leakage_features_only_use_past(panel_sup, cfg):
    """Changing demand AFTER an origin must not change any feature at that origin."""
    panel, _, sup = panel_sup
    origin = sorted(panel["week"].unique())[-10]
    tampered = panel.copy()
    tampered.loc[tampered["week"] > origin, "demand"] *= 100
    sup2 = make_supervised(tampered, cfg)
    feats = feature_sets(cfg)["full"]
    a = sup[sup["origin"] == origin].sort_values(["sku", "h"])[feats].reset_index(drop=True)
    b = sup2[sup2["origin"] == origin].sort_values(["sku", "h"])[feats].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_targets_are_future_demand(panel_sup):
    panel, _, sup = panel_sup
    row = sup.dropna(subset=["y"]).iloc[0]
    actual = panel.loc[(panel["sku"] == row["sku"]) & (panel["week"] == row["target_week"]), "demand"].iat[0]
    assert row["y"] == actual
    assert row["target_week"] == row["origin"] + pd.Timedelta(weeks=int(row["h"]))
    lag1 = panel.loc[(panel["sku"] == row["sku"]) & (panel["week"] == row["origin"]), "demand"].iat[0]
    assert row["lag_1"] == lag1


def test_rfm(sales):
    rfm = compute_rfm(sales)
    assert rfm.index.is_unique and (rfm["frequency"] >= 1).all() and (rfm["recency"] >= 1).all()
    assert np.isclose(rfm["monetary"].sum(), sales.dropna(subset=["customer_id"])["revenue"].sum())
    scored = rfm_scores(rfm)
    assert scored[["R", "F", "M"]].isin([1, 2, 3, 4, 5]).all().all()
    # most recent customers get the highest recency score
    assert scored.loc[scored["recency"].idxmin(), "R"] == 5
