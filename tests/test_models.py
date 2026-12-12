import numpy as np
import pandas as pd
import pytest

from src.data_processing.cleaning import clean_transactions
from src.evaluation.metrics import bias, diebold_mariano, mae, rmse, summarise, wape
from src.features.demand import build_weekly_panel, make_supervised
from src.features.rfm import compute_rfm, rfm_scores
from src.forecasting.backtest import run_backtest
from src.forecasting.models import ets_forecast
from src.inventory.simulation import PERFECT, InventoryParams, compare_policies, recommend_orders
from src.models.segmentation import name_clusters, segment_customers


def test_metrics_known_values():
    y, yhat = np.array([10, 0, 5]), np.array([8, 1, 5])
    assert mae(y, yhat) == pytest.approx(1.0)
    assert rmse(y, yhat) == pytest.approx(np.sqrt(5 / 3))
    assert wape(y, yhat) == pytest.approx(3 / 15)
    assert bias(y, yhat) == pytest.approx(-1 / 15)
    assert np.isnan(wape(np.zeros(3), np.ones(3)))


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 200), rng.normal(0, 3, 200)
    stat, p = diebold_mariano(e_good, e_bad)
    assert stat < 0 and p < 0.01
    _, p_same = diebold_mariano(e_good, e_good + 1e-9 * rng.normal(size=200))
    assert p_same > 0.05 or np.isnan(p_same)


def test_ets_handles_degenerate_series():
    assert np.allclose(ets_forecast(np.zeros(30), 4, 52), 0)
    f = ets_forecast(np.r_[np.full(40, 10.0)], 4, 52)
    assert f.shape == (4,) and np.all(f >= 0)


def test_name_clusters_unique():
    c = pd.DataFrame({"recency": [-1.0, -0.8, 1.2, 0.2], "frequency": [1.5, 0.2, -1, 0.5],
                      "monetary": [1.4, 0.1, -1, 0.6]})
    names = name_clusters(c)
    assert names[0] == "Champions" and len(set(names.values())) == 4


@pytest.fixture(scope="module")
def pipeline_outputs(raw_small, cfg):
    sales = clean_transactions(raw_small, cfg).sales
    panel, info = build_weekly_panel(sales, cfg["forecasting"]["top_n_skus"])
    sup = make_supervised(panel, cfg)
    return sales, panel, info, run_backtest(panel, sup, cfg)


def test_segmentation_reproducible(pipeline_outputs, cfg):
    rfm = rfm_scores(compute_rfm(pipeline_outputs[0]))
    a = segment_customers(rfm, cfg, rfm["rfm_segment"])
    b = segment_customers(rfm, cfg, rfm["rfm_segment"])
    assert a.k in (3, 4) and (a.labels == b.labels).all()
    assert np.isclose(a.profile["revenue_share"].sum(), 1)


def test_backtest_shape_and_no_future_origins(pipeline_outputs, cfg):
    _, panel, _, bt = pipeline_outputs
    f = bt.forecasts
    assert set(f["model"]) == set(cfg["forecasting"]["models"])
    assert f["origin"].nunique() == cfg["forecasting"]["test_weeks"]
    assert (f["target_week"] > f["origin"]).all() and (f["target_week"] <= panel["week"].max()).all()
    assert (f["y_pred"] >= 0).all() and f["y_pred"].notna().all()
    assert (bt.future["origin"] == panel["week"].max()).all()
    m = summarise(f)
    assert m["WAPE"].notna().all()


def test_inventory_simulation_invariants(pipeline_outputs, cfg):
    _, panel, info, bt = pipeline_outputs
    params = InventoryParams.from_config(cfg)
    table, results = compare_policies(bt.forecasts_all, panel, info.set_index("sku")["unit_price"], params,
                                      cfg["forecasting"]["horizon"])
    for r in results.values():
        w = r.weekly
        assert (w["on_hand_end"] >= -1e-9).all()
        assert np.allclose(w["sales"] + w["lost"], w["demand"])
        assert (w["order_qty"][w["order_qty"] > 0] >= params.min_order_qty).all()
    t = table.set_index("model")
    assert t.loc[PERFECT, "fill_rate"] >= t["fill_rate"].drop(PERFECT).min()
    assert ((t["fill_rate"] >= 0) & (t["fill_rate"] <= 1)).all()


def test_higher_service_level_holds_more_stock(pipeline_outputs, cfg):
    _, panel, info, bt = pipeline_outputs
    price = info.set_index("sku")["unit_price"]
    lo, _ = compare_policies(bt.forecasts_all, panel, price, InventoryParams.from_config(cfg, service_level=0.8),
                             4, models=["historical_average"], include_perfect=False)
    hi, _ = compare_policies(bt.forecasts_all, panel, price, InventoryParams.from_config(cfg, service_level=0.99),
                             4, models=["historical_average"], include_perfect=False)
    assert hi["avg_inventory_units"].iat[0] > lo["avg_inventory_units"].iat[0]
    assert hi["fill_rate"].iat[0] >= lo["fill_rate"].iat[0]


def test_order_recommendations(pipeline_outputs, cfg):
    _, panel, info, bt = pipeline_outputs
    rec = recommend_orders(bt.future, bt.forecasts, panel, info, "xgboost", InventoryParams.from_config(cfg))
    assert len(rec) == len(info) and (rec["suggested_order"] >= 0).all()
    assert ((rec["suggested_order"] == 0) | (rec["suggested_order"] >= cfg["inventory"]["min_order_qty"])).all()


def test_basket_rules_match_hand_computed_values():
    import pandas as pd
    from src.analytics.basket import product_pairs, unique_pairs
    # orders: 1={A,B}, 2={A,B}, 3={A,C}, 4={D}
    sales = pd.DataFrame({"invoice": ["1", "1", "2", "2", "3", "3", "4"],
                          "stock_code": ["A", "B", "A", "B", "A", "C", "D"]})
    rules = product_pairs(sales, top_n=10, min_pair_orders=1).set_index(["antecedent", "consequent"])
    ab, ba = rules.loc[("A", "B")], rules.loc[("B", "A")]
    assert ab["pair_orders"] == 2 and ab["support"] == 0.5
    assert abs(ab["confidence"] - 2 / 3) < 1e-12 and ba["confidence"] == 1.0
    assert abs(ab["lift"] - 2 * 4 / (3 * 2)) < 1e-12 and ab["lift"] == ba["lift"]
    assert ("A", "D") not in rules.index                      # never co-occur
    assert len(unique_pairs(rules.reset_index())) == len(rules) // 2
    assert product_pairs(sales, top_n=10, min_pair_orders=3).empty


def test_empirical_intervals_reach_nominal_coverage_on_held_out_origins():
    import numpy as np
    import pandas as pd
    from src.forecasting.intervals import add_intervals, coverage_check, residual_quantiles, sku_scale
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2020-01-06", periods=120, freq="W-MON")
    panel = pd.DataFrame([(s, w, 50.0 * (i + 1)) for i, s in enumerate("AB") for w in weeks],
                         columns=["sku", "week", "demand"])
    rows = []
    for o in weeks[60:110]:
        for s, level in (("A", 50.0), ("B", 100.0)):
            for h in (1, 2):
                noise = rng.normal(0, 0.2 * h) * level            # error grows with level and horizon
                rows.append((s, o, h, o + pd.Timedelta(weeks=h), "m", level, level + noise))
    bt = pd.DataFrame(rows, columns=["sku", "origin", "h", "target_week", "model", "y_pred", "y_true"])
    scale = sku_scale(panel, weeks[60])
    assert scale.to_dict() == {"A": 50.0, "B": 100.0}
    cov = coverage_check(bt, scale).set_index("level")
    assert abs(cov.loc[0.80, "empirical"] - 0.80) < 0.12 and abs(cov.loc[0.95, "empirical"] - 0.95) < 0.08
    q = residual_quantiles(bt, scale)
    assert (q.loc[2, "q_hi_95"] - q.loc[2, "q_lo_95"]) > (q.loc[1, "q_hi_95"] - q.loc[1, "q_lo_95"])
    out = add_intervals(bt.assign(y_pred=0.0), q, scale)
    assert (out[["lo_80", "lo_95"]] >= 0).all().all() and (out["hi_95"] >= out["hi_80"]).all()


def test_insights_use_comparable_months_and_skip_unsupported_findings():
    import pandas as pd
    from src.analytics.insights import comparable_years, returns, yoy_growth
    dates = pd.to_datetime(["2010-01-15", "2010-02-15", "2010-03-15", "2011-01-15", "2011-02-15", "2011-03-02"])
    sales = pd.DataFrame({"invoice_date": dates, "revenue": [100, 100, 999, 110, 120, 50.0],
                          "category": ["A"] * 6, "invoice": list("abcdef"), "stock_code": ["10001"] * 6,
                          "country": ["UK"] * 6})
    prev, cur, label = comparable_years(sales)          # March 2011 is partial -> compare Jan-Feb only
    assert label == "Jan–Feb 2011 vs 2010" and prev["revenue"].sum() == 200 and cur["revenue"].sum() == 230
    assert yoy_growth(sales).big == "+15.0%"
    assert yoy_growth(sales[sales["invoice_date"].dt.year == 2011]) is None   # one year only: no YoY claim
    canc = pd.DataFrame({"stock_code": ["M", "POST"], "quantity": [-1, -1], "price": [500.0, 20.0],
                         "description": ["Manual", "POSTAGE"], "invoice": ["C1", "C2"]})
    assert returns(canc, sales) is None                  # fee / adjustment codes are not product returns
