"""End-to-end, reproducible pipeline.

    python -m src.pipeline                 # everything
    python -m src.pipeline --steps data segmentation
    python -m src.pipeline --config configs/config.yaml

Outputs
    data/processed/*.parquet   tables the dashboard reads
    data/processed/retail.db   SQLite database (fact/dim tables)
    models/<run_id>/           fitted models + metadata.json (model versioning)
    reports/metrics.json       headline results of the latest run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.analytics import basket, eda
from src.data_processing.cleaning import clean_transactions
from src.data_processing.database import load_to_database, run_query
from src.data_processing.ingestion import load_raw
from src.data_processing.validation import validate_clean, validate_raw
from src.evaluation.metrics import diebold_mariano, summarise
from src.features.demand import build_weekly_panel, make_supervised
from src.features.rfm import compute_rfm, rfm_scores
from src.forecasting.backtest import run_backtest, weekly_loss_series
from src.forecasting.models import MODEL_FAMILY
from src.inventory.simulation import InventoryParams, compare_policies, recommend_orders
from src.models.registry import new_run_id, save_run
from src.models.segmentation import segment_action, segment_customers
from src.utils import config_hash, dataframe_hash, get_logger, git_commit, load_config, save_json, set_seed

log = get_logger("pipeline")
STEPS = ["data", "segmentation", "forecasting", "inventory"]


def _out(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["processed_dir"]) / f"{name}.parquet"


def step_data(cfg: dict) -> dict:
    raw, source = load_raw(cfg)
    rv = validate_raw(raw)
    rv.raise_if_failed()
    res = clean_transactions(raw, cfg)
    cv = validate_clean(res.sales)
    cv.raise_if_failed()
    sales = res.sales
    sales.to_parquet(_out(cfg, "sales"), index=False)
    res.cancellations.to_parquet(_out(cfg, "cancellations"), index=False)
    res.log_frame().to_parquet(_out(cfg, "cleaning_log"), index=False)
    pd.concat([rv.frame(), cv.frame()]).to_parquet(_out(cfg, "validation_report"), index=False)

    db = cfg["paths"]["database"]
    load_to_database(sales, res.cancellations, db)
    products = run_query(db, "top_products")
    eda.abc_classification(products).to_parquet(_out(cfg, "products"), index=False)
    eda.seasonality_index(sales).to_parquet(_out(cfg, "seasonality"), index=False)
    eda.cohort_retention(sales).to_parquet(_out(cfg, "cohort_retention"))
    eda.new_vs_returning(sales).to_parquet(_out(cfg, "new_vs_returning"), index=False)
    eda.daily_revenue(sales).to_parquet(_out(cfg, "daily_revenue"), index=False)
    bk = cfg.get("basket", {})
    rules = basket.product_pairs(sales, top_n=bk.get("top_n_products", 500),
                                 min_pair_orders=bk.get("min_pair_orders", 20))
    rules.to_parquet(_out(cfg, "basket_rules"), index=False)
    log.info("Basket: %s association rules (lift >= 2: %s)", f"{len(rules):,}", f"{(rules['lift'] >= 2).sum():,}")
    log.info("Data: %s raw rows -> %s clean sales lines (source=%s)", f"{len(raw):,}", f"{len(sales):,}", source)
    return {"source": source, "raw_rows": len(raw), "clean_rows": len(sales), "data_hash": dataframe_hash(sales),
            "retention": eda.retention_indicators(sales)}


def step_segmentation(cfg: dict) -> tuple[dict, dict]:
    sales = pd.read_parquet(_out(cfg, "sales"))
    rfm = rfm_scores(compute_rfm(sales))
    seg = segment_customers(rfm, cfg, rfm["rfm_segment"])
    customers = rfm.assign(segment=seg.labels).reset_index(names="customer_id")
    customers.to_parquet(_out(cfg, "customers"), index=False)
    profile = seg.profile.reset_index()
    profile["recommended_action"] = profile["segment"].map(segment_action)
    profile.to_parquet(_out(cfg, "segment_profile"), index=False)
    seg.k_scores.to_parquet(_out(cfg, "segmentation_k_scores"), index=False)
    best = seg.k_scores.set_index("k").loc[seg.k]
    log.info("Segmentation: k=%d silhouette=%.3f ARI vs RFM rules=%.3f", seg.k, best["silhouette"],
             seg.agreement_with_rfm_rules)
    metrics = {"k": seg.k, "silhouette": float(best["silhouette"]), "davies_bouldin": float(best["davies_bouldin"]),
               "ari_vs_rfm_rules": seg.agreement_with_rfm_rules, "n_customers": len(customers),
               "segments": profile[["segment", "customers", "revenue_share"]].to_dict("records")}
    return metrics, {"segmentation_kmeans": seg.model}


def step_forecasting(cfg: dict) -> tuple[dict, dict]:
    sales = pd.read_parquet(_out(cfg, "sales"))
    panel, info = build_weekly_panel(sales, cfg["forecasting"]["top_n_skus"])
    sup = make_supervised(panel, cfg)
    t0 = time.time()
    bt = run_backtest(panel, sup, cfg)
    log.info("Backtest finished in %.0fs", time.time() - t0)

    panel.to_parquet(_out(cfg, "weekly_panel"), index=False)
    info.to_parquet(_out(cfg, "sku_info"), index=False)
    bt.forecasts.to_parquet(_out(cfg, "backtest_forecasts"), index=False)
    bt.forecasts_all.to_parquet(_out(cfg, "backtest_forecasts_all"), index=False)
    bt.future.to_parquet(_out(cfg, "future_forecasts"), index=False)

    overall = summarise(bt.forecasts, "model")
    overall["family"] = overall["model"].map(MODEL_FAMILY)
    overall = overall.sort_values("WAPE").reset_index(drop=True)
    overall.to_parquet(_out(cfg, "forecast_metrics"), index=False)
    summarise(bt.forecasts, ["model", "h"]).to_parquet(_out(cfg, "forecast_metrics_by_h"), index=False)
    summarise(bt.forecasts, ["model", "sku"]).to_parquet(_out(cfg, "forecast_metrics_by_sku"), index=False)
    imps = pd.concat([s.rename_axis("feature").reset_index(name="importance").assign(model=m)
                      for m, s in bt.importances.items()], ignore_index=True)
    imps.to_parquet(_out(cfg, "feature_importance"), index=False)

    # Is the best model significantly better than the simple historical average? (Diebold-Mariano, h=1)
    best = overall.iloc[0]["model"]
    tests = []
    for m in overall["model"]:
        if m == "historical_average":
            continue
        a, b = weekly_loss_series(bt.forecasts, m), weekly_loss_series(bt.forecasts, "historical_average")
        stat, p = diebold_mariano(a.to_numpy(), b.loc[a.index].to_numpy())
        tests.append({"model": m, "vs": "historical_average", "dm_stat": stat, "p_value": p})
    pd.DataFrame(tests).to_parquet(_out(cfg, "dm_tests"), index=False)
    log.info("Forecasting: best model %s (WAPE %.3f)", best, overall.iloc[0]["WAPE"])
    metrics = {"best_model": best, "table": overall.round(4).to_dict("records"), "dm_tests": tests,
               "n_skus": int(panel["sku"].nunique()), "n_weeks": int(panel["week"].nunique()),
               "test_weeks": cfg["forecasting"]["test_weeks"]}
    return metrics, {f"forecast_{k}": v for k, v in bt.final_models.items()}


def step_inventory(cfg: dict) -> dict:
    fa = pd.read_parquet(_out(cfg, "backtest_forecasts_all"))
    bt = pd.read_parquet(_out(cfg, "backtest_forecasts"))
    fut = pd.read_parquet(_out(cfg, "future_forecasts"))
    panel = pd.read_parquet(_out(cfg, "weekly_panel"))
    info = pd.read_parquet(_out(cfg, "sku_info"))
    params = InventoryParams.from_config(cfg)
    table, results = compare_policies(fa, panel, info.set_index("sku")["unit_price"], params,
                                      cfg["forecasting"]["horizon"])
    table["family"] = table["model"].map(MODEL_FAMILY).fillna("benchmark")
    table.to_parquet(_out(cfg, "inventory_comparison"), index=False)
    pd.concat([r.weekly.assign(model=m) for m, r in results.items()]).to_parquet(_out(cfg, "inventory_weekly"),
                                                                                 index=False)
    deployable = table[table["model"] != "perfect_foresight"]
    best_policy = deployable.iloc[0]["model"]
    recommend_orders(fut, bt, panel, info, best_policy, params).to_parquet(_out(cfg, "order_recommendations"),
                                                                            index=False)
    base = table.set_index("model").loc["historical_average"]
    best = table.set_index("model").loc[best_policy]
    log.info("Inventory: best policy %s, cost %.0f vs historical average %.0f", best_policy, best["total_cost"],
             base["total_cost"])
    return {"best_policy_model": best_policy, "table": table.round(4).to_dict("records"),
            "cost_saving_vs_historical_average": float(1 - best["total_cost"] / base["total_cost"])}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    metrics_path = Path(cfg["paths"]["reports_dir"]) / "metrics.json"
    report: dict = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}  # keep untouched steps
    report.update({"config_hash": config_hash(cfg), "git_commit": git_commit()})
    models: dict = {}
    if "data" in args.steps:
        report["data"] = step_data(cfg)
    if "segmentation" in args.steps:
        report["segmentation"], m = step_segmentation(cfg)
        models.update(m)
    if "forecasting" in args.steps:
        report["forecasting"], m = step_forecasting(cfg)
        models.update(m)
    if "inventory" in args.steps:
        report["inventory"] = step_inventory(cfg)

    run_id = new_run_id()
    report["run_id"] = run_id
    if models:
        save_run(cfg["paths"]["models_dir"], run_id, models, report)
    save_json(report, metrics_path)
    log.info("Run %s complete", run_id)
    return report


if __name__ == "__main__":
    main()
