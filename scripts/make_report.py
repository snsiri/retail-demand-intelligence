"""Write reports/RESULTS.md from the latest pipeline outputs (so reported numbers never drift from the code).

    python scripts/make_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.utils import load_config  # noqa: E402


def md_table(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    P = Path(cfg["paths"]["processed_dir"])
    m = json.loads((Path(cfg["paths"]["reports_dir"]) / "metrics.json").read_text())
    load = lambda n: pd.read_parquet(P / f"{n}.parquet")  # noqa: E731

    out = [f"# Results (run `{m['run_id']}`, data source: **{m['data']['source']}**)", ""]
    if m["data"]["source"] == "synthetic":
        out += ["> Generated on synthetic data with the UCI schema. Numbers illustrate the method, not a real "
                "retailer. Download the UCI file and re-run the pipeline for real results.", ""]

    d = m["data"]
    out += ["## Data", f"- Raw rows: {d['raw_rows']:,} -> clean sales lines: {d['clean_rows']:,}",
            f"- Repeat-customer rate: {d['retention']['repeat_customer_rate']:.1%}; average month-1 cohort retention: "
            f"{d['retention']['month1_retention_avg']:.1%}; guest revenue share: "
            f"{d['retention']['guest_revenue_share']:.1%}", ""]

    s = m["segmentation"]
    prof = load("segment_profile")[["segment", "customers", "customer_share", "revenue_share", "recency_median",
                                     "frequency_median", "monetary_median"]]
    out += ["## Customer segmentation",
            f"K-Means on log-RFM, k = {s['k']} chosen by silhouette ({s['silhouette']:.3f}; Davies-Bouldin "
            f"{s['davies_bouldin']:.2f}). Agreement with classic RFM-quintile rules: ARI {s['ari_vs_rfm_rules']:.2f}.",
            "", md_table(prof, {"customer_share": "{:.1%}", "revenue_share": "{:.1%}", "recency_median": "{:.0f}",
                                "frequency_median": "{:.0f}", "monetary_median": "£{:,.0f}"}), ""]

    f = load("forecast_metrics")
    dm = load("dm_tests").set_index("model")
    f["DM p vs hist. avg"] = f["model"].map(dm["p_value"])
    fc = m["forecasting"]
    out += ["## Demand forecasting",
            f"{fc['n_skus']} SKUs, {fc['n_weeks']} weeks, rolling-origin backtest over the last {fc['test_weeks']} "
            "weeks, horizons 1-4 weeks (all horizons pooled).", "",
            md_table(f[["model", "family", "WAPE", "MAE", "RMSE", "Bias", "DM p vs hist. avg"]],
                     {"WAPE": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "Bias": "{:+.3f}",
                      "DM p vs hist. avg": "{:.3f}"}), ""]

    inv = load("inventory_comparison")
    out += ["## Inventory simulation",
            f"Order-up-to policy (lead time {cfg['inventory']['lead_time_weeks']}w, review "
            f"{cfg['inventory']['review_period_weeks']}w, target service level {cfg['inventory']['service_level']:.0%})"
            " replayed against actual demand over the backtest weeks.", "",
            md_table(inv[["model", "fill_rate", "stockout_rate", "avg_inventory_value", "holding_cost",
                          "stockout_cost", "total_cost"]],
                     {"fill_rate": "{:.1%}", "stockout_rate": "{:.1%}", "avg_inventory_value": "£{:,.0f}",
                      "holding_cost": "£{:,.0f}", "stockout_cost": "£{:,.0f}", "total_cost": "£{:,.0f}"}), "",
            f"Best deployable policy: **{m['inventory']['best_policy_model']}**, total cost "
            f"{-m['inventory']['cost_saving_vs_historical_average']:+.1%} vs the historical-average policy.", ""]

    path = Path(cfg["paths"]["reports_dir"]) / "RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
