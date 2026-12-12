"""Generate the analysis notebooks in notebooks/ from the cell definitions below.

Notebooks are kept thin: logic lives in src/ (tested, reused by the pipeline and dashboard) and the
notebooks narrate the analysis. Regenerate with:  python scripts/build_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
import plotly.express as px, plotly.graph_objects as go
from src.utils import load_config
cfg = load_config()
P = pathlib.Path(cfg["paths"]["processed_dir"])
load = lambda name: pd.read_parquet(P / f"{name}.parquet")
pd.set_option("display.float_format", "{:,.3f}".format)"""

NOTEBOOKS = {
    "01_data_understanding": [
        ("md", "# 01 · Data understanding & cleaning\n\nGoal: understand the raw transaction file, quantify its "
               "quality problems and justify each cleaning rule.\n\n*Prerequisite:* `python -m src.pipeline` "
               "(or run the cells below, which call the same functions)."),
        ("code", SETUP),
        ("code", "from src.data_processing.ingestion import load_raw\nraw, source = load_raw(cfg)\n"
                 "print(source, raw.shape)\nraw.head()"),
        ("code", "raw.describe(include='all').T"),
        ("md", "## Data-quality profile\nCancellations, missing customers, non-product codes and non-positive "
               "quantities/prices are the main issues."),
        ("code", "profile = pd.Series({\n"
                 "    'cancellation lines (C invoices)': raw['invoice'].str.startswith('C').mean(),\n"
                 "    'missing customer_id': raw['customer_id'].isna().mean(),\n"
                 "    'exact duplicate lines': raw.duplicated().mean(),\n"
                 "    'quantity <= 0': (raw['quantity'] <= 0).mean(),\n"
                 "    'price <= 0': (raw['price'] <= 0).mean(),\n"
                 "    'non-product stock codes': "
                 "(~raw['stock_code'].str.match(cfg['cleaning']['product_code_pattern'])).mean(),\n"
                 "})\nprofile.to_frame('share of rows')"),
        ("code", "raw.loc[~raw['stock_code'].str.match(cfg['cleaning']['product_code_pattern']), 'stock_code']"
                 ".value_counts().head(15)"),
        ("md", "## Cleaning audit trail\nEach rule logs how many rows it removed (`src/data_processing/cleaning.py`)."),
        ("code", "from src.data_processing.cleaning import clean_transactions\nres = clean_transactions(raw, cfg)\n"
                 "res.log_frame()"),
        ("code", "from src.data_processing.validation import validate_raw, validate_clean\n"
                 "pd.concat([validate_raw(raw).frame(), validate_clean(res.sales).frame()])"),
        ("md", "**Decisions.** Cancellations are kept in a separate returns table (return-rate analysis) rather than "
               "netted against sales, because the original sale may predate the data window. Guest lines (no "
               "customer ID) stay in sales and forecasting but are excluded from customer segmentation."),
    ],
    "02_eda": [
        ("md", "# 02 · Exploratory data analysis\n\nRevenue trends, seasonality, products, categories and customers. "
               "Aggregates come from SQL (`sql/*.sql`) over the SQLite database built by the pipeline."),
        ("code", SETUP + "\nfrom src.data_processing.database import run_query\nDB = cfg['paths']['database']"),
        ("code", "run_query(DB, 'kpi_summary').T"),
        ("code", "monthly = run_query(DB, 'monthly_revenue')\n"
                 "px.line(monthly, x='month', y='revenue', title='Monthly revenue')"),
        ("code", "monthly[['month', 'revenue', 'orders', 'active_customers', 'avg_order_value', 'mom_growth_pct']]"),
        ("md", "## Seasonality\nIndex = average revenue of a calendar month / average month (complete months only)."),
        ("code", "seas = load('seasonality'); px.bar(seas, x='month_name', y='seasonality_index')"),
        ("code", "cm = run_query(DB, 'category_monthly')\n"
                 "px.area(cm, x='month', y='revenue', color='category', title='Revenue by category')"),
        ("md", "## Product concentration (ABC)"),
        ("code", "products = load('products')\nproducts.groupby('abc_class').agg(n=('stock_code','size'), "
                 "revenue=('revenue','sum')).assign(share=lambda d: d.revenue/d.revenue.sum())"),
        ("code", "products.head(15)[['stock_code','description','category','revenue','cumulative_share_pct']]"),
        ("code", "px.bar(run_query(DB, 'country_revenue').head(12), x='country', y='revenue', "
                 "title='Revenue by country (top 12)')"),
        ("md", "## Customers and retention"),
        ("code", "from src.analytics.eda import retention_indicators\nsales = load('sales')\n"
                 "pd.Series(retention_indicators(sales))"),
        ("code", "cohort = load('cohort_retention').iloc[:, :13]\n"
                 "px.imshow(cohort, color_continuous_scale='Blues', aspect='auto', zmax=0.6, "
                 "title='Monthly cohort retention')"),
        ("md", "**Statistical check.** Is Q4 revenue genuinely higher, or noise? Compare weekly revenue in Sep-Nov "
               "with the rest of the year using a Mann-Whitney U test (weekly revenue is skewed, so non-parametric)."),
        ("code", "from scipy.stats import mannwhitneyu\nd = load('daily_revenue').set_index('invoice_date')"
                 "['revenue'].resample('W').sum()\nd = d[d > 0]\npeak = d[d.index.month.isin([9,10,11])]\n"
                 "rest = d[~d.index.month.isin([9,10,11])]\nprint(f'median peak {peak.median():,.0f} vs rest "
                 "{rest.median():,.0f}')\nmannwhitneyu(peak, rest, alternative='greater')"),
    ],
    "03_customer_segmentation": [
        ("md", "# 03 · Customer segmentation\n\nRFM features -> log transform -> standardise -> K-Means. "
               "k chosen by silhouette over an interpretable range, compared against classic RFM-quintile rules."),
        ("code", SETUP),
        ("code", "from src.features.rfm import compute_rfm, rfm_scores\nsales = load('sales')\n"
                 "rfm = rfm_scores(compute_rfm(sales))\nrfm.describe()"),
        ("md", "RFM variables are heavily right-skewed, which is why the pipeline applies `log1p` before scaling "
               "(K-Means uses Euclidean distance and would otherwise be dominated by a few large wholesalers)."),
        ("code", "px.histogram(rfm, x='monetary', nbins=80, log_y=True, title='Monetary (raw)')"),
        ("code", "from src.models.segmentation import segment_customers\n"
                 "seg = segment_customers(rfm, cfg, rfm['rfm_segment'])\nseg.k_scores"),
        ("code", "px.line(seg.k_scores, x='k', y='silhouette', markers=True, title='Silhouette by k')"),
        ("code", "seg.profile"),
        ("code", "print('Adjusted Rand index vs RFM rules:', round(seg.agreement_with_rfm_rules, 3))\n"
                 "pd.crosstab(seg.labels, rfm['rfm_segment'], normalize='index').round(2)"),
        ("md", "**Stability check.** Re-fit on bootstrap samples and measure agreement with the full-data labels. "
               "Stable segments are a prerequisite for using them in campaigns."),
        ("code", "from sklearn.metrics import adjusted_rand_score\nfrom src.models.segmentation import _pipeline, "
                 "FEATURES\nX = rfm[FEATURES].astype(float)\nscores = []\nfor b in range(10):\n"
                 "    idx = X.sample(frac=0.8, random_state=b).index\n"
                 "    m = _pipeline(seg.k, b, 10).fit(X.loc[idx])\n"
                 "    scores.append(adjusted_rand_score(seg.model.predict(X.loc[idx]), m.predict(X.loc[idx])))\n"
                 "print(f'bootstrap ARI: mean {np.mean(scores):.3f}, min {np.min(scores):.3f}')"),
    ],
    "04_demand_forecasting": [
        ("md", "# 04 · Demand forecasting\n\nWeekly units for the top-revenue SKUs. Direct multi-horizon models "
               "(h = 1..4 weeks) with leakage-safe features, evaluated by a rolling-origin backtest."),
        ("code", SETUP),
        ("code", "panel, info = load('weekly_panel'), load('sku_info')\nprint(panel['sku'].nunique(), 'SKUs,', "
                 "panel['week'].nunique(), 'weeks')\ninfo.head(10)"),
        ("code", "sku = info['sku'].iat[0]\npx.line(panel[panel.sku == sku], x='week', y='demand', "
                 "title=f'Weekly demand - {info.description.iat[0]}')"),
        ("md", "## Intermittency\nShare of zero-demand weeks per SKU: high values favour robust baselines and "
               "explain why MAPE is unusable (division by zero) and WAPE is reported instead."),
        ("code", "panel.groupby('sku')['demand'].apply(lambda s: (s == 0).mean()).describe()"),
        ("md", "## Features\nAll demand features are computed at the forecast origin and scaled by the SKU's "
               "12-week level so one global model fits every SKU. `tests/test_features.py::"
               "test_no_leakage_features_only_use_past` proves that changing future demand never changes a feature."),
        ("code", "from src.features.demand import make_supervised, feature_sets\nsup = make_supervised(panel, cfg)\n"
                 "feature_sets(cfg)"),
        ("code", "sup[feature_sets(cfg)['full'] + ['y_s']].corr()['y_s'].sort_values()"),
        ("md", "## Backtest results (from the pipeline run)"),
        ("code", "load('forecast_metrics')"),
        ("code", "by_h = load('forecast_metrics_by_h')\npx.line(by_h, x='h', y='WAPE', color='model', markers=True)"),
        ("code", "load('dm_tests')"),
        ("code", "imp = load('feature_importance')\nimp[imp.model == 'xgboost'].head(15)"),
    ],
    "05_model_evaluation": [
        ("md", "# 05 · Model evaluation: accuracy vs decisions\n\nA forecast with lower RMSE is not automatically "
               "a better inventory policy. Here each model's forecasts drive the same order-up-to policy against "
               "actual demand."),
        ("code", SETUP),
        ("code", "fm = load('forecast_metrics').set_index('model')\ninv = load('inventory_comparison')"
                 ".set_index('model')\ncmp = fm[['WAPE', 'RMSE', 'Bias']].join(inv[['fill_rate', 'stockout_rate', "
                 "'avg_inventory_value', 'total_cost']], how='outer')\ncmp.sort_values('total_cost')"),
        ("code", "c = cmp.dropna()\nprint('Spearman rank correlation WAPE vs total cost:', "
                 "round(c['WAPE'].rank().corr(c['total_cost'].rank()), 3))\n"
                 "px.scatter(c.reset_index(), x='WAPE', y='total_cost', text='model', "
                 "title='Accuracy vs inventory cost')"),
        ("md", "## Sensitivity: does the ranking hold under other cost assumptions?"),
        ("code", "from src.inventory.simulation import InventoryParams, compare_policies\n"
                 "fa, panel, info = load('backtest_forecasts_all'), load('weekly_panel'), load('sku_info')\n"
                 "price = info.set_index('sku')['unit_price']\nrows = []\n"
                 "for sl in [0.85, 0.95, 0.99]:\n    for margin in [0.2, 0.4, 0.6]:\n"
                 "        p = InventoryParams.from_config(cfg, service_level=sl, margin_rate=margin)\n"
                 "        t, _ = compare_policies(fa, panel, price, p, cfg['forecasting']['horizon'], "
                 "include_perfect=False)\n"
                 "        rows.append({'service_level': sl, 'margin_rate': margin, 'best': t.iloc[0]['model'],\n"
                 "                     'saving_vs_hist_avg': 1 - t.iloc[0]['total_cost'] / "
                 "t.set_index('model').loc['historical_average', 'total_cost']})\npd.DataFrame(rows)"),
        ("md", "## Limitations\n- Lost-sales simulation uses observed sales as demand; true demand during real "
               "stockouts is censored.\n- Lead time is deterministic and there is no supplier capacity limit.\n"
               "- Costs are stylised fractions of price; with real margins the ranking should be re-checked.\n"
               "- Results on synthetic data demonstrate the method only."),
    ],
}


def cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": [cell(k, s) for k, s in cells], "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                           "language_info": {"name": "python"}}}
        (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
