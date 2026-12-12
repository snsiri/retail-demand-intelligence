# Retail Intelligence & Demand Forecasting Platform

An end-to-end retail analytics system: it cleans and validates raw transactions, stores them in SQL, analyses
sales and customers, segments customers, forecasts weekly product demand with a proper experimental comparison,
and then tests whether better forecasts actually lead to better inventory decisions. Everything is served in an
interactive Streamlit dashboard.

> **Business problem.** Retailers struggle to know which products will sell, when demand will rise, and how much
> stock to hold. Too little stock loses sales and customers; too much ties up cash and warehouse space.

## Research questions and how they are answered

| # | Question | Method | Evaluation |
|---|---|---|---|
| 1 | Can historical sales accurately predict future product demand? | 8 forecasting models, from naive baselines to feature-engineered XGBoost, rolling-origin backtest | MAE, RMSE, WAPE, bias; Diebold-Mariano test vs historical average |
| 2 | Which products, categories and seasons generate the most revenue? | SQL analytics (window functions), ABC/Pareto analysis, seasonality index, keyword-derived categories | Revenue shares, seasonality index, Mann-Whitney test for the Q4 peak |
| 3 | Do purchasing patterns reveal distinct customer segments? | RFM features -> log -> scale -> K-Means, k by silhouette | Silhouette, Davies-Bouldin, bootstrap stability, agreement (ARI) with classic RFM rules, interpretability |
| 4 | Does forecasting improve inventory decisions vs simple historical averages? | Each model's forecasts drive the same order-up-to policy, replayed against actual demand | Fill rate, stockout rate, stock value, holding + lost-margin cost |

Headline numbers from the latest run are in [`reports/RESULTS.md`](reports/RESULTS.md) (generated from the
pipeline outputs, so they never drift from the code).

### Results at a glance (UCI Online Retail II, Dec 2009 - Dec 2011)

**Data.** 1,067,371 raw lines -> 1,002,755 clean sales lines (34k duplicates, 19k cancellation lines, 6k
non-positive quantity/price, 4.7k fee/postage codes, 457 bulk-order outliers removed). 13% of revenue has no
customer ID.

**Revenue drivers.** 22% of the 4,706 products generate 80% of revenue. Home Decor (22%) and Bags & Storage
(21%) are the largest categories. Revenue climbs from September to a November peak at 1.82x an average month.
The top SKU is the Regency 3-tier cakestand.

**Customer segments** (k = 4, silhouette 0.37): *Champions* are 20% of identified customers but **74% of
revenue**; *At Risk* (25%, median 185 days since last order) hold another 16%.

**Forecasting** (top-50 SKUs, weekly, 26-week walk-forward backtest, 1-4 weeks ahead):

| model | WAPE | bias | vs historical average (Diebold-Mariano p) |
|---|---|---|---|
| ETS (damped trend) | **50.3%** | -11% | significantly better (p = 0.016) |
| Ridge | 51.6% | -14% | not significant (p = 0.17) |
| XGBoost, lags only | 52.0% | -18% | not significant |
| Random forest | 52.1% | -13% | not significant |
| Historical average (12 weeks) | 52.8% | -18% | baseline |
| XGBoost, full features | 53.0% | -10% | not significant |
| Naive (last week) | 59.5% | -7% | significantly worse |
| Seasonal naive | 73.6% | +14% | significantly worse |

Wholesale demand here is spiky: one order can be 10-20x a normal week. A simple damped-trend model is the
most accurate, and the ML models only match the baseline. Engineered features do not beat lags alone on this
data. That is a genuine finding, not a failure: more model capacity does not help when the signal is dominated
by a few large, irregular orders.

**Inventory** (order-up-to policy, lead time 1 week, 95% target service level): every forecast-driven policy
beats the historical-average policy, cutting holding + lost-margin cost by **6-20%**. The cheapest is
**naive** (-20%), even though it is among the least accurate. With a lost sale costing 40% of price and a week of
holding 0.5%, stockouts are ~80x more expensive than stock, so the policy that carries the most stock wins. The
ranking is the same at 97.5% and 99% service levels. **Accuracy and decision quality are different things.**
Even perfect foresight reaches only a 93.7% fill rate: the storage cap (10 weeks of average demand) cannot hold
the largest single wholesale orders.

Full tables: [`reports/RESULTS.md`](reports/RESULTS.md). Without the download, the pipeline runs end to end on
synthetic data with the same schema (numbers then illustrate the method only).

## What makes this more than a notebook

* **Experimental comparison, not one model.** Naive, historical average, seasonal naive, ETS, Ridge, Random
  Forest, XGBoost on lags only, and XGBoost on the full feature set. The last two isolate the value of feature
  engineering (an ablation), and a Diebold-Mariano test checks whether differences are statistically significant.
* **Leakage-safe validation.** Direct multi-horizon forecasting where every feature is computed at the forecast
  origin, walk-forward re-training, and a unit test that changes future demand and asserts no feature changes.
* **Decision-making evaluation.** A model with slightly better RMSE is not necessarily the better inventory policy.
  The simulation lets each model set its own safety stock from *its own* past errors, so a model only earns lower
  stock by actually being more accurate. A perfect-foresight run sizes the remaining opportunity.
* **Reproducibility.** One config file, fixed seeds, automated data validation with hard/soft checks, a cleaning
  audit trail, a file-based model registry (code commit + config hash + data hash + metrics per run), unit tests,
  CI, a Dockerfile, and documented dependencies.

## Architecture

```
raw transactions ──► ingestion ──► validation (raw) ──► cleaning (+ audit log) ──► validation (clean)
                                                                │
                         ┌──────────────────────────────────────┼──────────────────────────────┐
                         ▼                                      ▼                              ▼
                 SQLite (fact/dim)                     RFM features                 weekly demand panel
                 SQL KPIs, ABC                         K-Means segments             leakage-safe features
                         │                                      │                              │
                         │                                      │              rolling-origin backtest (8 models)
                         │                                      │                              │
                         │                                      │                  inventory simulation
                         ▼                                      ▼                              ▼
                ────────────────────────── Streamlit dashboard + model registry ──────────────────────────
```

## Repository layout

```
retail-intelligence/
├── app/                      Streamlit dashboard
│   ├── dashboard.py          router: dark theme, logo, top navigation over the 8 pages
│   ├── utils.py              design system (glass cards, animated KPI cards, insight cards), cached loaders,
│   │                         Plotly dark theme, fixed colour mapping
│   ├── static/               logo and icon
│   └── views/                overview · sales · forecasting · customers · inventory · insights · models ·
│                             explorer
├── configs/config.yaml       every parameter (paths, cleaning rules, models, inventory costs, seed)
├── data/                     raw/ and processed/ (generated; see data/README.md)
├── notebooks/                01 data understanding · 02 EDA · 03 segmentation · 04 forecasting · 05 evaluation
├── scripts/                  download_data.py · validate_preprocessing.py · make_report.py · build_notebooks.py
├── sql/                      schema + analyst queries (window functions, CTEs)
├── src/
│   ├── data_processing/      ingestion, synthetic data, cleaning, validation, SQLite layer
│   ├── features/             RFM features, weekly panel + forecasting features
│   ├── models/               K-Means segmentation, model registry
│   ├── forecasting/          model zoo, walk-forward backtest, empirical prediction intervals
│   ├── evaluation/           MAE/RMSE/WAPE/bias, Diebold-Mariano test
│   ├── inventory/            (R, S) policy simulation, order recommendations
│   ├── analytics/            seasonality, cohorts, retention, ABC, market-basket rules, insight generator
│   └── pipeline.py           reproducible end-to-end run
├── tests/                    unit tests (cleaning rules, leakage, metrics, simulation invariants)
├── Dockerfile · requirements.txt · pyproject.toml · .github/workflows/ci.yml
```

## Interactive dashboard

A "command centre" design with eight pages in a top navigation bar, in a **light and a dark theme**. It follows
the visitor's system setting at first; the **Light mode / Dark mode** button in every page header switches
Streamlit's widgets and the app's own charts and cards together. Each theme has its own chart palette, validated
against its own surface (not an automatic colour flip). The layout is **responsive**: KPI cards reflow from one
row to two per line, columns stack on phones, stat rows go two-up, and controls wrap instead of overflowing.
KPI cards count up from zero using the real figures (they replay only when the numbers change); nothing is
simulated as live data.

| Page | What it answers | Try this |
|------|-----------------|----------|
| Overview | Revenue, orders, growth and business health | Pick a period (all time, a year, last 6 months, or a custom range). KPIs show year-on-year change when the same months a year earlier exist. Health checks (repeat rate, retention, returns, forecast accuracy, fill rate) are each marked Healthy or Watch with a target. Global footprint map, top findings, and three actions linked to their pages. |
| Sales | Trends, products, geography, baskets | The period is shared with the Overview. Click a bar segment to drill into a month and category. Products tab: a product performance heatmap (top N products by month; switch to "share of the product's own year" to compare seasonal shapes). Geography: click a country. Bought together: bundle map by frequency and lift. |
| Forecasting | Future demand and how sure we are | Pick a product, model and backtest horizon. The chart shows actuals, the backtest forecast and the next 4 weeks with 80% and 95% prediction intervals. Actual-vs-predicted scatter, interval width by horizon, and a 4-week plan for all 50 products (CSV). |
| Customers | Segments, RFM, behaviour | Click a segment to focus the page: the scatter filters, a spotlight shows its metrics, action, products and countries, and the campaign planner switches to it. Lasso customers to profile and export them. |
| Inventory | Stock recommendations and risk | Open "Policy assumptions" to change service level, lead time and costs; every policy is re-simulated. The risk matrix plots each product's value at stake against its own backtest error, splits them into Critical / Core / Volatile / Routine, and recommends an action. Order plan with CSV. |
| Insights Lab | Findings from the data, in plain English | Filter by topic. Each finding is computed (year-on-year growth over months complete in both years, seasonality, revenue at risk, segment value, bundles, returns, forecasting and inventory results) and written from a template; analyses the data can't support are skipped. |
| Model Performance | Which model to trust | Compare 8 forecasters on WAPE, MAE, RMSE or bias; Diebold-Mariano significance; feature importance; error by horizon and by product; preprocessing experiment, cleaning audit trail, validation checks and the model registry. |
| Explorer | The full story of one product or customer | Search any of the 4,706 products or 5,845 customers. Click a row marked "click a row" to jump; `?product=` / `?customer=` URLs are shareable. |

**Prediction intervals** (`src/forecasting/intervals.py`) are split-conformal: residuals from the walk-forward
backtest are scaled by each product's average weekly demand before the backtest, and per-horizon quantiles give
the band. Coverage is checked honestly by calibrating on the first half of backtest weeks and testing on the
second half. With ETS, the 80% interval covers 73% and the 95% interval covers 91%: below target, because the
held-out half contains the Christmas peak, which the calibration half never saw. The page says so.

**Not included on purpose:** 3D charts (they distort comparisons), camera or CCTV panels (there is no such data),
and fabricated "live" feeds.

"Bought together" comes from exact association rules (support, confidence, lift) computed from a sparse order x
product matrix over the 500 most frequently ordered products (`src/analytics/basket.py`, `basket:` in the config).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py      # UCI Online Retail II (~45 MB). Skip it to run on synthetic data.
python -m src.pipeline               # clean -> SQL -> segments -> backtest -> inventory simulation
python scripts/make_report.py        # writes reports/RESULTS.md
streamlit run app/dashboard.py       # open http://localhost:8501
pytest -q                            # tests
```

Without the UCI file the pipeline generates **synthetic data with the identical schema and the same data-quality
problems** (cancellations, missing customers, fee codes, duplicates), so the code, tests, CI and Docker image run
anywhere. The dashboard flags clearly when it is showing synthetic data.

Docker:

```bash
docker build -t retail-intelligence .
docker run -d --name retail-intelligence -p 8501:8501 retail-intelligence   # then open http://localhost:8501
docker stop retail-intelligence
```

The build installs dependencies and runs the full pipeline (`python -m src.pipeline`) inside the image, so the
dashboard starts with fresh results. If `data/raw/` holds the UCI file it is used; otherwise synthetic data. Verified
with Docker Desktop 4.101 (engine 29.10): the build takes about 9 minutes, about 4 of them for the backtest, and the
image is 1.64 GB. The image installs `xgboost-cpu` (same `xgboost` module, without the CUDA build and NVIDIA
libraries; `requirements.txt` keeps plain `xgboost` because `xgboost-cpu` has no macOS wheels), and saved models are
zlib-compressed. The in-container run reproduces the local results (best model ETS, WAPE 0.502) and all tests pass
inside it: `docker run --rm retail-intelligence python -m pytest -q`.

## Methodology

### 1. Data cleaning and validation
Rules, each logged with the rows it removes: drop rows missing keys; unify descriptions per stock code;
drop exact duplicates; move cancellations (`C` invoices) to a returns table; drop non-positive quantity/price;
drop non-product codes (postage, fees, manual adjustments) by pattern; drop extreme quantity outliers. Guest lines
(no customer ID) stay in sales and forecasting but are excluded from segmentation. Validation runs before and after
cleaning; hard failures stop the pipeline.

### 2. Exploratory analysis
SQL queries (`sql/`) compute KPIs, monthly growth (`LAG`), Pareto shares (running `SUM() OVER`), category
seasonality, country mix, weekday x hour patterns and return rates. Pandas adds seasonality indices, cohort
retention and new-vs-returning revenue. Products are categorised by description keywords because the dataset has
no category field.

### 3. Customer segmentation
RFM per customer, `log1p` (RFM is heavily skewed), standardisation, K-Means for k in 3-8 (k = 2 usually maximises
silhouette but is useless to a marketing team). Clusters are named from their centroids (Champions, Loyal,
New/Promising, At Risk, Needs Attention, Hibernating) and each gets a recommended action. The segmentation is
compared with classic RFM-quintile rules (ARI) and checked for bootstrap stability.

### 4. Demand forecasting
* **Target:** weekly units for the top-50 revenue SKUs (daily wholesale demand is too sparse).
* **Direct multi-horizon:** one row per (SKU, origin week, horizon 1-4); one global model learns every horizon.
* **Features (all at the origin):** lags 1-12, rolling means/stds, EWM, expanding mean, same-week-last-year,
  intermittency (zero-week share, weeks since last sale), price ratio, level, and calendar features of the target
  week (week-of-year cycle, weeks to Christmas, peak season). Demand features are divided by the SKU's 12-week level.
* **Robust targets:** demand is divided by the SKU's lifetime mean to date, and ML models are trained on
  `log1p` of that ratio. WAPE is minimised by the median, and squared error on raw wholesale demand chases
  one-off bulk orders: without this, Ridge reached a WAPE of 180-240%.
* **No tuning on the test window:** the scale and target transform were chosen on a validation window (the 26
  weeks *before* the test window) with `scripts/validate_preprocessing.py`. Results are in
  `reports/preprocessing_validation.csv`.
* **Validation:** rolling origin over the last 26 weeks; ML models re-trained every 4 weeks on rows whose target week
  is already observed.
* **Metrics:** WAPE (headline: robust to zero weeks, weights SKUs by volume), MAE, RMSE, bias; Diebold-Mariano test
  (HLN-corrected) on weekly 1-step losses vs the historical average.

### 5. Inventory simulation
Periodic review, order-up-to level S = forecast of demand over lead time + review period + mean past error +
z·σ. The mean and standard deviation (σ) come from that model's own past cumulative errors that were already
observable at decision time, so a systematically biased model is corrected the way a planner would correct it. Lost sales,
minimum order quantity, and a storage cap in weeks of cover. All policies start with the same stock and face the
same actual demand. Outputs: fill rate, stockout rate, average stock value, holding cost, lost-margin cost, and a
downloadable next-order plan.

## Limitations

* Sales are used as demand. Real demand during stockouts is censored, so true demand is under-estimated.
* Forecast accuracy on this data is limited (WAPE ~50%) by lumpy wholesale orders. Customer-level order
  forecasting, or Croston/TSB-style intermittent models, are the natural next step.
* The storage cap binds on the largest orders, so no policy exceeds ~94% fill rate. Real capacity data would
  replace the weeks-of-cover rule.
* Deterministic lead time, no supplier capacity, and stylised costs (fractions of unit price).
* Keyword categories are approximate; a product master file would replace them.
* Forecasting covers the top-50 SKUs. The long tail would need intermittent-demand methods (Croston/TSB) or
  hierarchical reconciliation.
* Results on synthetic data demonstrate the method only.

## Extending

* **Store Sales (Kaggle, Favorita):** store x product-family daily sales with promotions, oil price and holidays.
  `build_weekly_panel` is the only dataset-specific function the forecasting module needs: map
  `(store_nbr, family) -> sku`, `sales -> demand`, then reuse the backtest and simulation unchanged.
* PostgreSQL: the `.sql` files are ANSI apart from `strftime`; swap the connection in `database.py`.
* Probabilistic forecasts (quantile XGBoost) to set safety stock directly from predicted quantiles.

## Data licence

UCI Online Retail II, Chen, D. (2019), CC BY 4.0, https://doi.org/10.24432/C5CG6D
