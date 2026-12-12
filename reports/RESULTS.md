# Results (run `20261203T233307Z`, data source: **uci_online_retail_ii**)

## Data
- Raw rows: 1,067,371 -> clean sales lines: 1,002,755
- Repeat-customer rate: 72.3%; average month-1 cohort retention: 21.0%; guest revenue share: 13.5%

## Customer segmentation
K-Means on log-RFM, k = 4 chosen by silhouette (0.368; Davies-Bouldin 0.93). Agreement with classic RFM-quintile rules: ARI 0.44.

| segment | customers | customer_share | revenue_share | recency_median | frequency_median | monetary_median |
|---|---|---|---|---|---|---|
| Champions | 1198 | 20.5% | 73.7% | 17 | 13 | £4,836 |
| At Risk | 1444 | 24.7% | 16.3% | 185 | 4 | £1,441 |
| New / Promising | 1251 | 21.4% | 6.3% | 25 | 3 | £708 |
| Needs Attention | 1952 | 33.4% | 3.8% | 402 | 1 | £272 |

## Demand forecasting
50 SKUs, 105 weeks, rolling-origin backtest over the last 26 weeks, horizons 1-4 weeks (all horizons pooled).

| model | family | WAPE | MAE | RMSE | Bias | DM p vs hist. avg |
|---|---|---|---|---|---|---|
| ets | statistical | 0.503 | 134.80 | 250.29 | -0.113 | 0.016 |
| ridge | linear | 0.516 | 138.46 | 263.39 | -0.142 | 0.167 |
| xgboost_lags_only | ml | 0.520 | 139.54 | 274.37 | -0.177 | 0.508 |
| random_forest | ml | 0.521 | 139.82 | 264.44 | -0.125 | 0.623 |
| historical_average | baseline | 0.528 | 141.64 | 266.74 | -0.179 | nan |
| xgboost | ml | 0.530 | 142.22 | 274.39 | -0.097 | 0.905 |
| naive | baseline | 0.595 | 159.55 | 279.49 | -0.068 | 0.037 |
| seasonal_naive | baseline | 0.736 | 197.27 | 351.13 | +0.139 | 0.000 |

## Inventory simulation
Order-up-to policy (lead time 1w, review 1w, target service level 95%) replayed against actual demand over the backtest weeks.

| model | fill_rate | stockout_rate | avg_inventory_value | holding_cost | stockout_cost | total_cost |
|---|---|---|---|---|---|---|
| perfect_foresight | 93.7% | 2.1% | £8,251 | £1,073 | £19,522 | £20,595 |
| naive | 90.0% | 7.0% | £99,103 | £12,883 | £33,954 | £46,838 |
| seasonal_naive | 89.3% | 8.3% | £85,209 | £11,077 | £38,299 | £49,376 |
| ridge | 87.5% | 10.0% | £67,722 | £8,804 | £44,159 | £52,963 |
| xgboost | 87.3% | 11.1% | £65,674 | £8,538 | £45,419 | £53,956 |
| xgboost_lags_only | 87.0% | 10.9% | £64,772 | £8,420 | £45,720 | £54,140 |
| ets | 86.9% | 11.8% | £64,118 | £8,335 | £46,745 | £55,080 |
| random_forest | 86.7% | 12.4% | £62,822 | £8,167 | £47,019 | £55,186 |
| historical_average | 85.9% | 13.2% | £60,080 | £7,810 | £50,704 | £58,514 |

Best deployable policy: **naive**, total cost -20.0% vs the historical-average policy.
