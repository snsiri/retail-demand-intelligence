# Data

| folder | contents | in git? |
|---|---|---|
| `raw/` | `online_retail_II.xlsx` from UCI (run `python scripts/download_data.py`), its parquet cache, or cached synthetic data | no |
| `processed/` | clean tables, features, forecasts and simulation outputs written by `python -m src.pipeline`; `retail.db` SQLite database | no |

## UCI Online Retail II

All transactions of a UK-based, non-store online retailer (mostly wholesale customers) between
01/12/2009 and 09/12/2011, about 1.07M invoice lines. Licence: CC BY 4.0.

| column | meaning |
|---|---|
| Invoice | 6-digit invoice number; starts with `C` for cancellations |
| StockCode | 5-digit product code (+ optional letter); non-products such as `POST`, `M`, `DOT`, `BANK CHARGES` |
| Description | product name |
| Quantity | units per line (negative for cancellations/adjustments) |
| InvoiceDate | timestamp |
| Price | unit price in GBP |
| Customer ID | 5-digit customer number; missing for ~23% of lines |
| Country | customer's country |

## Synthetic fallback

If the UCI file is absent, `src/data_processing/synthetic.py` generates data with the same schema and the same
data-quality problems so that the pipeline, tests and dashboard run anywhere. Numbers produced on synthetic
data illustrate the method; they are not findings about a real retailer.

## Store Sales (Kaggle)

The Favorita *Store Sales - Time Series Forecasting* data (store x product family x day) is a natural second
dataset for validating the forecasting module at store level. It requires a Kaggle account and accepting the
competition rules, so it is not downloaded automatically - see the README's "Extending" section.
