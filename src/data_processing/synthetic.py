"""Synthetic transaction generator with the exact schema of UCI Online Retail II.

Used so the whole pipeline, test-suite and dashboard run out of the box (CI, Docker,
reviewers without the dataset). It reproduces the properties that matter for the analysis:

* strong Q4 seasonality and a Christmas trading break; no Saturday trading
* Zipf-like product popularity and category-specific seasonality (Christmas, garden)
* heterogeneous customers (heavy wholesalers vs occasional buyers), acquisition and churn
* the data-quality problems found in the real file: cancellations ("C" invoices),
  missing customer IDs, duplicates, fee/postage codes, zero prices, missing descriptions,
  and a few extreme bulk-order lines.

Results on synthetic data demonstrate the method only; the README reports both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLORS = ["RED", "BLUE", "PINK", "WHITE", "IVORY", "GREEN", "BLACK", "CREAM", "GOLD", "SILVER", "PASTEL", "NAVY"]
STYLES = ["SPOTTY", "PAISLEY", "REGENCY", "WOODLAND", "STRIPED", "POLKADOT", "VINTAGE", "ENAMEL", "GLASS",
          "WOODEN", "ZINC", "LACE", "RETRO", "SCANDINAVIAN", "MOROCCAN"]

# Nouns are chosen so the keyword categoriser in config.yaml recovers the intended category.
CATEGORY_NOUNS = {
    "Christmas & Seasonal": ["CHRISTMAS BAUBLE", "ADVENT CALENDAR", "XMAS STOCKING", "SNOWFLAKE GARLAND",
                             "REINDEER ORNAMENT", "SANTA FIGURE", "EASTER EGG"],
    "Bags & Storage": ["JUMBO BAG", "STORAGE TIN", "SHOPPING BAG", "TRINKET BOX", "STORAGE JAR", "WICKER BASKET"],
    "Kitchen & Dining": ["MUG", "TEA SET", "CAKE STAND", "BAKING SET", "DINNER PLATE", "BOWL", "MILK JUG", "NAPKIN SET"],
    "Candles & Lighting": ["T-LIGHT HOLDER", "CANDLE", "LANTERN", "NIGHT LIGHT", "TABLE LAMP"],
    "Home Decor": ["PHOTO FRAME", "METAL SIGN", "WALL CLOCK", "MIRROR", "CUSHION COVER", "DOORMAT", "HANGING HEART"],
    "Stationery & Gifts": ["GREETING CARD", "WRAP SHEET", "NOTEBOOK", "PENCIL SET", "STICKER SHEET", "GIFT TAGS", "RIBBON REEL"],
    "Garden & Outdoor": ["GARDEN KNEELER", "WATERING CAN", "PLANT POT", "BIRD FEEDER", "FLOWER POT"],
    "Toys & Kids": ["TOY CAR", "CHILDRENS APRON", "RAG DOLL", "BOARD GAME", "SPACEBOY RUCKSACK", "PLAYHOUSE KIT"],
}
CATEGORY_PRICE = {  # median unit price (GBP)
    "Christmas & Seasonal": 1.6, "Bags & Storage": 2.1, "Kitchen & Dining": 2.5, "Candles & Lighting": 2.9,
    "Home Decor": 3.8, "Stationery & Gifts": 0.85, "Garden & Outdoor": 4.2, "Toys & Kids": 3.2,
}
CATEGORY_WEIGHT = {
    "Christmas & Seasonal": 0.12, "Bags & Storage": 0.16, "Kitchen & Dining": 0.18, "Candles & Lighting": 0.12,
    "Home Decor": 0.17, "Stationery & Gifts": 0.12, "Garden & Outdoor": 0.06, "Toys & Kids": 0.07,
}
# Month multipliers (Jan..Dec)
GLOBAL_SEASON = np.array([0.75, 0.70, 0.85, 0.80, 0.85, 0.85, 0.85, 0.90, 1.15, 1.30, 1.60, 1.00])
CHRISTMAS_SEASON = np.array([0.05, 0.03, 0.03, 0.05, 0.05, 0.10, 0.25, 0.60, 1.40, 2.40, 3.00, 1.20])
GARDEN_SEASON = np.array([0.40, 0.55, 1.10, 1.60, 1.80, 1.60, 1.30, 0.90, 0.60, 0.40, 0.30, 0.30])
WEEKDAY = np.array([1.00, 1.10, 1.05, 1.15, 0.90, 0.00, 0.60])  # Mon..Sun, no Saturday trading
COUNTRIES = ["United Kingdom", "Germany", "France", "EIRE", "Netherlands", "Spain", "Belgium",
             "Switzerland", "Portugal", "Australia", "Norway", "Italy", "Sweden"]
COUNTRY_P = np.array([0.885, 0.022, 0.02, 0.018, 0.01, 0.008, 0.007, 0.006, 0.006, 0.005, 0.005, 0.004, 0.004])
PACKS = np.array([1, 2, 3, 4, 6, 8, 12, 24, 48])
PACK_P = np.array([0.12, 0.14, 0.07, 0.10, 0.14, 0.05, 0.24, 0.10, 0.04])


def _products(n: int, rng: np.random.Generator) -> pd.DataFrame:
    cats = list(CATEGORY_NOUNS)
    cat = rng.choice(cats, size=n, p=np.array([CATEGORY_WEIGHT[c] for c in cats]))
    codes = rng.choice(np.arange(20000, 90000), size=n, replace=False).astype(str)
    suffix = np.where(rng.random(n) < 0.15, rng.choice(list("ABCDEFGHJKLMNPS"), size=n), "")
    names, seen = [], set()
    for c in cat:
        while True:
            name = f"{rng.choice(COLORS)} {rng.choice(STYLES)} {rng.choice(CATEGORY_NOUNS[c])}"
            if name not in seen:
                seen.add(name)
                names.append(name)
                break
    price = np.array([CATEGORY_PRICE[c] for c in cat]) * rng.lognormal(0, 0.45, n)
    popularity = rng.zipf(1.6, n).astype(float)
    popularity = np.minimum(popularity, np.quantile(popularity, 0.99)) * rng.lognormal(0, 0.5, n)
    trend = rng.normal(0, 0.25, n)  # yearly log-growth, some products grow, some decline
    return pd.DataFrame({"stock_code": np.char.add(codes, suffix), "description": names, "category": cat,
                         "base_price": np.round(np.maximum(price, 0.19), 2), "popularity": popularity, "trend": trend})


def _season_matrix(products: pd.DataFrame) -> np.ndarray:
    """(12, n_products) multiplier of each product's demand by calendar month."""
    m = np.tile(GLOBAL_SEASON[:, None], (1, len(products)))
    m[:, (products["category"] == "Christmas & Seasonal").to_numpy()] = CHRISTMAS_SEASON[:, None]
    m[:, (products["category"] == "Garden & Outdoor").to_numpy()] = GARDEN_SEASON[:, None]
    return m


def generate_transactions(n_customers: int = 4500, n_products: int = 450, n_invoices: int = 22000,
                          start: str = "2009-12-01", end: str = "2011-12-09", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products = _products(n_products, rng)
    season = _season_matrix(products)
    days = pd.date_range(start, end, freq="D")
    n_days = len(days)
    t_years = (days - days[0]).days.to_numpy() / 365.0

    # --- customers -------------------------------------------------------------------------------
    cust_id = np.arange(12346, 12346 + n_customers)
    acquired = np.where(rng.random(n_customers) < 0.35, 0, rng.integers(0, n_days, n_customers))
    lifetime = rng.exponential(520, n_customers).astype(int) + 30
    churned = np.minimum(acquired + lifetime, n_days + 10_000 * (rng.random(n_customers) < 0.3))
    rate = rng.lognormal(0, 1.0, n_customers)                # purchase frequency propensity
    basket = np.clip(rng.lognormal(np.log(12), 0.6, n_customers), 1, 120)
    country = rng.choice(COUNTRIES, size=n_customers, p=COUNTRY_P / COUNTRY_P.sum())

    # --- invoice days ----------------------------------------------------------------------------
    day_w = GLOBAL_SEASON[days.month - 1] * WEEKDAY[days.dayofweek] * np.exp(0.10 * t_years)
    xmas_break = ((days.month == 12) & (days.day >= 23)) | ((days.month == 1) & (days.day <= 3))
    day_w = np.where(xmas_break, 0, day_w)
    inv_day = np.sort(rng.choice(n_days, size=n_invoices, p=day_w / day_w.sum()))

    codes_arr = products["stock_code"].to_numpy()
    desc_arr = products["description"].to_numpy()
    base_price = products["base_price"].to_numpy()
    rows = []
    invoice_no = 489434
    guest_mask = rng.random(n_invoices) < 0.12
    hours_p = np.array([0.03, 0.08, 0.12, 0.15, 0.16, 0.14, 0.12, 0.10, 0.07, 0.03])
    for d in np.unique(inv_day):
        n_today = int((inv_day == d).sum())
        active = np.flatnonzero((acquired <= d) & (churned > d))
        if active.size == 0:
            continue
        w = rate[active] / rate[active].sum()
        buyers = rng.choice(active, size=n_today, p=w)
        month = days[d].month - 1
        p_prod = products["popularity"].to_numpy() * season[month] * np.exp(products["trend"].to_numpy() * t_years[d])
        p_prod = p_prod / p_prod.sum()
        for b in buyers:
            guest = bool(guest_mask[invoice_no - 489434])
            n_lines = int(min(1 + rng.poisson(basket[b]), n_products // 2))
            items = rng.choice(n_products, size=n_lines, replace=False, p=p_prod)
            ts = days[d] + pd.Timedelta(hours=7 + int(rng.choice(10, p=hours_p)), minutes=int(rng.integers(0, 60)))
            qty = rng.choice(PACKS, size=n_lines, p=PACK_P)
            price = base_price[items]
            qty = np.where(price > 8, np.minimum(qty, 6), qty)
            price = np.round(price * rng.normal(1, 0.03, n_lines) * np.where(rng.random(n_lines) < 0.05, 0.85, 1), 2)
            for i, q, p in zip(items, qty, price):
                rows.append((str(invoice_no), codes_arr[i], desc_arr[i], int(q), ts,
                             float(max(p, 0.1)), np.nan if guest else float(cust_id[b]),
                             "United Kingdom" if guest else country[b]))
            invoice_no += 1

    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                                     "Customer ID", "Country"])
    return _inject_noise(df, rng, end=pd.Timestamp(end))


def _inject_noise(df: pd.DataFrame, rng: np.random.Generator, end: pd.Timestamp) -> pd.DataFrame:
    n = len(df)
    # Cancellations: negative copies of earlier lines on a "C" invoice a few days later.
    canc = df.sample(frac=0.02, random_state=int(rng.integers(1e9))).copy()
    canc["Invoice"] = "C" + (581588 + np.arange(len(canc))).astype(str)
    canc["Quantity"] = -canc["Quantity"]
    canc["InvoiceDate"] = np.minimum(canc["InvoiceDate"] + pd.to_timedelta(rng.integers(0, 20, len(canc)), unit="D"), end)
    # Exact duplicate lines (double-scanned rows).
    dups = df.sample(frac=0.006, random_state=int(rng.integers(1e9)))
    # Fees / postage / manual adjustments that are not product demand.
    fee_idx = rng.choice(n, size=int(n * 0.003), replace=False)
    fees = df.iloc[fee_idx].copy()
    code = rng.choice(["POST", "M", "DOT", "BANK CHARGES"], size=len(fees), p=[0.6, 0.2, 0.15, 0.05])
    fees["StockCode"] = code
    fees["Description"] = pd.Series(code).map({"POST": "POSTAGE", "M": "Manual", "DOT": "DOTCOM POSTAGE",
                                                "BANK CHARGES": "Bank Charges"}).to_numpy()
    fees["Quantity"] = 1
    fees["Price"] = np.round(rng.uniform(1, 40, len(fees)), 2)
    # Extreme bulk-order lines, most of which get cancelled (as in the real data).
    bulk = df.sample(n=4, random_state=int(rng.integers(1e9))).copy()
    bulk["Quantity"] = rng.integers(10_000, 80_000, len(bulk))
    bulk_c = bulk.iloc[:3].copy()
    bulk_c["Invoice"] = "C" + (591588 + np.arange(len(bulk_c))).astype(str)
    bulk_c["Quantity"] = -bulk_c["Quantity"]

    out = pd.concat([df, canc, dups, fees, bulk, bulk_c], ignore_index=True)
    zero = rng.random(len(out)) < 0.001
    out.loc[zero, "Price"] = 0.0
    missing_desc = rng.random(len(out)) < 0.002
    out.loc[missing_desc, "Description"] = np.nan
    return out.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
