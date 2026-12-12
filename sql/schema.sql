-- Star-like schema for the cleaned retail data.
CREATE TABLE fact_sales (
    invoice      TEXT    NOT NULL,
    stock_code   TEXT    NOT NULL,
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    price        REAL    NOT NULL CHECK (price > 0),
    revenue      REAL    NOT NULL,
    invoice_date TEXT    NOT NULL,
    customer_id  REAL,
    country      TEXT
);
CREATE TABLE fact_returns (
    invoice      TEXT, stock_code TEXT, quantity INTEGER, price REAL, revenue REAL,
    invoice_date TEXT, customer_id REAL, country TEXT
);
CREATE TABLE dim_product (
    stock_code   TEXT PRIMARY KEY,
    description  TEXT,
    category     TEXT,
    median_price REAL
);
CREATE TABLE dim_customer (
    customer_id    REAL PRIMARY KEY,
    country        TEXT,
    first_purchase TEXT,
    last_purchase  TEXT
);
CREATE INDEX idx_sales_date ON fact_sales (invoice_date);
CREATE INDEX idx_sales_stock ON fact_sales (stock_code);
CREATE INDEX idx_sales_customer ON fact_sales (customer_id);
