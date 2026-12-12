-- Headline KPIs for the whole period.
SELECT
    ROUND(SUM(revenue), 2)                                   AS total_revenue,
    COUNT(DISTINCT invoice)                                  AS n_orders,
    COUNT(DISTINCT customer_id)                              AS n_customers,
    COUNT(DISTINCT stock_code)                               AS n_products,
    ROUND(SUM(revenue) / COUNT(DISTINCT invoice), 2)         AS avg_order_value,
    SUM(quantity)                                            AS units_sold,
    MIN(invoice_date)                                        AS first_date,
    MAX(invoice_date)                                        AS last_date
FROM fact_sales;
