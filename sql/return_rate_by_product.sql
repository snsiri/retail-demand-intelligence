-- Return rate per product: cancelled units / sold units (products with >= 100 units sold).
WITH sold AS (SELECT stock_code, SUM(quantity) AS units_sold FROM fact_sales GROUP BY stock_code),
     ret  AS (SELECT stock_code, -SUM(quantity) AS units_returned FROM fact_returns GROUP BY stock_code)
SELECT s.stock_code, d.description, d.category, s.units_sold,
       COALESCE(r.units_returned, 0) AS units_returned,
       ROUND(100.0 * COALESCE(r.units_returned, 0) / s.units_sold, 2) AS return_rate_pct
FROM sold s
LEFT JOIN ret r USING (stock_code)
JOIN dim_product d USING (stock_code)
WHERE s.units_sold >= 100
ORDER BY return_rate_pct DESC;
