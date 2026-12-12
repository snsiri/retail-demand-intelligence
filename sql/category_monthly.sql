-- Revenue by derived product category and month (seasonality by category).
SELECT strftime('%Y-%m', s.invoice_date) AS month, d.category,
       ROUND(SUM(s.revenue), 2) AS revenue, SUM(s.quantity) AS units
FROM fact_sales s JOIN dim_product d USING (stock_code)
GROUP BY 1, 2
ORDER BY 1, 2;
