-- Revenue and customers by country.
SELECT country,
       ROUND(SUM(revenue), 2) AS revenue,
       COUNT(DISTINCT customer_id) AS customers,
       COUNT(DISTINCT invoice) AS orders,
       ROUND(SUM(revenue) / COUNT(DISTINCT invoice), 2) AS avg_order_value
FROM fact_sales
GROUP BY country
ORDER BY revenue DESC;
