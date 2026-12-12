-- Monthly revenue, orders, active customers and month-over-month growth (window function).
WITH monthly AS (
    SELECT strftime('%Y-%m', invoice_date)  AS month,
           SUM(revenue)                     AS revenue,
           COUNT(DISTINCT invoice)          AS orders,
           COUNT(DISTINCT customer_id)      AS active_customers,
           SUM(quantity)                    AS units
    FROM fact_sales
    GROUP BY 1
)
SELECT month,
       ROUND(revenue, 2) AS revenue,
       orders,
       active_customers,
       units,
       ROUND(revenue / orders, 2) AS avg_order_value,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month)) / LAG(revenue) OVER (ORDER BY month), 1)
           AS mom_growth_pct
FROM monthly
ORDER BY month;
