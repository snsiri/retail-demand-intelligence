-- When do customers order? Revenue by weekday (0 = Sunday) and hour.
SELECT CAST(strftime('%w', invoice_date) AS INTEGER) AS weekday,
       CAST(strftime('%H', invoice_date) AS INTEGER) AS hour,
       ROUND(SUM(revenue), 2) AS revenue,
       COUNT(DISTINCT invoice) AS orders
FROM fact_sales
GROUP BY 1, 2
ORDER BY 1, 2;
