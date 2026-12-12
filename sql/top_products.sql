-- Products ranked by revenue, with their share and cumulative share (Pareto / ABC analysis).
WITH p AS (
    SELECT s.stock_code, d.description, d.category,
           SUM(s.revenue) AS revenue, SUM(s.quantity) AS units, COUNT(DISTINCT s.invoice) AS orders
    FROM fact_sales s JOIN dim_product d USING (stock_code)
    GROUP BY s.stock_code
)
SELECT stock_code, description, category,
       ROUND(revenue, 2) AS revenue, units, orders,
       ROUND(100.0 * revenue / SUM(revenue) OVER (), 3) AS revenue_share_pct,
       ROUND(100.0 * SUM(revenue) OVER (ORDER BY revenue DESC ROWS UNBOUNDED PRECEDING)
             / SUM(revenue) OVER (), 2) AS cumulative_share_pct,
       RANK() OVER (ORDER BY revenue DESC) AS revenue_rank
FROM p
ORDER BY revenue DESC;
