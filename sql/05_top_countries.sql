-- Revenue and customers by country.
SELECT country,
       COUNT(DISTINCT customer_id) AS customers,
       ROUND(SUM(amount), 2)       AS revenue,
       ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1) AS pct_revenue
FROM sales
WHERE cancelled_at IS NULL
GROUP BY country
ORDER BY revenue DESC
LIMIT 10;
