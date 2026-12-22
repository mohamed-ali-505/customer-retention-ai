-- Share of revenue from each tenth of customers, from the biggest spenders down.
WITH per_customer AS (
    SELECT customer_id, SUM(amount) AS revenue
    FROM sales
    WHERE cancelled_at IS NULL
    GROUP BY customer_id
),
ranked AS (
    SELECT revenue, NTILE(10) OVER (ORDER BY revenue DESC) AS decile
    FROM per_customer
)
SELECT decile,
       COUNT(*)               AS customers,
       ROUND(SUM(revenue), 2) AS revenue,
       ROUND(100.0 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 1) AS pct_revenue
FROM ranked
GROUP BY decile
ORDER BY decile;
