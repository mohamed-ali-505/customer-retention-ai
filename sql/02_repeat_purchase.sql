-- How many customers ordered once, and how much revenue repeat customers bring.
WITH per_customer AS (
    SELECT customer_id,
           COUNT(DISTINCT invoice) AS orders,
           SUM(amount)             AS revenue
    FROM sales
    WHERE cancelled_at IS NULL
    GROUP BY customer_id
)
SELECT CASE WHEN orders = 1 THEN '1 order'
            WHEN orders BETWEEN 2 AND 4 THEN '2-4 orders'
            WHEN orders BETWEEN 5 AND 9 THEN '5-9 orders'
            ELSE '10+ orders' END                                       AS order_group,
       COUNT(*)                                                         AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)               AS pct_customers,
       ROUND(SUM(revenue), 2)                                           AS revenue,
       ROUND(100.0 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 1)       AS pct_revenue
FROM per_customer
GROUP BY order_group
ORDER BY MIN(orders);
