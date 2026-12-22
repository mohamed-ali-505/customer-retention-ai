-- Monthly revenue, orders and active customers, without fully cancelled lines.
-- December 2011 is left out because the data stops on the 9th.
SELECT strftime('%Y-%m', invoice_date)  AS month,
       ROUND(SUM(amount), 2)            AS revenue,
       COUNT(DISTINCT invoice)          AS orders,
       COUNT(DISTINCT customer_id)      AS customers,
       ROUND(SUM(amount) / COUNT(DISTINCT invoice), 2) AS revenue_per_order
FROM sales
WHERE cancelled_at IS NULL
  AND invoice_date < '2011-12-01'
GROUP BY month
ORDER BY month;
