-- Value of cancellations and returns compared with gross sales of the same month.
WITH s AS (
    SELECT strftime('%Y-%m', invoice_date) AS month, SUM(amount) AS gross_sales
    FROM sales GROUP BY month
),
r AS (
    SELECT strftime('%Y-%m', invoice_date) AS month, -SUM(amount) AS returned
    FROM returns GROUP BY month
)
SELECT month,
       ROUND(gross_sales, 2)            AS gross_sales,
       ROUND(COALESCE(returned, 0), 2)  AS returned,
       ROUND(100.0 * COALESCE(returned, 0) / gross_sales, 1) AS pct_returned
FROM s
LEFT JOIN r USING (month)
WHERE month < '2011-12'
ORDER BY month;
