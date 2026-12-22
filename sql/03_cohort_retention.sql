-- For each first-purchase month: how many customers bought again N months later.
-- The first cohort (2009-12) also contains older customers, because the data starts there.
WITH active AS (
    SELECT DISTINCT customer_id,
           CAST(strftime('%Y', invoice_date) AS INTEGER) * 12
         + CAST(strftime('%m', invoice_date) AS INTEGER) AS month_no
    FROM sales
    WHERE cancelled_at IS NULL
      AND invoice_date < '2011-12-01'
),
first_month AS (
    SELECT customer_id, MIN(month_no) AS cohort_no
    FROM active
    GROUP BY customer_id
)
SELECT printf('%04d-%02d', (cohort_no - 1) / 12, (cohort_no - 1) % 12 + 1) AS cohort,
       month_no - cohort_no AS months_after,
       COUNT(*)             AS customers
FROM active
JOIN first_month USING (customer_id)
GROUP BY cohort_no, months_after
ORDER BY cohort_no, months_after;
