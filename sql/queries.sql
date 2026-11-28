-- 1. Top 10 meals by total orders
SELECT meal_id, category, cuisine, SUM(num_orders) AS total_orders
FROM orders_enriched GROUP BY meal_id, category, cuisine
ORDER BY total_orders DESC LIMIT 10;

-- 2. Average weekly orders by category and cuisine
SELECT category, cuisine, ROUND(AVG(num_orders), 1) AS avg_orders, COUNT(*) AS n
FROM orders_enriched GROUP BY category, cuisine ORDER BY avg_orders DESC;

-- 3. Promotion effect: email promo x homepage feature
SELECT emailer_for_promotion AS emailer, homepage_featured AS featured,
       ROUND(AVG(num_orders), 1) AS avg_orders, COUNT(*) AS n
FROM orders_enriched GROUP BY emailer, featured ORDER BY emailer, featured;

-- 4. Discount buckets vs orders
SELECT CASE WHEN discount_pct <= 0 THEN '0 none/negative'
            WHEN discount_pct < 0.10 THEN '1 under 10%'
            WHEN discount_pct < 0.20 THEN '2 10-20%'
            ELSE '3 20%+' END AS discount_bucket,
       ROUND(AVG(num_orders), 1) AS avg_orders, COUNT(*) AS n
FROM orders_enriched GROUP BY discount_bucket ORDER BY discount_bucket;

-- 5. Weekly total orders with a 4-week moving average (window function)
WITH weekly AS (SELECT week, SUM(num_orders) AS total FROM orders_enriched GROUP BY week)
SELECT week, total,
       ROUND(AVG(total) OVER (ORDER BY week ROWS BETWEEN 3 PRECEDING AND CURRENT ROW), 0) AS ma_4wk
FROM weekly ORDER BY week;

-- 6. Top 3 centers per region by total orders (RANK window)
SELECT * FROM (
  SELECT region_code, center_id, SUM(num_orders) AS total,
         RANK() OVER (PARTITION BY region_code ORDER BY SUM(num_orders) DESC) AS rnk
  FROM orders_enriched GROUP BY region_code, center_id) WHERE rnk <= 3;

-- 7. Center type summary
SELECT center_type, COUNT(DISTINCT center_id) AS centers,
       ROUND(AVG(num_orders), 1) AS avg_orders, ROUND(AVG(op_area), 2) AS avg_op_area
FROM orders_enriched GROUP BY center_type;
