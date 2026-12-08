-- Databricks notebook source
-- Q01: What is the total scaled revenue?
SELECT revenue FROM hm.gold.sales_overview;

-- COMMAND ----------
-- Q02: How many items were sold in the dataset?
SELECT units_sold FROM hm.gold.sales_overview;

-- COMMAND ----------
-- Q03: How many distinct purchasing customers are there overall?
SELECT unique_customers FROM hm.gold.sales_overview;

-- COMMAND ----------
-- Q04: What is the average item price?
SELECT avg_item_price FROM hm.gold.sales_overview;

-- COMMAND ----------
-- Q05: What percentage of total revenue is from sales channel 2?
SELECT 100.0 * channel_2_revenue / NULLIF(revenue, 0) AS channel_2_share_pct FROM hm.gold.sales_overview;

-- COMMAND ----------
-- Q06: Show revenue by month.
SELECT month_start, revenue FROM hm.gold.monthly_sales ORDER BY month_start;

-- COMMAND ----------
-- Q07: Which complete month had the highest revenue?
SELECT month_start, revenue FROM hm.gold.monthly_sales WHERE is_full_month = 1 ORDER BY revenue DESC, month_start LIMIT 1;

-- COMMAND ----------
-- Q08: Show month-over-month revenue growth for comparable complete months.
SELECT month_start, mom_revenue_growth_pct FROM hm.gold.monthly_sales WHERE mom_revenue_growth_pct IS NOT NULL ORDER BY month_start;

-- COMMAND ----------
-- Q09: Show the five highest-revenue days.
SELECT t_dat, revenue FROM hm.gold.daily_sales ORDER BY revenue DESC, t_dat LIMIT 5;

-- COMMAND ----------
-- Q10: Compare total revenue and units sold by sales channel.
SELECT sales_channel_id, revenue, units_sold FROM hm.gold.channel_performance ORDER BY sales_channel_id;

-- COMMAND ----------
-- Q11: Show the ten highest-revenue articles.
SELECT article_id, prod_name, revenue FROM hm.gold.product_performance ORDER BY revenue DESC, article_id LIMIT 10;

-- COMMAND ----------
-- Q12: Show the ten highest-volume articles.
SELECT article_id, prod_name, units_sold FROM hm.gold.product_performance ORDER BY units_sold DESC, article_id LIMIT 10;

-- COMMAND ----------
-- Q13: Which five product groups generated the most revenue overall?
SELECT product_group_name, SUM(revenue) AS revenue FROM hm.gold.category_performance GROUP BY product_group_name ORDER BY revenue DESC, product_group_name LIMIT 5;

-- COMMAND ----------
-- Q14: Which five product groups generated the most revenue in August 2020?
SELECT product_group_name, revenue FROM hm.gold.category_performance WHERE month_start = '2020-08-01' ORDER BY revenue DESC, product_group_name LIMIT 5;

-- COMMAND ----------
-- Q15: Show monthly revenue for sales channel 2.
SELECT month_start, revenue FROM hm.gold.monthly_channel_sales WHERE sales_channel_id = 2 ORDER BY month_start;

-- COMMAND ----------
-- Q16: How many distinct customers purchased in each month?
SELECT month_start, unique_customers FROM hm.gold.monthly_sales ORDER BY month_start;

-- COMMAND ----------
-- Q17: What was the average item price by sales channel?
SELECT sales_channel_id, avg_item_price FROM hm.gold.channel_performance ORDER BY sales_channel_id;

-- COMMAND ----------
-- Q18: What is the total revenue for calendar year 2019?
SELECT SUM(revenue) AS revenue FROM hm.gold.monthly_sales WHERE month_start >= '2019-01-01' AND month_start < '2020-01-01';

-- COMMAND ----------
-- Q19: What was the leading product group by unit share in August 2020?
SELECT product_group_name, monthly_unit_share_pct FROM hm.gold.product_seasonality WHERE month_start = '2020-08-01' ORDER BY monthly_unit_share_pct DESC, product_group_name LIMIT 1;

-- COMMAND ----------
-- Q20: Show channel 2 revenue share by month.
SELECT month_start, 100.0 * SUM(CASE WHEN sales_channel_id = 2 THEN revenue ELSE 0 END) / NULLIF(SUM(revenue), 0) AS channel_2_share_pct FROM hm.gold.monthly_channel_sales GROUP BY month_start ORDER BY month_start;
