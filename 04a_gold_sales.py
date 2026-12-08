# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04a · Gold: sales and channels analytics
# COMMAND ----------

SILVER = "hm.silver.sales_enriched"
GOLD = "hm.gold"
REQUIRED = ['t_dat', 'price', 'customer_id', 'sales_channel_id']

columns = set(spark.table(SILVER).columns)
missing = set(REQUIRED) - columns
assert not missing, f"Missing Silver columns: {sorted(missing)}"
assert spark.table(SILVER).limit(1).count() == 1, "Silver source is empty"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")

QUERIES = {
    'sales_overview': """SELECT MIN(t_dat) AS first_date, MAX(t_dat) AS last_date,
       COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price,
       SUM(CASE WHEN sales_channel_id = 2 THEN price ELSE 0 END) AS channel_2_revenue
FROM hm.silver.sales_enriched""",
    'daily_sales': """SELECT t_dat, COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price
FROM hm.silver.sales_enriched
GROUP BY t_dat""",
    'monthly_sales': """WITH monthly AS (
 SELECT TRUNC(t_dat, 'MM') AS month_start, COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price,
        MIN(t_dat) AS first_observed_date, MAX(t_dat) AS last_observed_date
 FROM hm.silver.sales_enriched GROUP BY TRUNC(t_dat, 'MM')
), bounds AS (SELECT MIN(t_dat) AS first_date, MAX(t_dat) AS last_date FROM hm.silver.sales_enriched),
periods AS (
 SELECT m.*, CASE WHEN month_start >= first_date AND LAST_DAY(month_start) <= last_date THEN 1 ELSE 0 END AS is_full_month
 FROM monthly m CROSS JOIN bounds
), lagged AS (
 SELECT *, LAG(revenue) OVER (ORDER BY month_start) AS previous_revenue,
        LAG(is_full_month) OVER (ORDER BY month_start) AS previous_full_month,
        LAG(month_start) OVER (ORDER BY month_start) AS previous_month
 FROM periods
)
SELECT month_start, units_sold, revenue, unique_customers, avg_item_price,
       first_observed_date, last_observed_date, is_full_month,
       CASE WHEN is_full_month = 1 AND previous_full_month = 1
            AND ADD_MONTHS(previous_month, 1) = month_start AND previous_revenue > 0
            THEN 100.0 * (revenue - previous_revenue) / previous_revenue END AS mom_revenue_growth_pct
FROM lagged""",
    'channel_performance': """SELECT sales_channel_id, COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price
FROM hm.silver.sales_enriched
GROUP BY sales_channel_id""",
    'monthly_channel_sales': """SELECT TRUNC(t_dat, 'MM') AS month_start, sales_channel_id, COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price
FROM hm.silver.sales_enriched
GROUP BY TRUNC(t_dat, 'MM'), sales_channel_id""",
}

# COMMAND ----------
for name, query in QUERIES.items():
    (spark.sql(query).write.format("delta").mode("overwrite")
         .option("overwriteSchema", "true").saveAsTable(f"{GOLD}.{name}"))

# COMMAND ----------
import math

expected = spark.table(f"{GOLD}.sales_overview").first()
keys = {'daily_sales': ['t_dat'], 'monthly_sales': ['month_start'], 'channel_performance': ['sales_channel_id'], 'monthly_channel_sales': ['month_start', 'sales_channel_id']}
for name, grain in keys.items():
    table = f"{GOLD}.{name}"
    result = spark.sql(f"SELECT SUM(units_sold) AS units, SUM(revenue) AS revenue FROM {table}").first()
    assert result.units == expected.units_sold, f"Unit mismatch: {table}"
    assert math.isclose(float(result.revenue), float(expected.revenue), rel_tol=1e-9, abs_tol=1e-7), f"Revenue mismatch: {table}"
    df = spark.table(table)
    assert df.groupBy(*grain).count().filter("count > 1").limit(1).count() == 0, f"Duplicate grain: {table}"
    print(f"PASS: {table} — units, revenue, unique grain")

display(spark.table("hm.gold.monthly_sales").orderBy("month_start"))
