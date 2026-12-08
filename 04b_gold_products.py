# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04b · Gold: product and category analytics
# COMMAND ----------

SILVER = "hm.silver.sales_enriched"
GOLD = "hm.gold"
REQUIRED = ['t_dat', 'price', 'customer_id', 'article_id', 'product_group_name']

columns = set(spark.table(SILVER).columns)
missing = set(REQUIRED) - columns
assert not missing, f"Missing Silver columns: {sorted(missing)}"
assert spark.table(SILVER).limit(1).count() == 1, "Silver source is empty"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")

name_expr = "MAX(prod_name)" if "prod_name" in columns else "CAST(NULL AS STRING)"
type_expr = "MAX(product_type_name)" if "product_type_name" in columns else "CAST(NULL AS STRING)"

QUERIES = {
    'product_performance': f"""SELECT article_id, {name_expr} AS prod_name,
       {type_expr} AS product_type_name,
       MAX(product_group_name) AS product_group_name,
       COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price
FROM hm.silver.sales_enriched GROUP BY article_id""",
    'category_performance': """SELECT TRUNC(t_dat, 'MM') AS month_start, COALESCE(product_group_name, 'Unknown') AS product_group_name,
       COUNT(*) AS units_sold,
       SUM(price) AS revenue,
       COUNT(DISTINCT customer_id) AS unique_customers,
       AVG(price) AS avg_item_price
FROM hm.silver.sales_enriched GROUP BY TRUNC(t_dat, 'MM'), COALESCE(product_group_name, 'Unknown')""",
    'product_seasonality': """SELECT c.month_start, c.product_group_name, c.units_sold, c.revenue,
       m.is_full_month,
       100.0 * c.units_sold / NULLIF(m.units_sold, 0) AS monthly_unit_share_pct
FROM hm.gold.category_performance c JOIN hm.gold.monthly_sales m ON c.month_start = m.month_start""",
}

# COMMAND ----------
for name, query in QUERIES.items():
    (spark.sql(query).write.format("delta").mode("overwrite")
         .option("overwriteSchema", "true").saveAsTable(f"{GOLD}.{name}"))

# COMMAND ----------
import math

expected = spark.table(f"{GOLD}.sales_overview").first()
keys = {'product_performance': ['article_id'], 'category_performance': ['month_start', 'product_group_name'], 'product_seasonality': ['month_start', 'product_group_name']}
for name, grain in keys.items():
    table = f"{GOLD}.{name}"
    result = spark.sql(f"SELECT SUM(units_sold) AS units, SUM(revenue) AS revenue FROM {table}").first()
    assert result.units == expected.units_sold, f"Unit mismatch: {table}"
    assert math.isclose(float(result.revenue), float(expected.revenue), rel_tol=1e-9, abs_tol=1e-7), f"Revenue mismatch: {table}"
    df = spark.table(table)
    assert df.groupBy(*grain).count().filter("count > 1").limit(1).count() == 0, f"Duplicate grain: {table}"
    print(f"PASS: {table} — units, revenue, unique grain")

display(spark.table("hm.gold.product_performance").orderBy("revenue", ascending=False).limit(20))
