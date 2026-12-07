# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02a · Profiling of Bronze
# MAGIC For every column of the three Bronze tables: null count, distinct count, min and max.
# MAGIC The numbers are saved to `hm.silver.bronze_profile` and go into the data-quality slide.
# MAGIC
# MAGIC Run it once after Bronze is ready. It scans `transactions_raw` once (heavy run: announce it in the team chat).

# COMMAND ----------

from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, TimestampType

BRONZE = "hm.bronze"
PROFILE_TABLE = "hm.silver.bronze_profile"
TECH_COLS = ["_ingested_at", "_source_file"]

# In Bronze every customers/articles column is a STRING; cast the numeric ones so min/max are numeric, not lexicographic
CASTS = {"customers_raw": {"age": "int"}}

spark.sql("CREATE SCHEMA IF NOT EXISTS hm.silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Column profile

# COMMAND ----------

profile_schema = StructType([
    StructField("table_name", StringType(), False),
    StructField("column_name", StringType(), False),
    StructField("total_rows", LongType(), False),
    StructField("null_count", LongType(), False),
    StructField("distinct_count", LongType(), False),
    StructField("min_value", StringType(), True),
    StructField("max_value", StringType(), True),
    StructField("profiled_at", TimestampType(), False),
])


def profile(table):
    """One pass over the table: nulls, distinct, min, max for every non-technical column."""
    df = spark.table(f"{BRONZE}.{table}")
    cols = [c for c in df.columns if c not in TECH_COLS]
    casts = CASTS.get(table, {})

    aggs = [F.count(F.lit(1)).alias("__rows")]
    for c in cols:
        value = F.col(c).cast(casts[c]) if c in casts else F.col(c)
        aggs += [
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(f"{c}__nulls"),
            F.countDistinct(c).alias(f"{c}__distinct"),
            F.min(value).cast("string").alias(f"{c}__min"),
            F.max(value).cast("string").alias(f"{c}__max"),
        ]
    row = df.agg(*aggs).first()

    now = datetime.now()
    return [(table, c, row["__rows"], row[f"{c}__nulls"], row[f"{c}__distinct"],
             row[f"{c}__min"], row[f"{c}__max"], now) for c in cols]


rows = []
for t in ["articles_raw", "customers_raw", "transactions_raw"]:
    rows += profile(t)

profile_df = spark.createDataFrame(rows, profile_schema)
(profile_df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(PROFILE_TABLE))

display(spark.table(PROFILE_TABLE).orderBy("table_name", "column_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Categorical columns
# MAGIC These are the columns the cleaning rules in Silver are based on: `FN` / `Active` are stored as `1.0` or null,
# MAGIC `fashion_news_frequency` has several spellings of "none".

# COMMAND ----------

customers_raw = spark.table(f"{BRONZE}.customers_raw")
for c in ["FN", "Active", "club_member_status", "fashion_news_frequency"]:
    print(c)
    display(customers_raw.groupBy(c).count().orderBy(F.desc("count")))

display(spark.table(f"{BRONZE}.transactions_raw").groupBy("sales_channel_id").count().orderBy("sales_channel_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Duplicate transactions
# MAGIC There is no quantity column, so two identical rows mean two purchased units. We **keep** them in Silver;
# MAGIC this number is for the slide only.

# COMMAND ----------

transactions_raw = spark.table(f"{BRONZE}.transactions_raw")
cols = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

total = transactions_raw.count()
distinct = transactions_raw.select(*cols).distinct().count()
print(f"rows: {total:,} | distinct rows: {distinct:,} | repeated rows (kept as units): {total - distinct:,} "
      f"({(total - distinct) / total:.1%})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Age and price distribution

# COMMAND ----------

display(customers_raw.select(F.col("age").cast("int").alias("age"))
        .agg(F.min("age").alias("min"),
             F.percentile_approx("age", [0.01, 0.25, 0.5, 0.75, 0.99]).alias("p01_p25_p50_p75_p99"),
             F.max("age").alias("max")))

display(transactions_raw
        .agg(F.min("price").alias("min"),
             F.percentile_approx("price", [0.01, 0.25, 0.5, 0.75, 0.99]).alias("p01_p25_p50_p75_p99"),
             F.max("price").alias("max")))
