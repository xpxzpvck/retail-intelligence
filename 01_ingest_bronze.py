# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Bronze: raw ingestion of the H&M dataset
# MAGIC Reads 3 CSV files from `/Volumes/hm/bronze/raw/` and writes them as Delta tables in `hm.bronze` with minimal changes.
# MAGIC Adds two technical columns: `_ingested_at` (load timestamp) and `_source_file` (source file path).

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, DateType

RAW = "/Volumes/hm/bronze/raw"
CATALOG_SCHEMA = "hm.bronze"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Explicit schemas
# MAGIC - **transactions**: the column types are known and simple, so we define them up front. `article_id` is a STRING to keep its leading zero (`0108775015`).
# MAGIC - **customers** and **articles**: in Bronze all columns are read as STRING (this is the raw layer). Type casting happens in Silver.
# MAGIC   Without `inferSchema`, Spark reads CSV columns as STRING by default, so no extra pass over the data is needed.

# COMMAND ----------

transactions_schema = StructType([
    StructField("t_dat", DateType(), True),
    StructField("customer_id", StringType(), True),
    StructField("article_id", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("sales_channel_id", IntegerType(), True),
])

# COMMAND ----------

def add_tech_columns(df):
    return (df
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.col("_metadata.file_path")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read CSV files

# COMMAND ----------

transactions = (spark.read
    .option("header", True)
    .option("mode", "FAILFAST")   # fail on any row that does not match the schema instead of silently writing nulls
    .schema(transactions_schema)
    .csv(f"{RAW}/transactions_train.csv"))

customers = (spark.read
    .option("header", True)
    .csv(f"{RAW}/customers.csv"))

articles = (spark.read
    .option("header", True)
    .option("multiLine", True)    # detail_desc is free text and may contain line breaks
    .option("quote", '"')
    .option("escape", '"')
    .csv(f"{RAW}/articles.csv"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Write Bronze Delta tables

# COMMAND ----------

(add_tech_columns(transactions).write
    .mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG_SCHEMA}.transactions_raw"))

(add_tech_columns(customers).write
    .mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG_SCHEMA}.customers_raw"))

(add_tech_columns(articles).write
    .mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG_SCHEMA}.articles_raw"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Checks
# MAGIC Expected row counts: transactions ≈ 31.8M, customers ≈ 1.37M, articles ≈ 105K.

# COMMAND ----------

counts = {t: spark.table(f"{CATALOG_SCHEMA}.{t}").count()
          for t in ["transactions_raw", "customers_raw", "articles_raw"]}
for t, c in counts.items():
    print(f"{t:20s} {c:>12,}")

# COMMAND ----------

# article_id must start with 0 in both tables
display(spark.sql(f"""
  (SELECT 'articles' AS src, article_id FROM {CATALOG_SCHEMA}.articles_raw LIMIT 3)
  UNION ALL
  (SELECT 'transactions' AS src, article_id FROM {CATALOG_SCHEMA}.transactions_raw LIMIT 3)
"""))

# COMMAND ----------

# Date range and nulls in key transaction columns
display(spark.sql(f"""
  SELECT MIN(t_dat) AS first_day,
         MAX(t_dat) AS last_day,
         SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS null_customer,
         SUM(CASE WHEN article_id  IS NULL THEN 1 ELSE 0 END) AS null_article,
         SUM(CASE WHEN price       IS NULL THEN 1 ELSE 0 END) AS null_price
  FROM {CATALOG_SCHEMA}.transactions_raw
"""))

# COMMAND ----------

# Column names of customers and articles, for building the Silver layer
print(spark.table(f"{CATALOG_SCHEMA}.customers_raw").columns)
print(spark.table(f"{CATALOG_SCHEMA}.articles_raw").columns)