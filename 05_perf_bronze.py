# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 · Performance experiments on Bronze
# MAGIC
# MAGIC | # | Experiment | Variants | What we measure |
# MAGIC |---|---|---|---|
# MAGIC | 1 | File formats | CSV vs Parquet vs Delta | full scan time, aggregation time, size on disk |
# MAGIC | 2 | Schema handling | `inferSchema=True` vs explicit schema | read + aggregation time, inferred types |
# MAGIC
# MAGIC Every measurement runs the same action several times. We store the first (cold) run, the median and the minimum
# MAGIC in `hm.gold.perf_results`, so all experiments (including later ones on Silver) end up in one table.
# MAGIC
# MAGIC **Why not `count()`?** On Parquet and Delta, Spark can answer `count()` from file metadata without reading the data,
# MAGIC which would make the comparison unfair. Instead we use:
# MAGIC - **Q1 full scan:** `max(xxhash64(all columns))` — forces Spark to read every column of every row;
# MAGIC - **Q2 aggregation:** daily revenue and number of transactions (`groupBy(t_dat)`) — reads only 2 columns, which shows the benefit of columnar formats.

# COMMAND ----------

import time
import statistics
from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType,
                               IntegerType, DateType, TimestampType)

RAW_CSV = "/Volumes/hm/bronze/raw/transactions_train.csv"
PERF_VOLUME = "hm.bronze.perf"
PARQUET_PATH = "/Volumes/hm/bronze/perf/transactions_parquet"
DELTA_TABLE = "hm.bronze.perf_transactions_delta"
RESULTS_TABLE = "hm.gold.perf_results"

RUNS = 3  # runs per variant; the median smooths out serverless noise

transactions_schema = StructType([
    StructField("t_dat", DateType(), True),
    StructField("customer_id", StringType(), True),
    StructField("article_id", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("sales_channel_id", IntegerType(), True),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Measurement helpers

# COMMAND ----------

results_schema = StructType([
    StructField("experiment", StringType(), False),
    StructField("variant", StringType(), False),
    StructField("query", StringType(), False),
    StructField("runs", IntegerType(), False),
    StructField("first_run_s", DoubleType(), False),
    StructField("median_s", DoubleType(), False),
    StructField("min_s", DoubleType(), False),
    StructField("size_mb", DoubleType(), True),
    StructField("notes", StringType(), True),
    StructField("measured_at", TimestampType(), False),
])

spark.sql(f"""
  CREATE TABLE IF NOT EXISTS {RESULTS_TABLE} (
    experiment STRING, variant STRING, query STRING, runs INT,
    first_run_s DOUBLE, median_s DOUBLE, min_s DOUBLE, size_mb DOUBLE,
    notes STRING, measured_at TIMESTAMP
  )
""")


def measure(experiment, variant, query, action, runs=RUNS, size_mb=None, notes=None):
    """Run `action` `runs` times, print the timings and append one row to the results table."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        action()
        times.append(time.perf_counter() - t0)

    row = (experiment, variant, query, runs, times[0], statistics.median(times), min(times),
           size_mb, notes, datetime.now())
    spark.createDataFrame([row], results_schema).write.mode("append").saveAsTable(RESULTS_TABLE)

    print(f"{experiment} | {variant:28s} | {query:12s} | first {times[0]:7.2f}s | "
          f"median {statistics.median(times):7.2f}s | runs: {[round(t, 2) for t in times]}")
    return times


def q1_full_scan(df):
    """Read every column of every row."""
    # max() instead of sum(): summing 31.8M 64-bit hashes would overflow in ANSI mode
    return lambda: df.select(F.max(F.xxhash64(*df.columns))).collect()


def q2_daily_agg(df):
    """Daily revenue and number of transactions: reads only t_dat and price."""
    return lambda: (df.groupBy("t_dat")
                      .agg(F.sum("price").alias("revenue"), F.count(F.lit(1)).alias("n"))
                      .collect())


def dir_size_mb(path):
    """Total size of the files directly inside a directory (no partitions here, so no recursion needed)."""
    return sum(f.size for f in dbutils.fs.ls(path)) / 1024 ** 2

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Prepare Parquet and Delta copies
# MAGIC Both copies are written from the same CSV with the same explicit schema, without the technical Bronze columns,
# MAGIC so all three formats hold exactly the same data.
# MAGIC
# MAGIC This step writes 31.8M rows twice: it is a heavy run.

# COMMAND ----------

spark.sql(f"CREATE VOLUME IF NOT EXISTS {PERF_VOLUME}")

source = (spark.read
          .option("header", True)
          .schema(transactions_schema)
          .csv(RAW_CSV))

source.write.mode("overwrite").parquet(PARQUET_PATH)
source.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(DELTA_TABLE)

# COMMAND ----------

csv_mb = dbutils.fs.ls(RAW_CSV)[0].size / 1024 ** 2
parquet_mb = dir_size_mb(PARQUET_PATH)
delta_mb = spark.sql(f"DESCRIBE DETAIL {DELTA_TABLE}").select("sizeInBytes").first()[0] / 1024 ** 2

print(f"CSV:     {csv_mb:9.1f} MB")
print(f"Parquet: {parquet_mb:9.1f} MB")
print(f"Delta:   {delta_mb:9.1f} MB")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Experiment 1 — file formats

# COMMAND ----------

df_csv = spark.read.option("header", True).schema(transactions_schema).csv(RAW_CSV)
df_parquet = spark.read.parquet(PARQUET_PATH)
df_delta = spark.table(DELTA_TABLE)

formats = [
    ("CSV (explicit schema)", df_csv, csv_mb),
    ("Parquet", df_parquet, parquet_mb),
    ("Delta", df_delta, delta_mb),
]

for variant, df, size in formats:
    measure("exp1_file_formats", variant, "Q1_full_scan", q1_full_scan(df), size_mb=size)
    measure("exp1_file_formats", variant, "Q2_daily_agg", q2_daily_agg(df), size_mb=size)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Experiment 2 — `inferSchema` vs explicit schema
# MAGIC Both variants read the raw CSV and run Q2. With `inferSchema=True`, Spark makes an extra pass over the whole file
# MAGIC just to guess the column types, before the query itself runs.

# COMMAND ----------

def read_explicit_and_agg():
    df = spark.read.option("header", True).schema(transactions_schema).csv(RAW_CSV)
    q2_daily_agg(df)()


def read_inferred_and_agg():
    df = spark.read.option("header", True).option("inferSchema", True).csv(RAW_CSV)
    q2_daily_agg(df)()


measure("exp2_schema", "explicit schema", "read+Q2", read_explicit_and_agg, size_mb=csv_mb)
measure("exp2_schema", "inferSchema=True", "read+Q2", read_inferred_and_agg, size_mb=csv_mb)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Which types does `inferSchema` pick?
# MAGIC Besides being slower, schema inference can silently change the data: if `article_id` is inferred as a number,
# MAGIC the leading zero (`0108775015` → `108775015`) is lost and the join with `articles` breaks.

# COMMAND ----------

inferred = spark.read.option("header", True).option("inferSchema", True).csv(RAW_CSV)
for field in inferred.schema.fields:
    print(f"{field.name:18s} {field.dataType.simpleString()}")

display(inferred.select("article_id").limit(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Results

# COMMAND ----------

display(spark.sql(f"""
  SELECT experiment, variant, query,
         ROUND(first_run_s, 2) AS first_run_s,
         ROUND(median_s, 2)    AS median_s,
         ROUND(size_mb, 1)     AS size_mb,
         measured_at
  FROM {RESULTS_TABLE}
  WHERE experiment IN ('exp1_file_formats', 'exp2_schema')
  ORDER BY experiment, query, median_s
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Cleanup

# COMMAND ----------

# spark.sql(f"DROP TABLE IF EXISTS {DELTA_TABLE}")
# dbutils.fs.rm(PARQUET_PATH, recurse=True)