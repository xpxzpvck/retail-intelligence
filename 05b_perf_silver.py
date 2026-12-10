# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05b · Performance experiments on Silver: query strategies
# MAGIC
# MAGIC `05_perf_bronze` compared storage (file formats, schema handling). This notebook compares how queries are run on
# MAGIC the curated Silver data.
# MAGIC
# MAGIC | # | Experiment | Variants | Queries |
# MAGIC |---|---|---|---|
# MAGIC | 3 | Table layout | plain Delta vs partitioned by `year, month` vs Z-ordered by `customer_id` | one month, one customer |
# MAGIC | 4 | Join strategy | broadcast join vs sort-merge join with `articles` | revenue by product group |
# MAGIC | 5 | Adaptive Query Execution | AQE on vs off (only if the compute lets us change it) | the same join |
# MAGIC | 6 | Reusing a result | recompute vs `cache()` (if supported) vs a materialized Delta table | two aggregations over 2020 |
# MAGIC
# MAGIC Results go to the same table as the Bronze experiments, `hm.gold.perf_results`, with the same columns.
# MAGIC Every measurement is run 3 times; we keep the first (cold) run, the median and the minimum.
# MAGIC
# MAGIC Serverless caches data on local disks, so runs after the first are warmer. That is why the first run is stored
# MAGIC too, and why the customer lookup rotates through different customers.
# MAGIC
# MAGIC This notebook writes three copies of `silver.transactions` (31.8M rows each): it is a heavy run.

# COMMAND ----------

import itertools
import statistics
import time
from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType,
                               IntegerType, TimestampType)

SILVER = "hm.silver"
RESULTS_TABLE = "hm.gold.perf_results"
PLAIN_TABLE = f"{SILVER}.perf_tx_plain"
PART_TABLE = f"{SILVER}.perf_tx_partitioned"
ZORDER_TABLE = f"{SILVER}.perf_tx_zorder"
REUSE_TABLE = f"{SILVER}.perf_sales_2020"

RUNS = 3

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Measurement helpers
# MAGIC Same helper as in `05_perf_bronze`, so the rows are comparable.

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

# a rerun replaces this notebook's rows instead of piling them up
spark.sql(f"DELETE FROM {RESULTS_TABLE} WHERE experiment IN "
          "('exp3_layout', 'exp4_join', 'exp5_aqe', 'exp6_reuse')")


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

    print(f"{experiment} | {variant:28s} | {query:16s} | first {times[0]:7.2f}s | "
          f"median {statistics.median(times):7.2f}s | runs: {[round(t, 2) for t in times]}")
    return times


def table_detail(table):
    """(size in MB, number of files) of a Delta table."""
    d = spark.sql(f"DESCRIBE DETAIL {table}").select("sizeInBytes", "numFiles").first()
    return d.sizeInBytes / 1024 ** 2, d.numFiles

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Prepare three layouts of `silver.transactions`
# MAGIC - **plain**: written as it is. The source is ordered by date, so its files are already roughly grouped by date;
# MAGIC - **partitioned** by `year, month`: one folder per month, Spark skips whole folders for a month filter;
# MAGIC - **Z-ordered** by `customer_id`: `OPTIMIZE ... ZORDER BY` rewrites the files so that each file holds a narrow
# MAGIC   range of customers, and Delta's per-file min/max statistics let a customer lookup skip most files.

# COMMAND ----------

tx = spark.table(f"{SILVER}.transactions").select(
    "t_dat", "customer_id", "article_id", "price", "sales_channel_id", "year", "month")

tx.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(PLAIN_TABLE)
(tx.write.mode("overwrite").option("overwriteSchema", True)
   .partitionBy("year", "month").saveAsTable(PART_TABLE))
tx.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(ZORDER_TABLE)
spark.sql(f"OPTIMIZE {ZORDER_TABLE} ZORDER BY (customer_id)")

layouts = {}
for name, table in [("plain", PLAIN_TABLE), ("partitioned year/month", PART_TABLE),
                    ("Z-order customer_id", ZORDER_TABLE)]:
    size_mb, n_files = table_detail(table)
    layouts[name] = (table, size_mb, n_files)
    print(f"{name:24s} {size_mb:8.1f} MB  {n_files:5d} files")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Experiment 3 — table layout
# MAGIC - **Q3 month filter**: revenue and number of rows in June 2020 (filter on `year` and `month`);
# MAGIC - **Q4 customer lookup**: all purchases of one customer. Each run uses a different customer, so a run cannot reuse
# MAGIC   the previous run's cached files.

# COMMAND ----------

lookup_customers = [r.customer_id for r in
                    spark.table(PLAIN_TABLE).filter("year = 2020 AND month = 9")
                    .select("customer_id").distinct().limit(RUNS * 3).collect()]


def q3_month(df):
    return lambda: (df.filter((F.col("year") == 2020) & (F.col("month") == 6))
                      .agg(F.sum("price"), F.count(F.lit(1))).collect())


def q4_customer(df, customers):
    it = itertools.cycle(customers)
    return lambda: df.filter(F.col("customer_id") == next(it)).collect()


for i, (name, (table, size_mb, n_files)) in enumerate(layouts.items()):
    df = spark.table(table)
    notes = f"{n_files} files"
    # every layout gets its own customers, so no layout profits from another one's warm cache
    customers = lookup_customers[i * RUNS:(i + 1) * RUNS]
    measure("exp3_layout", name, "Q3_month_filter", q3_month(df), size_mb=size_mb, notes=notes)
    measure("exp3_layout", name, "Q4_customer", q4_customer(df, customers), size_mb=size_mb, notes=notes)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Experiment 4 — join strategy
# MAGIC Revenue by product group needs `transactions` (31.8M rows) joined with `articles` (105K rows).
# MAGIC - **broadcast**: the small table is copied to every executor, the big one is never shuffled;
# MAGIC - **sort-merge**: both sides are shuffled and sorted by `article_id` (forced with the `merge` hint).

# COMMAND ----------

transactions = spark.table(f"{SILVER}.transactions").select("article_id", "price")
articles = spark.table(f"{SILVER}.articles").select("article_id", "product_group_name")


def revenue_by_group(right):
    return (transactions.join(right, "article_id")
            .groupBy("product_group_name").agg(F.sum("price").alias("revenue")))


broadcast_q = revenue_by_group(F.broadcast(articles))
merge_q = revenue_by_group(articles.hint("merge"))

print("broadcast plan:")
broadcast_q.explain()
print("sort-merge plan:")
merge_q.explain()

measure("exp4_join", "broadcast join", "Q5_join_agg", lambda: broadcast_q.collect())
measure("exp4_join", "sort-merge join", "Q5_join_agg", lambda: merge_q.collect())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Experiment 5 — Adaptive Query Execution
# MAGIC AQE re-plans a query while it runs (for example, it can switch a sort-merge join to a broadcast join once it sees
# MAGIC how small one side is). Serverless compute may not allow turning it off; then the experiment is skipped and the
# MAGIC reason is printed.

# COMMAND ----------

plain_join = revenue_by_group(articles)
aqe_key = "spark.sql.adaptive.enabled"
try:
    original = spark.conf.get(aqe_key)
    spark.conf.set(aqe_key, "false")
    try:
        measure("exp5_aqe", "AQE off", "Q5_join_agg", lambda: plain_join.collect())
    finally:
        spark.conf.set(aqe_key, original)
    measure("exp5_aqe", "AQE on", "Q5_join_agg", lambda: plain_join.collect())
except Exception as e:
    print(f"Experiment 5 skipped, this compute does not allow changing {aqe_key}: {str(e).splitlines()[0]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Experiment 6 — reusing an intermediate result
# MAGIC Two different questions on the same filtered data (2020 sales): revenue by day and revenue by product group.
# MAGIC - **recompute**: Spark reads and filters `sales_enriched` again for every question;
# MAGIC - **cache()**: keep the filtered DataFrame in memory (filling the cache is printed, not stored);
# MAGIC - **materialized table**: write the filtered data once as a Delta table and query that. The one-time write cost is
# MAGIC   measured as its own row.

# COMMAND ----------

spark.sql(f"DELETE FROM {RESULTS_TABLE} WHERE experiment = 'exp6_reuse'")  # the cell can be rerun on its own


def sales_2020():
    """A new DataFrame each call: once a cached DataFrame is unpersisted, Spark Connect refuses to use it or anything
    derived from it again."""
    return (spark.table(f"{SILVER}.sales_enriched").filter(F.col("year") == 2020)
            .select("t_dat", "product_group_name", "price"))


def two_questions(df):
    def run():
        df.groupBy("t_dat").agg(F.sum("price")).collect()
        df.groupBy("product_group_name").agg(F.sum("price")).collect()
    return run


measure("exp6_reuse", "recompute", "Q6_two_aggs", two_questions(sales_2020()))

try:
    cached = sales_2020().cache()
    t0 = time.perf_counter()
    cached.count()
    print(f"cache filled in {time.perf_counter() - t0:.2f}s")
    measure("exp6_reuse", "cache()", "Q6_two_aggs", two_questions(cached))
    cached.unpersist()
except Exception as e:
    print(f"cache() skipped, not supported on this compute: {str(e).splitlines()[0]}")

measure("exp6_reuse", "materialized table", "write_once",
        lambda: sales_2020().write.mode("overwrite").saveAsTable(REUSE_TABLE), runs=1)
measure("exp6_reuse", "materialized table", "Q6_two_aggs", two_questions(spark.table(REUSE_TABLE)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Results

# COMMAND ----------

display(spark.sql(f"""
  SELECT experiment, variant, query,
         ROUND(first_run_s, 2) AS first_run_s,
         ROUND(median_s, 2)    AS median_s,
         ROUND(size_mb, 1)     AS size_mb,
         notes
  FROM {RESULTS_TABLE}
  WHERE experiment IN ('exp3_layout', 'exp4_join', 'exp5_aqe', 'exp6_reuse')
  ORDER BY experiment, query, median_s
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Cleanup
# MAGIC The copies take about 1.5 GB. Uncomment to drop them once the results are saved.

# COMMAND ----------

# for t in [PLAIN_TABLE, PART_TABLE, ZORDER_TABLE, REUSE_TABLE]:
#     spark.sql(f"DROP TABLE IF EXISTS {t}")
