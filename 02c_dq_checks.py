# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02c · Data quality checks on Silver
# MAGIC
# MAGIC Every check has a severity:
# MAGIC - **critical**: the pipeline must stop (this notebook raises an error, so the Databricks Job stops before Gold);
# MAGIC - **warning**: reported, the pipeline continues;
# MAGIC - **info**: a fact worth knowing, never fails.
# MAGIC
# MAGIC Results are appended to `hm.silver.dq_results` with a `run_id`, so history is kept. The rules are written
# MAGIC independently from the cleaning code in `02b_silver`: a check that reuses the cleaning logic cannot catch its bugs.

# COMMAND ----------

from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, LongType, TimestampType)

BRONZE = "hm.bronze"
SILVER = "hm.silver"
RESULTS_TABLE = f"{SILVER}.dq_results"

DATE_MIN, DATE_MAX = "2018-09-20", "2020-09-22"
AGE_MIN, AGE_MAX = 16, 99

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
CHECKED_AT = datetime.now()
results = []


def record(table, check, severity, total, bad):
    if severity == "info":
        status = "INFO"
    elif bad == 0:
        status = "PASSED"
    else:
        status = "FAILED" if severity == "critical" else "WARNING"
    results.append((RUN_ID, CHECKED_AT, table, check, severity, int(total), int(bad), status))


def run_row_checks(table, df, checks, unique_col=None):
    """One pass over `df`: count the rows that violate each condition (and non-unique ids)."""
    aggs = [F.count(F.lit(1)).alias("__total")]
    aggs += [F.sum(F.when(cond, 1).otherwise(0)).alias(name) for name, (_, cond) in checks.items()]
    if unique_col:
        aggs.append(F.countDistinct(unique_col).alias("__distinct"))
    row = df.agg(*aggs).first()

    for name, (severity, _) in checks.items():
        record(table, name, severity, row["__total"], row[name])
    if unique_col:
        record(table, f"{unique_col}_unique", "critical", row["__total"], row["__total"] - row["__distinct"])
    return row["__total"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. transactions

# COMMAND ----------

article_ids = (spark.table(f"{SILVER}.articles").select("article_id").distinct()
               .withColumn("_article_ok", F.lit(True)))
customer_ids = (spark.table(f"{SILVER}.customers").select("customer_id").distinct()
                .withColumn("_customer_ok", F.lit(True)))

tx = (spark.table(f"{SILVER}.transactions")
      .join(F.broadcast(article_ids), "article_id", "left")
      .join(customer_ids, "customer_id", "left"))

tx_checks = {
    "t_dat_not_null": ("critical", F.col("t_dat").isNull()),
    "customer_id_not_null": ("critical", F.col("customer_id").isNull()),
    "article_id_not_null": ("critical", F.col("article_id").isNull()),
    "price_positive": ("critical", ~F.coalesce(F.col("price") > 0, F.lit(False))),
    "date_in_range": ("critical", ~F.coalesce(
        F.col("t_dat").between(F.lit(DATE_MIN).cast("date"), F.lit(DATE_MAX).cast("date")), F.lit(False))),
    "sales_channel_in_1_2": ("critical", ~F.coalesce(F.col("sales_channel_id").isin(1, 2), F.lit(False))),
    "article_exists_in_articles": ("critical", F.col("_article_ok").isNull()),
    "customer_exists_in_customers": ("critical", F.col("_customer_ok").isNull()),
}
tx_total = run_row_checks("silver.transactions", tx, tx_checks)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Row-count reconciliation
# MAGIC `silver.transactions` = Bronze − quarantine, and the enriched table has exactly one row per transaction.
# MAGIC Quarantined rows are reported as a warning, so they stay visible on the slide.

# COMMAND ----------

bronze_n = spark.table(f"{BRONZE}.transactions_raw").count()
quarantine_n = spark.table(f"{SILVER}.transactions_quarantine").count()
enriched_n = spark.table(f"{SILVER}.sales_enriched").count()

record("silver.transactions", "rows_equal_bronze_minus_quarantine", "critical",
       bronze_n, abs(bronze_n - quarantine_n - tx_total))
record("silver.sales_enriched", "rows_equal_transactions", "critical", tx_total, abs(enriched_n - tx_total))
record("silver.transactions_quarantine", "rows_quarantined", "warning", bronze_n, quarantine_n)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. customers

# COMMAND ----------

customers = spark.table(f"{SILVER}.customers")
age = F.col("age")

customer_checks = {
    "customer_id_not_null": ("critical", F.col("customer_id").isNull()),
    "FN_not_null": ("critical", F.col("FN").isNull()),
    "Active_not_null": ("critical", F.col("Active").isNull()),
    "fashion_news_frequency_unified": ("critical", ~F.coalesce(
        F.col("fashion_news_frequency").isin("NONE", "REGULARLY", "MONTHLY"), F.lit(False))),
    "club_member_status_not_null": ("critical", F.col("club_member_status").isNull()),
    "age_in_range": ("warning", age.isNotNull() & ((age < AGE_MIN) | (age > AGE_MAX))),
    "age_not_null": ("warning", age.isNull()),
}
run_row_checks("silver.customers", customers, customer_checks, unique_col="customer_id")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. articles

# COMMAND ----------

articles = spark.table(f"{SILVER}.articles")

article_checks = {
    "article_id_not_null": ("critical", F.col("article_id").isNull()),
    "article_id_keeps_leading_zero": ("critical", ~F.col("article_id").startswith("0")),
    # null descriptions are allowed by the rules: reported for information only
    "detail_desc_null": ("info", F.col("detail_desc").isNull()),
}
run_row_checks("silver.articles", articles, article_checks, unique_col="article_id")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Save results and stop on critical failures

# COMMAND ----------

results_schema = StructType([
    StructField("run_id", StringType(), False),
    StructField("checked_at", TimestampType(), False),
    StructField("table_name", StringType(), False),
    StructField("check_name", StringType(), False),
    StructField("severity", StringType(), False),
    StructField("total_rows", LongType(), False),
    StructField("bad_rows", LongType(), False),
    StructField("status", StringType(), False),
])

spark.createDataFrame(results, results_schema).write.mode("append").saveAsTable(RESULTS_TABLE)

display(spark.table(RESULTS_TABLE).filter(F.col("run_id") == RUN_ID)
        .orderBy(F.col("status").desc(), "table_name", "check_name"))

# COMMAND ----------

failed = [r for r in results if r[-1] == "FAILED"]
warnings = [r for r in results if r[-1] == "WARNING"]
print(f"run {RUN_ID}: {len(results)} checks, {len(failed)} critical failures, {len(warnings)} warnings")

if failed:
    details = "; ".join(f"{r[2]}.{r[3]} ({r[6]:,} bad rows)" for r in failed)
    raise Exception(f"Critical data quality checks failed: {details}")
