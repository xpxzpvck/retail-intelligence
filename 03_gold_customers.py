# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 · Gold: anomalies and customer analytics
# MAGIC
# MAGIC | Table | Grain | Content |
# MAGIC |---|---|---|
# MAGIC | `hm.gold.daily_anomalies` | day | revenue and transactions, 28-day moving average / std, z-scores, anomaly flag, explanation |
# MAGIC | `hm.gold.customer_rfm` | customer | Recency, Frequency, Monetary, scores 1-5, rule-based segment |
# MAGIC | `hm.gold.customer_segments` | segment | customers and revenue per segment |
# MAGIC | `hm.gold.repeat_purchase` | overall / product group | share of customers who buy again |
# MAGIC
# MAGIC Reads `hm.silver.transactions` and `hm.silver.sales_enriched`. Prices in the dataset are scaled, they are not euros.

# COMMAND ----------

from datetime import date

from pyspark.sql import functions as F
from pyspark.sql.window import Window

SILVER = "hm.silver"
GOLD = "hm.gold"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")


def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{GOLD}.{name}")


transactions = spark.table(f"{SILVER}.transactions")
first_day, last_day = transactions.agg(F.min("t_dat"), F.max("t_dat")).first()
print(f"data from {first_day} to {last_day}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Anomaly detection: daily_anomalies
# MAGIC For every day we compare revenue and number of transactions with the **previous** 28 days
# MAGIC (the day itself is excluded, otherwise a spike would hide inside its own average):
# MAGIC `z = (x − mean_28) / std_28`. A day is an anomaly if `|z| > 3` for revenue or transactions.
# MAGIC The first 14 days have too little history and get no z-score.
# MAGIC
# MAGIC Days with no sales at all are added with zeros, so the window always covers 28 calendar days.

# COMMAND ----------

WINDOW_DAYS = 28
MIN_HISTORY = 14
Z_THRESHOLD = 3.0
Z_MAJOR = 5.0

calendar = spark.sql(f"SELECT explode(sequence(DATE'{first_day}', DATE'{last_day}', INTERVAL 1 DAY)) AS t_dat")

daily = (calendar
         .join(transactions.groupBy("t_dat").agg(F.sum("price").alias("revenue"),
                                                 F.count(F.lit(1)).alias("n_transactions")),
               "t_dat", "left")
         .fillna({"revenue": 0.0, "n_transactions": 0}))

w = Window.orderBy("t_dat").rowsBetween(-WINDOW_DAYS, -1)
enough_history = F.count(F.lit(1)).over(w) >= MIN_HISTORY

for metric, prefix in [("revenue", "revenue"), ("n_transactions", "n")]:
    mean, std = f"{prefix}_ma28", f"{prefix}_std28"
    daily = (daily
             .withColumn(mean, F.when(enough_history, F.avg(metric).over(w)))
             .withColumn(std, F.when(enough_history, F.stddev_samp(metric).over(w)))
             .withColumn(f"{prefix}_z", F.when(F.col(std) > 0, (F.col(metric) - F.col(mean)) / F.col(std))))

max_abs_z = F.greatest(F.abs(F.col("revenue_z")), F.abs(F.col("n_z")))

anomalies = (daily
    .withColumn("is_anomaly", F.coalesce((F.abs("revenue_z") > Z_THRESHOLD)
                                         | (F.abs("n_z") > Z_THRESHOLD), F.lit(False)))
    .withColumn("direction",
                F.when(~F.col("is_anomaly"), F.lit(None))
                 .when(F.abs(F.col("revenue_z")) >= F.coalesce(F.abs(F.col("n_z")), F.lit(0.0)),
                       F.when(F.col("revenue_z") > 0, "spike").otherwise("drop"))
                 .otherwise(F.when(F.col("n_z") > 0, "spike").otherwise("drop")))
    .withColumn("severity",
                F.when(~F.col("is_anomaly"), F.lit(None))
                 .when(max_abs_z >= Z_MAJOR, "major").otherwise("minor")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Explanations
# MAGIC The table below only holds **calendar facts** (Black Friday, Easter, Swedish holidays when stores are closed, the
# MAGIC COVID-19 period). They are hypotheses for anomalous days, not proof: check each `major` anomaly against the
# MAGIC chart and edit the `explanation` before it goes into the presentation. Anomalies without a known event are marked
# MAGIC `needs manual explanation`.

# COMMAND ----------

events = spark.createDataFrame([
    (date(2018, 11, 23), "Black Friday"),
    (date(2018, 11, 26), "Cyber Monday"),
    (date(2018, 12, 24), "Christmas Eve (stores closed in Sweden)"),
    (date(2018, 12, 25), "Christmas Day (stores closed in Sweden)"),
    (date(2018, 12, 26), "Boxing Day"),
    (date(2018, 12, 31), "New Year's Eve"),
    (date(2019, 1, 1), "New Year's Day (stores closed in Sweden)"),
    (date(2019, 4, 19), "Good Friday (public holiday)"),
    (date(2019, 4, 21), "Easter Sunday (stores closed in Sweden)"),
    (date(2019, 6, 21), "Midsummer Eve (stores closed in Sweden)"),
    (date(2019, 11, 29), "Black Friday"),
    (date(2019, 12, 2), "Cyber Monday"),
    (date(2019, 12, 24), "Christmas Eve (stores closed in Sweden)"),
    (date(2019, 12, 25), "Christmas Day (stores closed in Sweden)"),
    (date(2019, 12, 26), "Boxing Day"),
    (date(2019, 12, 31), "New Year's Eve"),
    (date(2020, 1, 1), "New Year's Day (stores closed in Sweden)"),
    (date(2020, 4, 10), "Good Friday (public holiday)"),
    (date(2020, 4, 12), "Easter Sunday (stores closed in Sweden)"),
    (date(2020, 6, 19), "Midsummer Eve (stores closed in Sweden)"),
], "event_date DATE, event_name STRING")

covid = (F.col("t_dat") >= F.lit("2020-03-11").cast("date")) & (F.col("t_dat") <= F.lit("2020-05-31").cast("date"))

daily_anomalies = (anomalies
    .join(F.broadcast(events), anomalies.t_dat == events.event_date, "left")
    .withColumn("explanation",
                F.when(~F.col("is_anomaly"), F.lit(None))
                 .otherwise(F.coalesce(F.col("event_name"),
                                       F.when(covid, F.lit("COVID-19 period, spring 2020")),
                                       F.lit("needs manual explanation"))))
    .drop("event_date", "event_name")
    .select("t_dat", "revenue", "n_transactions",
            "revenue_ma28", "revenue_std28", "revenue_z",
            "n_ma28", "n_std28", "n_z",
            "is_anomaly", "direction", "severity", "explanation"))

save(daily_anomalies, "daily_anomalies")

# COMMAND ----------

display(spark.table(f"{GOLD}.daily_anomalies")
        .filter("is_anomaly")
        .orderBy(F.desc(F.greatest(F.abs("revenue_z"), F.abs("n_z"))))
        .limit(30))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. customer_rfm
# MAGIC - **Recency**: days from the customer's last purchase to the last day of the data (`recency_days`);
# MAGIC - **Frequency**: number of **days** with purchases (several items on one day count once);
# MAGIC - **Monetary**: sum of `price`.
# MAGIC
# MAGIC Scores 1-5 with `ntile(5)`, 5 is best (most recent, most frequent, biggest spender). Frequency has many ties
# MAGIC (most customers have a few purchase days), and `ntile` would split equal values at random, so ties are broken
# MAGIC by `monetary` and then `customer_id` to make the result reproducible.
# MAGIC
# MAGIC Only customers with at least one transaction appear here.

# COMMAND ----------

rfm = (transactions.groupBy("customer_id")
       .agg(F.min("t_dat").alias("first_purchase_date"),
            F.max("t_dat").alias("last_purchase_date"),
            F.countDistinct("t_dat").alias("frequency"),
            F.count(F.lit(1)).alias("n_items"),
            F.sum("price").alias("monetary"))
       .withColumn("recency_days", F.datediff(F.lit(last_day), "last_purchase_date"))
       .withColumn("days_since_first", F.datediff(F.lit(last_day), "first_purchase_date")))

# Global orderings put 1.4M small rows on one partition: fine for this size
r_w = Window.orderBy(F.col("recency_days").desc(), "monetary", "customer_id")
f_w = Window.orderBy("frequency", "monetary", "customer_id")
m_w = Window.orderBy("monetary", "customer_id")

rfm = (rfm
       .withColumn("r_score", F.ntile(5).over(r_w))
       .withColumn("f_score", F.ntile(5).over(f_w))
       .withColumn("m_score", F.ntile(5).over(m_w))
       .withColumn("rfm_score", F.concat_ws("", "r_score", "f_score", "m_score")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Segments by rule
# MAGIC The first matching rule wins:
# MAGIC
# MAGIC | Segment | Rule |
# MAGIC |---|---|
# MAGIC | New | first purchase within the last 28 days of data |
# MAGIC | Champions | R ≥ 4 and F ≥ 4 |
# MAGIC | Loyal | R ≥ 3 and F ≥ 3 |
# MAGIC | At risk | R ≤ 2 and F ≥ 3 (used to buy often, went quiet) |
# MAGIC | Lost | R ≤ 2 and F ≤ 2 |
# MAGIC | Promising | everything else (R ≥ 3, F ≤ 2: recent, not yet frequent) |

# COMMAND ----------

r, f = F.col("r_score"), F.col("f_score")

customer_rfm = rfm.withColumn(
    "segment",
    F.when(F.col("days_since_first") <= 28, "New")
     .when((r >= 4) & (f >= 4), "Champions")
     .when((r >= 3) & (f >= 3), "Loyal")
     .when((r <= 2) & (f >= 3), "At risk")
     .when((r <= 2) & (f <= 2), "Lost")
     .otherwise("Promising"))

save(customer_rfm.select("customer_id", "first_purchase_date", "last_purchase_date",
                         "recency_days", "days_since_first", "frequency", "n_items", "monetary",
                         "r_score", "f_score", "m_score", "rfm_score", "segment"),
     "customer_rfm")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. customer_segments

# COMMAND ----------

by_segment = (spark.table(f"{GOLD}.customer_rfm")
              .groupBy("segment")
              .agg(F.count(F.lit(1)).alias("customers"),
                   F.sum("monetary").alias("revenue"),
                   F.avg("recency_days").alias("avg_recency_days"),
                   F.avg("frequency").alias("avg_frequency"),
                   F.avg("monetary").alias("avg_monetary")))

total = Window.partitionBy()
customer_segments = (by_segment
                     .withColumn("share_of_customers", F.col("customers") / F.sum("customers").over(total))
                     .withColumn("share_of_revenue", F.col("revenue") / F.sum("revenue").over(total))
                     .select("segment", "customers", "share_of_customers", "revenue", "share_of_revenue",
                             "avg_recency_days", "avg_frequency", "avg_monetary"))

save(customer_segments, "customer_segments")
display(spark.table(f"{GOLD}.customer_segments").orderBy(F.desc("revenue")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. repeat_purchase
# MAGIC - `scope = 'overall'`: share of customers with purchases on 2 or more different days.
# MAGIC - `scope = 'product_group'`: among customers who bought a product group, the share who bought **the same group again
# MAGIC   on a later day within 30 days after their first purchase of it**.
# MAGIC   Customers whose first purchase of the group is in the last 30 days of the data are excluded: their 30-day window
# MAGIC   is not complete, and counting them would understate the rate.

# COMMAND ----------

REPEAT_DAYS = 30

overall_stats = spark.table(f"{GOLD}.customer_rfm").agg(
    F.count(F.lit(1)).alias("customers"),
    F.sum(F.when(F.col("frequency") >= 2, 1).otherwise(0)).alias("repeat_customers"))

overall = overall_stats.select(
    F.lit("overall").alias("scope"),
    F.lit("ALL").alias("product_group_name"),
    "customers", "repeat_customers")

# one row per customer x product group x purchase day
group_days = (spark.table(f"{SILVER}.sales_enriched")
              .select("customer_id", "product_group_name", "t_dat").distinct())

gw = Window.partitionBy("customer_id", "product_group_name").orderBy("t_dat")
first_two = (group_days
             .withColumn("rn", F.row_number().over(gw))
             .withColumn("next_day", F.lead("t_dat").over(gw))
             .filter("rn = 1")
             .withColumnRenamed("t_dat", "first_day"))

per_group = (first_two
             .filter(F.col("first_day") <= F.date_sub(F.lit(last_day), REPEAT_DAYS))
             .groupBy("product_group_name")
             .agg(F.count(F.lit(1)).alias("customers"),
                  F.sum(F.when(F.datediff("next_day", "first_day") <= REPEAT_DAYS, 1).otherwise(0))
                   .alias("repeat_customers"))
             .withColumn("scope", F.lit("product_group")))

repeat_purchase = (overall.unionByName(per_group.select("scope", "product_group_name", "customers", "repeat_customers"))
                   .withColumn("repeat_rate", F.col("repeat_customers") / F.col("customers")))

save(repeat_purchase, "repeat_purchase")
display(spark.table(f"{GOLD}.repeat_purchase").orderBy("scope", F.desc("repeat_rate")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Sanity checks

# COMMAND ----------

silver_revenue = transactions.agg(F.sum("price")).first()[0]
rfm_revenue = spark.table(f"{GOLD}.customer_rfm").agg(F.sum("monetary")).first()[0]
anomaly_revenue = spark.table(f"{GOLD}.daily_anomalies").agg(F.sum("revenue")).first()[0]
print(f"silver revenue {silver_revenue:,.4f} | rfm {rfm_revenue:,.4f} | daily_anomalies {anomaly_revenue:,.4f}")
assert abs(silver_revenue - rfm_revenue) < 1e-6 * silver_revenue, "customer_rfm revenue differs from silver"
assert abs(silver_revenue - anomaly_revenue) < 1e-6 * silver_revenue, "daily_anomalies revenue differs from silver"

n_customers = spark.table(f"{GOLD}.customer_rfm").count()
n_in_segments = spark.table(f"{GOLD}.customer_segments").agg(F.sum("customers")).first()[0]
assert n_customers == n_in_segments, "customers are lost or duplicated in customer_segments"
print(f"{n_customers:,} customers, all in a segment")
