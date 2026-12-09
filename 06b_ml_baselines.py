# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06b · Recommender: time split and baselines
# MAGIC
# MAGIC Task (Kaggle H&M): for every customer predict the 12 articles they buy next week; metric MAP@12.
# MAGIC
# MAGIC | Split | Dates |
# MAGIC |---|---|
# MAGIC | train | everything up to 2020-09-15 |
# MAGIC | test | 2020-09-16 … 2020-09-22 (the last week of the data) |
# MAGIC
# MAGIC Only customers who bought something in the test week are scored (the Kaggle rule).
# MAGIC
# MAGIC | Output | Content |
# MAGIC |---|---|
# MAGIC | `hm.ml.ground_truth` | one row per test-week customer: the distinct articles they bought |
# MAGIC | `hm.ml.model_metrics` | rows `popular` and `repeat_purchase` (06c adds `als`) |
# MAGIC | MLflow `/Shared/hm_recsys` | one run per baseline |
# MAGIC
# MAGIC Reads `hm.silver.transactions` (run after B's "Silver is ready").

# COMMAND ----------

import mlflow
from pyspark.sql import functions as F

import recsys
from recsys import K, TEST_START, TEST_END, TRAIN_END

recsys.ensure_metrics_table(spark)
mlflow.set_experiment(recsys.EXPERIMENT)

transactions = spark.table("hm.silver.transactions").select("t_dat", "customer_id", "article_id")
last_day = transactions.agg(F.max("t_dat")).first()[0]
assert last_day == TEST_END, f"data ends on {last_day}, the split expects {TEST_END}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Ground truth

# COMMAND ----------

truth = recsys.ground_truth(transactions).withColumn("n_items", F.size("items"))
truth.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{recsys.ML}.ground_truth")
truth = spark.table(f"{recsys.ML}.ground_truth")

test_customers = truth.select("customer_id")
train_customers = transactions.filter(F.col("t_dat") <= F.lit(TRAIN_END)).select("customer_id").distinct()
recent_customers = (transactions.filter(recsys.between(recsys.window_start(TRAIN_END, 12), TRAIN_END))
                    .select("customer_id").distinct())

stats = truth.agg(F.count(F.lit(1)).alias("customers"), F.avg("n_items").alias("avg_items")).first()
seen_ever = test_customers.join(train_customers, "customer_id").count()
seen_12w = test_customers.join(recent_customers, "customer_id").count()
print(f"test week {TEST_START} … {TEST_END}: {stats.customers:,} customers, {stats.avg_items:.2f} distinct articles each")
print(f"bought before (any time):    {seen_ever / stats.customers:6.1%}")
print(f"bought in the last 12 weeks: {seen_12w / stats.customers:6.1%}  (the rest is cold start for ALS)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Baseline 1 · popular
# MAGIC The 12 most bought articles of the last train week (2020-09-09 … 2020-09-15), the same list for everyone.

# COMMAND ----------

pop_start = recsys.window_start(TRAIN_END, 1)
popular = recsys.top_articles(transactions, pop_start, TRAIN_END)
print("popular:", popular)

predictions = recsys.fill_with_popular(test_customers, popular)
metrics = recsys.evaluate(predictions, truth)
params = {"popular_from": str(pop_start), "popular_to": str(TRAIN_END), "k": K}

recsys.clear_metrics(spark, "popular")
with mlflow.start_run(run_name="baseline_popular") as run:
    mlflow.set_tags({"model": "popular"})
    mlflow.log_params({**params, "popular_items": ",".join(popular)})
    mlflow.log_metrics(metrics)
recsys.record_metrics(spark, "popular", "baseline_popular", params, metrics, run.info.run_id)
print(metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baseline 2 · repeat purchases
# MAGIC Articles the customer bought in the last `W` weeks of train, most recent first (then most bought), filled up to 12
# MAGIC with the popular list. `W` is tried as 1, 2, 4, 8 weeks: a longer memory finds more repeats but also older ones.

# COMMAND ----------

REPEAT_WEEKS = [1, 2, 4, 8]

recsys.clear_metrics(spark, "repeat_purchase")
for weeks in REPEAT_WEEKS:
    start = recsys.window_start(TRAIN_END, weeks)
    own = recsys.repeat_purchase_lists(transactions, test_customers, start, TRAIN_END)
    predictions = recsys.fill_with_popular(test_customers, popular, own)
    metrics = recsys.evaluate(predictions, truth)
    params = {"weeks": weeks, "history_from": str(start), "history_to": str(TRAIN_END), "k": K}
    run_name = f"baseline_repeat_{weeks}w"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model": "repeat_purchase"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
    recsys.record_metrics(spark, "repeat_purchase", run_name, params, metrics, run.info.run_id)
    print(f"{run_name:<22} MAP@12 {metrics['map_at_12']:.5f}  recall@12 {metrics['recall_at_12']:.5f}")

# COMMAND ----------

display(spark.table(recsys.METRICS_TABLE).orderBy(F.desc("map_at_12")))

# COMMAND ----------

# MAGIC %md
# MAGIC Next: `06c_ml_als` trains ALS and adds its runs to the same table.
