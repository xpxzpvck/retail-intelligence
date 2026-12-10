# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06a · ML setup check (wave 1, no H&M data needed)
# MAGIC
# MAGIC Checks, in about a minute, that the compute can do everything the recommender needs:
# MAGIC
# MAGIC 1. Spark ML on serverless: `StringIndexer`, `ALS(implicitPrefs=True)`, `transform` with `coldStartStrategy='drop'`,
# MAGIC    `userFactors`, and the top-k of `recsys.als_recommend` — on a hand-made DataFrame of 5 rows.
# MAGIC    (`recommendForAllUsers` / `recommendForUserSubset` are not used: serverless Unity Catalog rejects them.)
# MAGIC 2. `recsys.map_at_k` against the 3-customer example computed on paper (`docs/role_d.md`).
# MAGIC 3. MLflow: experiment `/Shared/hm_recsys`, a run with a parameter and a metric, read back.
# MAGIC
# MAGIC Spark ML needs **Environment version 4 or newer** (notebook side panel → Environment). This notebook pins 6.
# MAGIC If a cell in section 1 fails, tell the team at once: the ALS plan depends on it.

# COMMAND ----------

import pyspark
from pyspark.sql import functions as F

import recsys

print("pyspark", pyspark.__version__, "| spark", spark.version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. ALS on 5 rows
# MAGIC `n` is the number of purchases: in implicit mode it is not a rating but the confidence `c = 1 + alpha * n`.

# COMMAND ----------

from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS

toy = spark.createDataFrame([
    ("c1", "0101", 3.0),
    ("c1", "0102", 1.0),
    ("c2", "0102", 2.0),
    ("c3", "0101", 1.0),
    ("c3", "0103", 4.0),
], "customer_id STRING, article_id STRING, n FLOAT")

# ALS takes integer ids only; StringIndexer gives 0.0, 1.0, ... (most frequent first), cast to INT
indexer = StringIndexer(inputCols=["customer_id", "article_id"],
                        outputCols=["customer_idx", "article_idx"]).fit(toy)
toy_idx = (indexer.transform(toy)
           .withColumn("customer_idx", F.col("customer_idx").cast("int"))
           .withColumn("article_idx", F.col("article_idx").cast("int")))
display(toy_idx)

als = ALS(userCol="customer_idx", itemCol="article_idx", ratingCol="n",
          implicitPrefs=True, rank=2, regParam=0.1, alpha=10.0, maxIter=5,
          coldStartStrategy="drop", seed=42)
toy_model = als.fit(toy_idx)

# COMMAND ----------

assert toy_model.userFactors.count() == 3 and toy_model.itemFactors.count() == 3

# an unknown customer (idx 99) must be dropped by coldStartStrategy='drop', not get a NaN score
scored = toy_model.transform(spark.createDataFrame([(0, 0), (99, 0)], "customer_idx INT, article_idx INT"))
assert scored.count() == 1, "coldStartStrategy='drop' did not drop the unknown customer"

recs = recsys.als_recommend(spark, toy_model, k=2)
assert recs.count() == 3 * 2
display(recs.orderBy("customer_idx", "rank"))
print("Spark ML: StringIndexer, ALS fit / transform / userFactors and recsys.als_recommend work on this compute")

# COMMAND ----------

# MAGIC %md
# MAGIC Model size rule for the real runs: `(customers + articles) × rank × 4 bytes < 80 MB`.

# COMMAND ----------

for n_customers, n_articles, rank in [(3, 3, 2), (300_000, 30_000, 32), (600_000, 40_000, 32)]:
    print(f"{n_customers:>9,} customers + {n_articles:>7,} articles, rank {rank:>2}: "
          f"{recsys.als_size_mb(n_customers, n_articles, rank):6.1f} MB")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. MAP@12 on the paper example
# MAGIC
# MAGIC | Customer | Bought in test week | Predicted | AP@12 | recall@12 |
# MAGIC |---|---|---|---|---|
# MAGIC | c1 | A, B | A, X, B | (1/1 + 2/3) / 2 = 5/6 | 2/2 = 1 |
# MAGIC | c2 | C | X, Y, C, C | (1/3) / 1 = 1/3 (the repeated C counts once) | 1 |
# MAGIC | c3 | D, E, F | Z, D | (1/2) / 3 = 1/6 | 1/3 |
# MAGIC | c9 | nothing | A | not scored: no purchase in the test week | — |
# MAGIC
# MAGIC MAP@12 = (5/6 + 1/3 + 1/6) / 3 = **4/9 ≈ 0.4444**, recall@12 = (1 + 1 + 1/3) / 3 = **7/9 ≈ 0.7778**.

# COMMAND ----------

lists = "customer_id STRING, items ARRAY<STRING>"
truth = spark.createDataFrame([("c1", ["A", "B"]), ("c2", ["C"]), ("c3", ["D", "E", "F"])], lists)
pred = spark.createDataFrame([("c1", ["A", "X", "B"]), ("c2", ["X", "Y", "C", "C"]),
                              ("c3", ["Z", "D"]), ("c9", ["A"])], lists)

display(recsys.score_customers(pred, truth).orderBy("customer_id"))
result = recsys.evaluate(pred, truth)
print(result)
assert abs(recsys.map_at_k(pred, truth, k=12) - 4 / 9) < 1e-9
assert abs(result["recall_at_12"] - 7 / 9) < 1e-9 and result["n_customers"] == 3

# a customer with no prediction at all scores 0 (cold start without a fallback)
assert abs(recsys.map_at_k(pred.filter("customer_id != 'c3'"), truth) - (5 / 6 + 1 / 3) / 3) < 1e-9
print("map_at_k matches the paper example")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. MLflow experiment `/Shared/hm_recsys`
# MAGIC The check run is deleted afterwards so it does not show up next to the real runs.

# COMMAND ----------

import mlflow

experiment = mlflow.set_experiment(recsys.EXPERIMENT)
print("experiment", experiment.name, experiment.experiment_id)

with mlflow.start_run(run_name="setup_check") as run:
    mlflow.log_params({"rank": 2, "regParam": 0.1, "alpha": 10.0})
    mlflow.log_metric("map_at_12", result["map_at_12"])

logged = mlflow.get_run(run.info.run_id).data
assert logged.params["rank"] == "2" and abs(logged.metrics["map_at_12"] - 4 / 9) < 1e-9
mlflow.delete_run(run.info.run_id)
print("MLflow: parameters and metrics are logged and read back")
