# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06d · Recommender: final model, registry, gold.recommendations
# MAGIC
# MAGIC 1. Takes the best ALS configuration from `hm.ml.model_metrics` (06c) and retrains it on the **latest** N weeks,
# MAGIC    up to 2020-09-22: these recommendations are for the week after the data ends, so the test week is now history.
# MAGIC 2. Registers `hm.ml.als_recommender` in Unity Catalog, alias `champion`. The registered model is ALS + fallback:
# MAGIC    it holds the ALS factors and the popular list of the last week, and answers any `customer_id`
# MAGIC    (`recsys_model.ALSRecommender`, no Spark needed to serve it).
# MAGIC 3. Writes the tables for C's "ML" dashboard page.
# MAGIC
# MAGIC | Table | Grain | Content |
# MAGIC |---|---|---|
# MAGIC | `hm.gold.recommendations` | active customer × rank 1-12 | article, ALS score, article names |
# MAGIC | `hm.gold.recommendations_cold_start` | rank 1-12 | what a customer unknown to the model gets: popular articles of the last week |
# MAGIC
# MAGIC Active customer = bought something in the last N weeks of the data (N of the best run): exactly the customers ALS
# MAGIC has factors for.

# COMMAND ----------

import json
import os
import tempfile

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

import recsys
from recsys import K, TEST_END
from recsys_model import ALSRecommender, load_factors, save_factors

MODEL_NAME = f"{recsys.ML}.als_recommender"
GOLD = "hm.gold"

mlflow.set_experiment(recsys.EXPERIMENT)
mlflow.set_registry_uri("databricks-uc")

display(spark.table(f"{recsys.ML}.model_comparison").orderBy(F.desc("map_at_12")))

best = (spark.table(recsys.METRICS_TABLE).filter("model = 'als'")
        .orderBy(F.desc("map_at_12")).first())
assert best is not None, "no ALS runs in hm.ml.model_metrics: run 06c_ml_als first"
cfg = json.loads(best.params)
print(f"best ALS run: {best.run_name}  MAP@12 {best.map_at_12:.5f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Retrain on the latest N weeks

# COMMAND ----------

transactions = spark.table("hm.silver.transactions").select("t_dat", "customer_id", "article_id")
weeks = int(cfg["weeks"])
start = recsys.window_start(TEST_END, weeks)

pairs = (transactions.filter(recsys.between(start, TEST_END))
         .groupBy("customer_id", "article_id").agg(F.count(F.lit(1)).cast("float").alias("n")))
indexer = StringIndexer(inputCols=["customer_id", "article_id"],
                        outputCols=["customer_idx", "article_idx"]).fit(pairs)
final = (indexer.transform(pairs)
         .withColumn("customer_idx", F.col("customer_idx").cast("int"))
         .withColumn("article_idx", F.col("article_idx").cast("int")))
final.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{recsys.ML}.interactions_final")
final = spark.table(f"{recsys.ML}.interactions_final")

customer_index = final.select("customer_idx", "customer_id").distinct()
article_index = final.select("article_idx", "article_id").distinct()
n_customers, n_articles = customer_index.count(), article_index.count()
size_mb = recsys.als_size_mb(n_customers, n_articles, int(cfg["rank"]))
print(f"{start} … {TEST_END}: {n_customers:,} customers, {n_articles:,} articles, model {size_mb:.1f} MB")
assert size_mb <= recsys.MODEL_SIZE_LIMIT_MB, "the final window is bigger than in 06c: lower rank or weeks"

als = ALS(userCol="customer_idx", itemCol="article_idx", ratingCol="n",
          implicitPrefs=True, coldStartStrategy="drop", nonnegative=False,
          rank=int(cfg["rank"]), regParam=float(cfg["regParam"]), alpha=float(cfg["alpha"]),
          maxIter=int(cfg["maxIter"]), seed=int(cfg["seed"]))
model = als.fit(final.select("customer_idx", "article_idx", "n"))

popular = recsys.top_articles(transactions, recsys.window_start(TEST_END, 1), TEST_END)
print("fallback (popular, last week):", popular)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Register `hm.ml.als_recommender`

# COMMAND ----------

customers_pd = (model.userFactors.withColumnRenamed("id", "customer_idx")
                .join(customer_index, "customer_idx").select("customer_id", "features").toPandas())
articles_pd = (model.itemFactors.withColumnRenamed("id", "article_idx")
               .join(article_index, "article_idx").select("article_id", "features").toPandas())

tmp = tempfile.mkdtemp()
factors_path = os.path.join(tmp, "als_factors.npz")
save_factors(factors_path,
             customers_pd["customer_id"].tolist(), np.stack(customers_pd["features"].to_numpy()),
             articles_pd["article_id"].tolist(), np.stack(articles_pd["features"].to_numpy()),
             popular, K)
print(f"factors file: {os.path.getsize(factors_path) / 1024 ** 2:.1f} MB")

scorer = load_factors(factors_path)
example = pd.DataFrame({"customer_id": [customers_pd["customer_id"].iloc[0], "customer_unknown_to_the_model"]})
example_out = pd.DataFrame({"customer_id": example["customer_id"],
                            "article_ids": scorer.recommend(example["customer_id"])})
assert example_out["article_ids"].iloc[1] == popular, "an unknown customer must get the popular list"

params = {**cfg, "train_from": str(start), "train_to": str(TEST_END),
          "customers": n_customers, "articles": n_articles, "selected_run": best.run_name}
with mlflow.start_run(run_name="als_final") as run:
    mlflow.set_tags({"model": "als", "stage": "final", "selected_mlflow_run_id": best.mlflow_run_id})
    mlflow.log_params(params)
    mlflow.log_metrics({"holdout_map_at_12": best.map_at_12, "holdout_recall_at_12": best.recall_at_12,
                        "model_size_mb": size_mb})
    info = mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=ALSRecommender(),
        artifacts={"factors": factors_path},
        code_paths=["recsys_model.py"],
        signature=infer_signature(example, example_out),
        input_example=example,
        pip_requirements=[f"mlflow=={mlflow.__version__}", f"numpy=={np.__version__}", f"pandas=={pd.__version__}"],
        registered_model_name=MODEL_NAME)

version = info.registered_model_version
MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
print(f"registered {MODEL_NAME} version {version}, alias champion")

loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
display(loaded.predict(example))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. gold.recommendations

# COMMAND ----------

articles = spark.table("hm.silver.articles")
NAME_COLS = [c for c in ["prod_name", "product_type_name", "product_group_name", "colour_group_name",
                         "index_group_name"] if c in articles.columns]
names = articles.select("article_id", *NAME_COLS)

recs = (model.recommendForAllUsers(K)
        .select("customer_idx", F.posexplode("recommendations").alias("pos", "rec"))
        .select("customer_idx", (F.col("pos") + 1).alias("rank"),
                F.col("rec.article_idx").alias("article_idx"), F.col("rec.rating").alias("score")))

recommendations = (recs.join(customer_index, "customer_idx")
                   .join(article_index, "article_idx")
                   .join(F.broadcast(names), "article_id", "left")
                   .select("customer_id", "rank", "article_id", "score", *NAME_COLS)
                   .withColumn("model_version", F.lit(str(version)))
                   .withColumn("generated_at", F.current_timestamp()))
recommendations.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{GOLD}.recommendations")

counts = (spark.table(f"{GOLD}.recommendations").groupBy("customer_id").count()
          .agg(F.count(F.lit(1)).alias("customers"), F.min("count").alias("lo"), F.max("count").alias("hi")).first())
print(f"gold.recommendations: {counts.customers:,} customers, {counts.lo}-{counts.hi} rows each")
assert counts.customers == n_customers and counts.lo == counts.hi == min(K, n_articles)

# COMMAND ----------

last_week_counts = (transactions.filter(recsys.between(recsys.window_start(TEST_END, 1), TEST_END))
                    .groupBy("article_id").agg(F.count(F.lit(1)).alias("purchases_last_week")))
cold_start = (spark.createDataFrame([(i + 1, a) for i, a in enumerate(popular)], "rank INT, article_id STRING")
              .join(last_week_counts, "article_id", "left")
              .join(F.broadcast(names), "article_id", "left")
              .select("rank", "article_id", "purchases_last_week", *NAME_COLS)
              .withColumn("model_version", F.lit(str(version))))
cold_start.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{GOLD}.recommendations_cold_start")
display(spark.table(f"{GOLD}.recommendations_cold_start").orderBy("rank"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Check: the registered model gives the same lists as the table
# MAGIC Both use the same factors; only articles with almost equal scores may swap places (float rounding).

# COMMAND ----------

sample = (spark.table(f"{GOLD}.recommendations").select("customer_id").distinct().limit(200)
          .join(spark.table(f"{GOLD}.recommendations"), "customer_id")
          .groupBy("customer_id").agg(F.collect_set("article_id").alias("items")).toPandas())
served = loaded.predict(sample[["customer_id"]])
overlap = np.mean([len(set(a) & set(b)) / K for a, b in zip(sample["items"], served["article_ids"])])
print(f"registered model vs gold.recommendations: {overlap:.1%} of the articles match")
assert overlap > 0.95

display(spark.table(f"{GOLD}.recommendations").orderBy("customer_id", "rank").limit(36))

# COMMAND ----------

# MAGIC %md
# MAGIC Done: write **«рекомендації готові»** in the team chat. C adds the "ML" page from `hm.gold.recommendations`,
# MAGIC `hm.gold.recommendations_cold_start` and `hm.ml.model_comparison`.
