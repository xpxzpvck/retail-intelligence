# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06c · Recommender: ALS (implicit feedback)
# MAGIC
# MAGIC | Output | Content |
# MAGIC |---|---|
# MAGIC | `hm.ml.interactions` | customer × article pairs of the last 12 train weeks: integer ids for ALS, purchases in the last 4 / 8 / 12 weeks |
# MAGIC | MLflow `/Shared/hm_recsys` | one run per grid point: parameters, MAP@12, recall@12, training time, model size |
# MAGIC | `hm.ml.model_metrics` | rows `als` next to the baselines from 06b |
# MAGIC | `hm.ml.model_comparison` | view: the best run of each model, the table for the slides and the dashboard |
# MAGIC
# MAGIC Run `06b_ml_baselines` first: it writes `hm.ml.ground_truth` and the baseline rows.
# MAGIC
# MAGIC Final model = ALS + cold-start fallback: customers the model does not know (no purchase in its window) get the
# MAGIC popular list of baseline 1, and an ALS list is never shorter than 12. That is what is evaluated here, on **all**
# MAGIC test-week customers, so the numbers compare directly with the baselines.

# COMMAND ----------

import time

import mlflow
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

import recsys
from recsys import K, TRAIN_END

ML = recsys.ML
WINDOWS = [4, 8, 12]  # train window N in weeks, a hyperparameter

recsys.ensure_metrics_table(spark)
mlflow.set_experiment(recsys.EXPERIMENT)

transactions = spark.table("hm.silver.transactions").select("t_dat", "customer_id", "article_id")
truth = spark.table(f"{ML}.ground_truth")
test_customers = truth.select("customer_id")

popular = recsys.top_articles(transactions, recsys.window_start(TRAIN_END, 1), TRAIN_END)
print("fallback (popular):", popular)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. ml.interactions
# MAGIC One row per customer × article bought in the last 12 weeks before the test week. `n_4w`, `n_8w`, `n_12w` = number of
# MAGIC purchases (transaction rows) in the last 4 / 8 / 12 weeks: this is the confidence for ALS. A window of N weeks takes
# MAGIC the rows with `n_{N}w > 0`. Old purchases are left out on purpose: fashion changes fast.
# MAGIC
# MAGIC `StringIndexer` turns the string ids into integers (ALS accepts int only). It is fitted once on the 12-week pairs, so
# MAGIC all windows share the ids; ALS only keeps factors for ids that occur in its training rows.

# COMMAND ----------

first_day = recsys.window_start(TRAIN_END, max(WINDOWS))
pairs = (transactions.filter(recsys.between(first_day, TRAIN_END))
         .groupBy("customer_id", "article_id")
         .agg(*[F.sum(F.when(F.col("t_dat") >= F.lit(recsys.window_start(TRAIN_END, w)), 1).otherwise(0))
                 .cast("int").alias(f"n_{w}w") for w in WINDOWS],
              F.max("t_dat").alias("last_purchase_date")))

indexer = StringIndexer(inputCols=["customer_id", "article_id"],
                        outputCols=["customer_idx", "article_idx"]).fit(pairs)
interactions = (indexer.transform(pairs)
                .withColumn("customer_idx", F.col("customer_idx").cast("int"))
                .withColumn("article_idx", F.col("article_idx").cast("int")))

interactions.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{ML}.interactions")
interactions = spark.table(f"{ML}.interactions")
article_index = interactions.select("article_idx", "article_id").distinct()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Window sizes and model size
# MAGIC `(customers in the window + articles) × rank × 4 bytes` must stay below 80 MB (Free Edition limit: 100 MB per model).

# COMMAND ----------

window_stats = {}
for w in WINDOWS:
    rows = interactions.filter(F.col(f"n_{w}w") > 0)
    s = rows.agg(F.countDistinct("customer_idx").alias("customers"),
                 F.countDistinct("article_idx").alias("articles"),
                 F.count(F.lit(1)).alias("pairs")).first()
    warm = test_customers.join(rows.select("customer_id").distinct(), "customer_id").count()
    window_stats[w] = {"customers": s.customers, "articles": s.articles, "pairs": s.pairs,
                       "warm_share": warm / test_customers.count()}
    sizes = "  ".join(f"rank {r}: {recsys.als_size_mb(s.customers, s.articles, r):5.1f} MB" for r in (8, 16, 32))
    print(f"N={w:>2} weeks: {s.customers:>8,} customers, {s.articles:>6,} articles, {s.pairs:>9,} pairs, "
          f"test customers known: {window_stats[w]['warm_share']:.1%} | {sizes}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Grid
# MAGIC - `rank`: number of latent factors (taste dimensions); more = finer tastes, bigger model, more overfitting.
# MAGIC - `regParam`: L2 penalty on the factors (Spark scales it by the number of rows of each customer / article).
# MAGIC - `alpha`: confidence slope, `c = 1 + alpha * n`; how much more a purchase counts than "not bought".
# MAGIC - `N`: weeks of history.
# MAGIC
# MAGIC A grid point over the size limit is skipped and printed, not trained.

# COMMAND ----------

GRID = [
    {"weeks": 4,  "rank": 16, "regParam": 0.1,  "alpha": 10.0},
    {"weeks": 4,  "rank": 32, "regParam": 0.1,  "alpha": 10.0},
    {"weeks": 4,  "rank": 32, "regParam": 0.1,  "alpha": 40.0},
    {"weeks": 4,  "rank": 32, "regParam": 1.0,  "alpha": 10.0},
    {"weeks": 4,  "rank": 32, "regParam": 0.01, "alpha": 10.0},
    {"weeks": 8,  "rank": 16, "regParam": 0.1,  "alpha": 10.0},
    {"weeks": 8,  "rank": 32, "regParam": 0.1,  "alpha": 10.0},
    {"weeks": 12, "rank": 16, "regParam": 0.1,  "alpha": 10.0},
]
MAX_ITER = 10
SEED = 42


def als_lists(model, users):
    """List DataFrame of ALS recommendations (k per customer) for `users` (customer_id, customer_idx)."""
    recs = (model.recommendForUserSubset(users.select("customer_idx"), K)
            .select("customer_idx", F.posexplode("recommendations").alias("pos", "rec"))
            .select("customer_idx", (F.col("pos") + 1).alias("rank"), F.col("rec.article_idx").alias("article_idx")))
    ranked = recs.join(users, "customer_idx").join(article_index, "article_idx")
    return recsys.ranked_to_lists(ranked)

# COMMAND ----------

recsys.clear_metrics(spark, "als")
results = []

for cfg in GRID:
    w, rank = cfg["weeks"], cfg["rank"]
    stats = window_stats[w]
    size_mb = recsys.als_size_mb(stats["customers"], stats["articles"], rank)
    run_name = f"als_N{w}_r{rank}_reg{cfg['regParam']}_a{cfg['alpha']:g}"
    if rank > recsys.MAX_RANK or size_mb > recsys.MODEL_SIZE_LIMIT_MB:
        print(f"SKIP {run_name}: {size_mb:.1f} MB")
        continue

    train = (interactions.filter(F.col(f"n_{w}w") > 0)
             .select("customer_idx", "article_idx", F.col(f"n_{w}w").cast("float").alias("n")))
    als = ALS(userCol="customer_idx", itemCol="article_idx", ratingCol="n",
              implicitPrefs=True, coldStartStrategy="drop", nonnegative=False,
              rank=rank, regParam=cfg["regParam"], alpha=cfg["alpha"], maxIter=MAX_ITER, seed=SEED)

    t0 = time.time()
    model = als.fit(train)
    train_seconds = time.time() - t0

    # customers the model knows get ALS, the rest (cold start) the popular list
    warm_users = (train.select("customer_idx").distinct()
                  .join(interactions.select("customer_idx", "customer_id").distinct(), "customer_idx")
                  .join(test_customers, "customer_id"))
    predictions = recsys.fill_with_popular(test_customers, popular, als_lists(model, warm_users))

    per_customer = (recsys.score_customers(predictions, truth)
                    .join(warm_users.select("customer_id").withColumn("warm", F.lit(True)), "customer_id", "left"))
    agg = per_customer.agg(F.avg("ap").alias("map"), F.avg("recall").alias("recall"), F.count(F.lit(1)).alias("n"),
                           F.avg(F.when(F.col("warm"), F.col("ap"))).alias("map_warm"),
                           F.avg(F.when(F.col("warm").isNull(), F.col("ap"))).alias("map_cold")).first()
    metrics = {"map_at_12": agg.map, "recall_at_12": agg.recall, "n_customers": agg.n}
    params = {**cfg, "maxIter": MAX_ITER, "seed": SEED, "implicitPrefs": True, "coldStartStrategy": "drop",
              "customers": stats["customers"], "articles": stats["articles"], "pairs": stats["pairs"]}

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model": "als"})
        mlflow.log_params(params)
        mlflow.log_metrics({**metrics, "map_at_12_warm": agg.map_warm or 0.0, "map_at_12_cold": agg.map_cold or 0.0,
                            "warm_share": stats["warm_share"], "train_seconds": train_seconds,
                            "model_size_mb": size_mb})
    recsys.record_metrics(spark, "als", run_name, params, metrics, run.info.run_id, train_seconds)
    results.append((run_name, agg.map, agg.recall, agg.map_warm, train_seconds, size_mb))
    print(f"{run_name:<32} MAP@12 {agg.map:.5f}  recall@12 {agg.recall:.5f}  warm MAP {agg.map_warm or 0:.5f}  "
          f"{train_seconds:5.0f} s  {size_mb:5.1f} MB")
    del model  # frees the server-side ML cache on serverless

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. ALS vs baselines
# MAGIC `hm.ml.model_comparison` keeps the best run of each model. If ALS loses to repeat purchases, that is a normal
# MAGIC result on H&M: customers often buy again what they just bought (another size or colour), and repeat purchases are a
# MAGIC known strong baseline in this competition. Present it, do not hide it; `map_at_12_warm` vs `map_at_12_cold` in
# MAGIC MLflow shows where ALS helps.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {ML}.model_comparison AS
SELECT model, run_name, params, map_at_12, recall_at_12, n_customers, train_seconds, mlflow_run_id
FROM (SELECT *, row_number() OVER (PARTITION BY model ORDER BY map_at_12 DESC) AS rn FROM {recsys.METRICS_TABLE})
WHERE rn = 1
""")
display(spark.table(f"{ML}.model_comparison").orderBy(F.desc("map_at_12")))

# COMMAND ----------

display(spark.table(recsys.METRICS_TABLE).orderBy("model", F.desc("map_at_12")))

# COMMAND ----------

# MAGIC %md
# MAGIC For the slides: MLflow → experiment `/Shared/hm_recsys` → select all runs → **Compare**, chart `map_at_12` by run.
# MAGIC
# MAGIC Next: `06d_ml_register_recommend` retrains the best ALS on data up to 2020-09-22, registers it and writes
# MAGIC `hm.gold.recommendations`.
