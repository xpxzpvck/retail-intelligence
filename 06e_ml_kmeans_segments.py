# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06e · Optional: KMeans segments vs rule-based RFM segments
# MAGIC
# MAGIC Clusters customers of `hm.gold.customer_rfm` (B) on recency, frequency and monetary, and compares the clusters
# MAGIC with B's rule-based `segment`.
# MAGIC
# MAGIC - Features: `log1p` of `recency_days`, `frequency`, `monetary` (all three are heavily skewed), then standardised,
# MAGIC   so no feature dominates the distance.
# MAGIC - `k` from 3 to 7 by silhouette on a 10% sample; the chosen `k` is fitted on all customers.
# MAGIC - Output: `hm.ml.customer_clusters` (customer → cluster, segment); runs in MLflow `/Shared/hm_recsys`.

# COMMAND ----------

import mlflow
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

import recsys

mlflow.set_experiment(recsys.EXPERIMENT)

FEATURES = ["recency_days", "frequency", "monetary"]
rfm = (spark.table("hm.gold.customer_rfm")
       .select("customer_id", "segment", *FEATURES)
       .select("customer_id", "segment", *FEATURES,
               *[F.log1p(F.col(c).cast("double")).alias(f"log_{c}") for c in FEATURES]))

prep = Pipeline(stages=[
    VectorAssembler(inputCols=[f"log_{c}" for c in FEATURES], outputCol="raw"),
    StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
]).fit(rfm)
data = prep.transform(rfm)

# COMMAND ----------

sample = data.sample(fraction=0.1, seed=42)
evaluator = ClusteringEvaluator(featuresCol="features")
scores = {}
for k in range(3, 8):
    scores[k] = evaluator.evaluate(KMeans(k=k, seed=42, featuresCol="features").fit(sample).transform(sample))
    print(f"k={k}: silhouette {scores[k]:.3f}")
best_k = max(scores, key=scores.get)

kmeans = KMeans(k=best_k, seed=42, featuresCol="features").fit(data)
clusters = kmeans.transform(data).withColumnRenamed("prediction", "cluster")

with mlflow.start_run(run_name=f"kmeans_rfm_k{best_k}"):
    mlflow.set_tags({"model": "kmeans_rfm"})
    mlflow.log_params({"k": best_k, "features": ",".join(f"log1p({c})" for c in FEATURES), "k_tried": "3-7"})
    mlflow.log_metrics({f"silhouette_k{k}": s for k, s in scores.items()})

clusters.select("customer_id", "cluster", "segment", *FEATURES).write.mode("overwrite") \
    .option("overwriteSchema", True).saveAsTable(f"{recsys.ML}.customer_clusters")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cluster profiles and the rule-based segments
# MAGIC Name each cluster from its profile (e.g. "recent big spenders") before showing it; compare with the crosstab:
# MAGIC a cluster that is mostly one segment confirms the rule, a mixed one shows where the rules cut through a group.

# COMMAND ----------

result = spark.table(f"{recsys.ML}.customer_clusters")
display(result.groupBy("cluster")
        .agg(F.count(F.lit(1)).alias("customers"),
             *[F.expr(f"percentile_approx({c}, 0.5)").alias(f"median_{c}") for c in FEATURES])
        .orderBy("cluster"))

# COMMAND ----------

display(result.groupBy("cluster").pivot("segment").count().fillna(0).orderBy("cluster"))
