"""Shared code for the recommender notebooks 06a-06e (owner: D).

A plain Python module, not a notebook: the 06* notebooks run from the same Git folder and do `import recsys`.

Formats used everywhere:
- a *list* DataFrame has one row per customer: `customer_id STRING`, `items ARRAY<STRING>` (article ids, best first);
- a *ranked* DataFrame has one row per recommendation: `customer_id`, `article_id`, `rank` (1 = best).
"""
import json
from datetime import date, timedelta

from pyspark.sql import functions as F

K = 12

# Time split. The data ends on 2020-09-22 (Tuesday); a week runs Wednesday .. Tuesday.
TEST_START = date(2020, 9, 16)
TEST_END = date(2020, 9, 22)
TRAIN_END = TEST_START - timedelta(days=1)  # 2020-09-15

# Free Edition keeps at most 100 MB per Spark ML model; stay well below it
MODEL_SIZE_LIMIT_MB = 80
MAX_RANK = 32

EXPERIMENT = "/Shared/hm_recsys"
ML = "hm.ml"
METRICS_TABLE = f"{ML}.model_metrics"


def window_start(end, weeks):
    """First day of the `weeks` full weeks that end on `end` (inclusive): window_start(TRAIN_END, 1) = 2020-09-09."""
    return end - timedelta(days=7 * weeks - 1)


def between(start, end, col="t_dat"):
    return F.col(col).between(F.lit(start), F.lit(end))


# ---------------------------------------------------------------- ground truth and baselines

def ground_truth(transactions, start=TEST_START, end=TEST_END):
    """List DataFrame: the distinct articles each customer bought between start and end."""
    return (transactions.filter(between(start, end))
            .groupBy("customer_id")
            .agg(F.collect_set("article_id").alias("items")))


def top_articles(transactions, start, end, k=K):
    """The k most bought articles (transaction rows) between start and end, as a Python list. Ties: article_id."""
    rows = (transactions.filter(between(start, end))
            .groupBy("article_id").agg(F.count(F.lit(1)).alias("n"))
            .orderBy(F.desc("n"), "article_id")
            .limit(k).collect())
    return [r.article_id for r in rows]


def ranked_to_lists(ranked, rank_col="rank"):
    """Ranked DataFrame -> list DataFrame, items ordered by rank.

    collect_list does not keep any order, so (rank, article_id) structs are collected and sorted.
    """
    return (ranked.groupBy("customer_id")
            .agg(F.array_sort(F.collect_list(F.struct(F.col(rank_col).alias("r"),
                                                      F.col("article_id").alias("a")))).alias("_s"))
            .select("customer_id", F.expr("transform(_s, s -> s.a)").alias("items")))


def fill_with_popular(customers, popular, lists=None, k=K):
    """Every customer of `customers` gets k items: their own list first, then popular items they do not have yet.

    customers: DataFrame with a distinct `customer_id`; lists: list DataFrame that may miss customers (cold start),
    None = popular only (baseline 1).
    """
    pop = F.array(*[F.lit(a) for a in popular])
    base = customers.select("customer_id")
    if lists is None:
        return base.select("customer_id", F.slice(pop, 1, k).alias("items"))
    own = F.coalesce(F.col("items"), F.array().cast("array<string>"))
    return (base.join(lists.select("customer_id", "items"), "customer_id", "left")
            .select("customer_id", F.slice(F.array_distinct(F.concat(own, pop)), 1, k).alias("items")))


def repeat_purchase_lists(transactions, customers, start, end, k=K):
    """Baseline 2 before the popular fill: what each customer bought between start and end,
    most recent first, then most bought, then article_id. Only `customers` are computed."""
    from pyspark.sql.window import Window

    bought = (transactions.filter(between(start, end))
              .join(customers.select("customer_id"), "customer_id")
              .groupBy("customer_id", "article_id")
              .agg(F.max("t_dat").alias("last_date"), F.count(F.lit(1)).alias("n")))
    w = Window.partitionBy("customer_id").orderBy(F.desc("last_date"), F.desc("n"), "article_id")
    return ranked_to_lists(bought.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= k))


# ---------------------------------------------------------------- metrics

def score_customers(predictions, truth, k=K):
    """AP@k and recall@k per customer of `truth` (list DataFrames, one row per customer).

    - only customers who bought something in the test week are scored (Kaggle H&M rule);
    - a customer without predictions scores 0;
    - repeated predictions count once, the list is cut to k after removing repeats;
    - AP@k = sum over positions i <= k of P(i) * rel(i), divided by min(|truth|, k);
    - recall@k = |pred ∩ truth| / |truth|.
    """
    gt = truth.select("customer_id", F.array_distinct("items").alias("gt")).filter(F.size("gt") > 0)
    pred = predictions.select("customer_id", F.slice(F.array_distinct("items"), 1, k).alias("pred"))
    joined = (gt.join(pred, "customer_id", "left")
              # an empty array of the same type as gt
              .withColumn("pred", F.coalesce(F.col("pred"), F.expr("filter(gt, x -> false)"))))
    # P(i) = hits in the first i+1 positions / (i+1); transform gives i from 0
    ap = F.expr(f"""
        aggregate(
          transform(pred, (x, i) -> IF(array_contains(gt, x),
                                       size(filter(slice(pred, 1, i + 1), y -> array_contains(gt, y))) / (i + 1),
                                       0D)),
          0D, (acc, v) -> acc + v) / least(size(gt), {k})""")
    recall = F.size(F.array_intersect("pred", "gt")) / F.size("gt")
    return joined.select("customer_id", ap.alias("ap"), recall.alias("recall"))


def evaluate(predictions, truth, k=K):
    """{'map_at_12': ..., 'recall_at_12': ..., 'n_customers': ...} over the customers of `truth`."""
    row = (score_customers(predictions, truth, k)
           .agg(F.avg("ap"), F.avg("recall"), F.count(F.lit(1))).first())
    return {f"map_at_{k}": float(row[0] or 0.0), f"recall_at_{k}": float(row[1] or 0.0), "n_customers": int(row[2])}


def map_at_k(predictions, ground_truth, k=K):
    """MAP@k of list DataFrames `predictions` vs `ground_truth` (see score_customers)."""
    return evaluate(predictions, ground_truth, k)[f"map_at_{k}"]


# ---------------------------------------------------------------- ALS helpers

def als_size_mb(n_customers, n_articles, rank):
    """Size of the ALS factors: (customers + articles) x rank float32 values."""
    return (n_customers + n_articles) * rank * 4 / 1024 ** 2


def als_recommend(spark, model, k=K, users=None):
    """Ranked DataFrame `customer_idx`, `rank` (1 = best), `article_idx`, `score` (ALS): the top k articles of every
    customer the model knows, or only of `users` (a DataFrame with `customer_idx`).

    Replaces ALSModel.recommendForAllUsers / recommendForUserSubset: serverless Unity Catalog rejects them
    (UC_COMMAND_NOT_SUPPORTED: Spark higher-order functions). The factors (< 80 MB) are scored on the driver with
    numpy, the same code as the registered model (recsys_model.top_k)."""
    import numpy as np
    import pandas as pd
    from recsys_model import top_k

    user_factors = model.userFactors
    if users is not None:
        user_factors = user_factors.join(users.select(F.col("customer_idx").alias("id")).distinct(), "id")
    schema = "customer_idx INT, rank INT, article_idx INT, score FLOAT"
    u = user_factors.toPandas()
    if u.empty:
        return spark.createDataFrame([], schema)
    i = model.itemFactors.toPandas()
    user_ids, item_ids = u["id"].to_numpy(np.int32), i["id"].to_numpy(np.int32)
    user_matrix = np.stack(u["features"].to_numpy()).astype(np.float32)
    item_matrix = np.stack(i["features"].to_numpy()).astype(np.float32)

    parts = [pd.DataFrame({"customer_idx": np.repeat(user_ids[start:start + len(top)], top.shape[1]),
                           "rank": np.tile(np.arange(1, top.shape[1] + 1, dtype=np.int32), len(top)),
                           "article_idx": item_ids[top].ravel(),
                           "score": scores.ravel()})
             for start, top, scores in top_k(user_matrix, item_matrix, k)]
    return spark.createDataFrame(pd.concat(parts, ignore_index=True), schema)


# ---------------------------------------------------------------- hm.ml.model_metrics

def ensure_metrics_table(spark):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {ML}")
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {METRICS_TABLE} (
          model STRING COMMENT 'popular / repeat_purchase / als',
          run_name STRING,
          params STRING COMMENT 'JSON',
          map_at_12 DOUBLE,
          recall_at_12 DOUBLE,
          n_customers BIGINT COMMENT 'customers with a purchase in the test week',
          train_seconds DOUBLE,
          mlflow_run_id STRING,
          evaluated_at TIMESTAMP)""")


def clear_metrics(spark, model):
    """A notebook replaces only its own model's rows, so reruns do not pile up."""
    spark.sql(f"DELETE FROM {METRICS_TABLE} WHERE model = '{model}'")


def record_metrics(spark, model, run_name, params, metrics, run_id, train_seconds=None):
    row = [(model, run_name, json.dumps(params, sort_keys=True, default=str),
            metrics[f"map_at_{K}"], metrics[f"recall_at_{K}"], metrics["n_customers"],
            None if train_seconds is None else float(train_seconds), run_id)]
    (spark.createDataFrame(row, "model STRING, run_name STRING, params STRING, map_at_12 DOUBLE, "
                                "recall_at_12 DOUBLE, n_customers BIGINT, train_seconds DOUBLE, "
                                "mlflow_run_id STRING")
     .withColumn("evaluated_at", F.current_timestamp())
     .write.mode("append").saveAsTable(METRICS_TABLE))
