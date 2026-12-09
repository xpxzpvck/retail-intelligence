# Role D — ML: recommender (ALS)

Task (Kaggle H&M): for every customer predict the 12 articles they buy next week; metric MAP@12. Model: ALS from
Spark MLlib with implicit feedback, compared with two simple baselines. All runs are logged in MLflow
`/Shared/hm_recsys`.

## Run order

| Notebook | Wave | Needs | Writes |
|---|---|---|---|
| `06a_ml_setup_check` | 1 | nothing | nothing (checks Spark ML, `map_at_k`, MLflow) |
| `06b_ml_baselines` | 2 | `hm.silver.transactions` | `hm.ml.ground_truth`, `hm.ml.model_metrics` (popular, repeat_purchase) |
| `06c_ml_als` | 2 | 06b | `hm.ml.interactions`, `hm.ml.model_metrics` (als), view `hm.ml.model_comparison` |
| `06d_ml_register_recommend` | 3 | 06c, `hm.silver.articles` | `hm.ml.interactions_final`, model `hm.ml.als_recommender@champion`, `hm.gold.recommendations`, `hm.gold.recommendations_cold_start` |
| `06e_ml_kmeans_segments` | 3, optional | `hm.gold.customer_rfm` | `hm.ml.customer_clusters` |

All notebooks pin serverless Environment version 6 (Spark ML on serverless needs 4 or newer). They import
`recsys.py` (Spark helpers and metrics) and `recsys_model.py` (the registered model) from the same Git folder.

## Theory

### ALS with implicit feedback (`implicitPrefs=True`)

There are no ratings, only purchases. For customer *u* and article *i*, *r<sub>ui</sub>* = number of purchases in the
train window (a column of `hm.ml.interactions`). Following Hu, Koren, Volinsky (2008):

- preference *p<sub>ui</sub>* = 1 if *r<sub>ui</sub>* > 0, else 0 (also for all the articles the customer never bought);
- confidence *c<sub>ui</sub>* = 1 + α·*r<sub>ui</sub>*: a purchase is a strong "yes", a missing purchase only a weak "no";
- every customer gets a vector *x<sub>u</sub>* and every article a vector *y<sub>i</sub>* of length `rank`; the model
  minimises Σ *c<sub>ui</sub>* (*p<sub>ui</sub>* − *x<sub>u</sub>*·*y<sub>i</sub>*)² + λ (Σ‖*x<sub>u</sub>*‖² + Σ‖*y<sub>i</sub>*‖²)
  over **all** customer × article pairs;
- *alternating least squares*: with the article vectors fixed, each customer's vector is an ordinary ridge regression
  with a closed-form answer, and the other way round. A few alternations (`maxIter`) converge;
- recommendation = the articles with the highest *x<sub>u</sub>*·*y<sub>i</sub>*.

| Parameter | Meaning | Effect |
|---|---|---|
| `rank` | length of the vectors (latent taste dimensions) | more = finer tastes, bigger model, more overfitting. Here ≤ 32 |
| `regParam` (λ) | L2 penalty on the vectors; Spark scales it by the number of rows of each customer / article | higher = smoother, closer to popular items |
| `alpha` (α) | slope of the confidence | higher = purchases outweigh the many zeros more |
| N (ours) | weeks of history in the train window | fashion changes fast: older purchases can hurt |

`coldStartStrategy='drop'`: `transform` drops pairs with an unknown customer or article instead of returning NaN.
ALS has no vector for a customer who is not in its window: these customers get baseline 1 (popular).

Model size: (customers in the window + articles) × `rank` × 4 bytes (float32). Free Edition keeps at most 100 MB per
Spark ML model, so 06c skips grid points over 80 MB.

### MAP@12 and recall@12

For a customer who bought the set *A* in the test week and got the ordered list *P* (repeats removed, cut to 12):

- P(i) = share of hits among the first *i* predictions; rel(i) = 1 if the *i*-th prediction was bought;
- **AP@12** = Σ<sub>i ≤ 12</sub> P(i)·rel(i) / min(|*A*|, 12): rewards hits, and more so near the top of the list;
- **MAP@12** = mean AP@12 over the customers with at least one test-week purchase (the Kaggle rule). A customer
  without predictions scores 0;
- **recall@12** = |*P* ∩ *A*| / |*A*|: share of the bought articles that were in the list, order does not matter.

### Paper example (checked in `06a` and `tests/test_role_d.py`)

| Customer | Bought | Predicted | AP@12 | recall@12 |
|---|---|---|---|---|
| c1 | A, B | A, X, B | (1/1 + 2/3) / 2 = 5/6 | 1 |
| c2 | C | X, Y, C, C | (1/3) / 1 = 1/3 (the repeated C counts once) | 1 |
| c3 | D, E, F | Z, D | (1/2) / 3 = 1/6 | 1/3 |
| c9 | nothing | A | not scored | — |

MAP@12 = (5/6 + 1/3 + 1/6) / 3 = **4/9 ≈ 0.444**; recall@12 = (1 + 1 + 1/3) / 3 = **7/9 ≈ 0.778**.

## Decisions

- **Split**: train ≤ 2020-09-15, test = 2020-09-16 … 2020-09-22 (the last week of the data, Wednesday to Tuesday).
- **Baseline 1 (popular)**: the 12 most bought articles of 2020-09-09 … 2020-09-15, the same for everyone.
- **Baseline 2 (repeat purchases)**: the customer's own articles of the last W weeks (W = 1, 2, 4, 8 tried), most recent
  first, then most bought, filled up to 12 with baseline 1.
- **ALS**: 8 grid points over `rank`, `regParam`, `alpha`, N; `maxIter` 10, seed 42. Evaluated as ALS + fallback on
  **all** test-week customers, so the numbers compare with the baselines directly. MLflow also logs
  `map_at_12_warm` / `map_at_12_cold` (customers ALS knows / does not know) and `warm_share`.
- **ALS losing to repeat purchases is an expected result** on this dataset (customers buy again what they just bought,
  in another size or colour). It is presented, not hidden.
- **Final model**: the best ALS configuration retrained on the latest N weeks up to 2020-09-22 (recommendations are for
  the week after the data). Registered as a pyfunc that holds the ALS factors and the last week's popular list, so the
  registered model itself is ALS + fallback and serves without Spark. `mlflow.spark` is not used: logging Spark ML
  models from serverless (Spark Connect) is not reliable.
- **Active customer** (`gold.recommendations`): bought something in the last N weeks of the data, i.e. ALS has a
  vector for them. Anyone else gets `gold.recommendations_cold_start`.

## Tables

### hm.ml

| Table | Grain | Columns |
|---|---|---|
| `ground_truth` | test-week customer | `customer_id`, `items` ARRAY<STRING> (distinct articles bought), `n_items` |
| `interactions` | customer × article bought in the 12 weeks before the test week | `customer_id`, `article_id`, `n_4w`, `n_8w`, `n_12w` (purchases), `last_purchase_date`, `customer_idx`, `article_idx` (INT, StringIndexer) |
| `interactions_final` | customer × article of the final window | `customer_id`, `article_id`, `n`, `customer_idx`, `article_idx` |
| `model_metrics` | evaluation run | `model` (popular / repeat_purchase / als), `run_name`, `params` (JSON), `map_at_12`, `recall_at_12`, `n_customers`, `train_seconds`, `mlflow_run_id`, `evaluated_at` |
| `model_comparison` (view) | model | best run of each model from `model_metrics` |
| `customer_clusters` | customer (optional, 06e) | `customer_id`, `cluster`, `segment`, `recency_days`, `frequency`, `monetary` |

### hm.gold

| Table | Grain | Columns |
|---|---|---|
| `recommendations` | active customer × rank | `customer_id`, `rank` (1-12), `article_id`, `score` (ALS), `prod_name`, `product_type_name`, `product_group_name`, `colour_group_name`, `index_group_name`, `model_version`, `generated_at` |
| `recommendations_cold_start` | rank | `rank`, `article_id`, `purchases_last_week`, article names, `model_version` |

Article name columns are those present in `hm.silver.articles`.

## Tests

```sh
pip install "pyspark>=4.0" numpy pandas mlflow-skinny   # Java 17 for local Spark
python -m unittest tests.test_role_d -v
```

They check the metrics (paper example, cold start, cut at 12, more than 12 bought), the baseline helpers, the dates
and the registered model (top-k, fallback, pyfunc save / load) on local Spark. They do not run ALS or Databricks
features (serverless Spark ML, MLflow server, Unity Catalog): `06a` checks those on the workspace.

## Slides (wave 3)

1. Task: 12 articles per customer for next week, MAP@12 (Kaggle H&M), the paper example as an illustration.
2. Split: train ≤ 2020-09-15, test week 2020-09-16 … 22; number of test customers, share known to ALS.
3. Baselines vs ALS: `hm.ml.model_comparison`; ALS warm vs cold MAP; why repeat purchases are strong.
4. MLflow: screenshot of Compare on `/Shared/hm_recsys` (MAP@12 by run, rank / alpha / N).
5. Output: `hm.gold.recommendations` on C's "ML" dashboard page; model `hm.ml.als_recommender@champion`.
