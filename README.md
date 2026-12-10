# H&M Retail Intelligence

Scalable customer and product analytics with Apache Spark on Databricks, built on the Kaggle
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
dataset (31.8M transactions, 1.37M customers, 105K articles, 20 Sep 2018 – 22 Sep 2020).

Stack: Databricks (serverless), PySpark, Spark SQL, Delta Lake, Unity Catalog, AI/BI Dashboards, MLflow.

Prices in the dataset are scaled: every revenue figure is in scaled units, not euros.

## Architecture

Medallion layers, one Unity Catalog schema each, all in the `hm` catalog:

```
/Volumes/hm/bronze/raw/*.csv
        │  01_ingest_bronze
        ▼
hm.bronze   raw Delta tables, explicit schema, _ingested_at / _source_file
        │  02a_profile_bronze, 02b_silver, 02c_dq_checks
        ▼
hm.silver   typed and cleaned tables, quarantine for bad rows, sales_enriched, dq_results
        │  03_gold_customers, 04a_gold_sales, 04b_gold_products
        ▼
hm.gold     analytics tables (sales, products, customers, anomalies, recommendations, perf_results)
        │
        ├── bi/retail_sales.lvdash.json   AI/BI dashboard
        ├── 04c_sql_analytics.sql         Spark SQL analysis, Genie benchmarks
        └── 06a–06e                        recommender (hm.ml) and K-means segments
```

`02c_dq_checks` raises an error on a critical data-quality failure, so a job running the notebooks in order stops
before Gold.

## Run order

| Step | Notebook | Writes | Docs |
|---|---|---|---|
| 1 | `01_ingest_bronze` | `hm.bronze.transactions_raw`, `customers_raw`, `articles_raw` | [bronze_and_performance.md](docs/bronze_and_performance.md) |
| 2 | `02a_profile_bronze` | `hm.silver.bronze_profile` | [tables_silver_and_customer_gold.md](docs/tables_silver_and_customer_gold.md) |
| 3 | `02b_silver` | `hm.silver.*` | same |
| 4 | `02c_dq_checks` | `hm.silver.dq_results` | same |
| 5 | `03_gold_customers` | `daily_anomalies`, `customer_rfm`, `customer_segments`, `repeat_purchase` | same |
| 6 | `04a_gold_sales`, `04b_gold_products` | sales, channel and product Gold tables | [role_c.md](docs/role_c.md) |
| 7 | `04c_sql_analytics` | nothing (20 analytical queries) | [role_c.md](docs/role_c.md), [genie.md](docs/genie.md) |
| 8 | `05_perf_bronze`, `05b_perf_silver` | `hm.gold.perf_results` | [bronze_and_performance.md](docs/bronze_and_performance.md) |
| 9 | `06a` → `06e` (optional extension) | `hm.ml.*`, `hm.gold.recommendations*`, model `hm.ml.als_recommender` | [role_d.md](docs/role_d.md) |

Every notebook pins serverless environment version 6. `02b`, `05` and `05b` rewrite tens of millions of rows: they are
heavy runs.

## Results

A summary of the business findings and technical results is in [docs/findings.md](docs/findings.md).

## Repository layout

| Path | Content |
|---|---|
| `01_*` … `06_*` | Databricks notebooks (Python source format) and one SQL notebook |
| `recsys.py`, `recsys_model.py` | shared recommender code imported by the `06*` notebooks |
| `bi/` | dashboard definition, Genie benchmark questions and results template |
| `docs/` | per-area documentation and the findings summary |
| `tests/` | local tests: Gold SQL logic on SQLite (`test_role_c.py`) and recommender helpers on local Spark (`test_role_d.py`) |

## Tests

```sh
python -m unittest tests.test_role_c -v                 # standard library only
pip install "pyspark>=4.0" numpy pandas mlflow-skinny  # Java 17 for local Spark
python -m unittest tests.test_role_d -v
```
