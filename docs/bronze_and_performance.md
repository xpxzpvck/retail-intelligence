# Bronze ingestion and performance experiments (owner: A)

## Bronze: `01_ingest_bronze`

Reads the three Kaggle CSV files from the Unity Catalog volume `/Volumes/hm/bronze/raw/` and writes them, almost
unchanged, as Delta tables in `hm.bronze`:

| Table | Rows | Schema |
|---|---|---|
| `transactions_raw` | 31,788,324 | explicit: `t_dat DATE`, `customer_id STRING`, `article_id STRING`, `price DOUBLE`, `sales_channel_id INT` |
| `customers_raw` | 1,371,980 | all columns STRING, typed in Silver |
| `articles_raw` | 105,542 | all columns STRING, typed in Silver |

- `article_id` is a STRING everywhere: it has a leading zero (`0108775015`) that a numeric type would drop.
- Transactions are read with `mode=FAILFAST`: a row that does not match the schema stops the load instead of becoming
  silent nulls.
- `articles.csv` is read with `multiLine` and `"` as quote and escape character, because `detail_desc` is free text
  with line breaks and quotes.
- Two technical columns are added to every table: `_ingested_at` (load timestamp) and `_source_file`
  (`_metadata.file_path`). Silver drops them.
- The last cells check row counts, the leading zero of `article_id`, the date range and nulls in key columns.

`02a_profile_bronze` then writes a column profile (nulls, distinct values, min, max) to `hm.silver.bronze_profile`.

## Performance experiments

Two notebooks, one results table: `hm.gold.perf_results`
(`experiment, variant, query, runs, first_run_s, median_s, min_s, size_mb, notes, measured_at`).

Method, shared by both notebooks:

- every measurement runs the same action 3 times; we store the first (cold) run, the median and the minimum;
- queries end with `collect()` of a small result, never `count()`: Parquet and Delta can answer `count()` from file
  metadata without reading data;
- compute: serverless, environment version 6, with Photon. Serverless caches data on local disks, so later runs are
  warmer than the first; the first run is kept for that reason.

### `05_perf_bronze`: storage

**Experiment 1: file formats.** The same transactions as CSV (explicit schema), Parquet and Delta.
Q1 = full scan (`max(xxhash64(all columns))`, reads every column), Q2 = daily revenue and row count (reads 2 columns).

| Format | Size, MB | Q1 full scan, median s | Q2 daily totals, median s |
|---|---|---|---|
| CSV | 3,326 | 8.50 | 6.21 |
| Parquet | 735 | 0.73 | 0.45 |
| Delta | 397 | 0.98 | 0.62 |

Delta is 8.4× smaller than CSV and 8.7× faster on a full scan. Parquet is slightly faster than Delta on these two
queries; Delta is smaller and adds ACID transactions, time travel and file statistics.

**Experiment 2: schema handling.** Read the CSV and run Q2.

| Variant | Median s |
|---|---|
| explicit schema | 6.36 |
| `inferSchema=True` | 21.15 |

Inference costs an extra pass over the 3.3 GB file (3.3× slower) and can read `article_id` as a number, dropping the
leading zero. All our CSV reads pass an explicit schema or read strings.

### `05b_perf_silver`: query strategies

**Experiment 3: table layout.** Three copies of `silver.transactions`: plain Delta, partitioned by `year, month`, and
Z-ordered by `customer_id` (`OPTIMIZE ... ZORDER BY`). Q3 = revenue and rows of June 2020, Q4 = all purchases of one
customer (a different customer on every run).

| Layout | Size, MB | Files | Q3 month filter, median s | Q4 one customer, first / median s |
|---|---|---|---|---|
| plain | 288 | 4 | 0.52 | 1.53 / 0.60 |
| partitioned by year, month | 336 | 25 | **0.39** | 0.93 / 0.62 |
| Z-order by customer_id | 298 | 4 | 0.51 | 1.11 / 1.07 |

- Partitioning makes the month filter about 25% faster: Spark reads one folder out of 25. It costs 17% more storage
  (more, smaller files).
- Z-order does not help here. Compressed, the whole table is only about 300 MB in 4 files, so there is almost nothing
  to skip and every query is dominated by a fixed overhead of about half a second. Layout tuning starts to pay off on
  tables with hundreds of files.
- The plain table already filters by month reasonably well, because the source is sorted by date and Delta's per-file
  min/max statistics skip files.

**Experiment 4: join strategy.** Revenue by product group: `transactions` (31.8M rows) joined with `articles`
(105K rows).

| Join | Median s |
|---|---|
| broadcast (`F.broadcast(articles)`) | **1.22** |
| sort-merge (`articles.hint("merge")`) | 2.69 |

Broadcasting the small table is 2.2× faster: the 31.8M-row side is never shuffled. The physical plans show a second
reason on this compute: `PhotonBroadcastHashJoin` runs fully in Photon, while Photon does not support
`SortMergeJoin`, so that plan falls back to the row-based engine.

**Experiment 5: Adaptive Query Execution.** Skipped: serverless compute does not allow changing
`spark.sql.adaptive.enabled` (`CONFIG_NOT_AVAILABLE`). AQE is always on there; all plans above start with
`AdaptiveSparkPlan`.

**Experiment 6: reusing an intermediate result.** Two aggregations (by day, by product group) over 2020 sales from
`sales_enriched`.

| Variant | Median s |
|---|---|
| recompute every time | **1.10** |
| `cache()` | 1.38 |
| materialized Delta table | 1.36 (plus 4.6 s to write it once) |

Caching does not pay off here. Reading and filtering Delta with Photon and the serverless disk cache is already fast,
so keeping the DataFrame in memory saves nothing. Materializing is worth it only when a result is reused many times or
by other notebooks, which is what the Gold tables do.

### Summary

| Strategy | Effect on this data |
|---|---|
| Delta instead of CSV | 8.4× smaller, 8.7× faster full scan |
| explicit schema instead of `inferSchema` | 3.3× faster read, correct types |
| broadcast join for a small dimension table | 2.2× faster |
| partitioning by month | month filter 25% faster, 17% more storage |
| Z-order by customer | no gain at 300 MB / 4 files |
| `cache()` | no gain on serverless with Photon |
| AQE on/off | cannot be changed on serverless |
