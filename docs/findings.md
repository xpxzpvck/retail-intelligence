# Findings: business results and technical results

All numbers come from the Gold tables and `hm.gold.perf_results` on the full dataset (31,788,324 transactions,
1,371,980 customers, 105,542 articles, 20 Sep 2018 – 22 Sep 2020). Revenue is in scaled units, not euros.

## Business findings

### Sales overview (`04a_gold_sales`, dashboard)

- 31.79M items sold to 1.36M purchasing customers, 884.65K scaled revenue in total.
- Sales channel 2 brings **75.6%** of revenue. The dataset does not say which channel is online and which is the store,
  so we keep the IDs.
- Monthly revenue is seasonal, with a peak every early summer.

### Products (`04b_gold_products`, `03_gold_customers`)

- Garment Upper body is the largest product group, about 340K scaled revenue, followed by lower-body and full-body
  garments.
- The best-selling article by revenue is `0706016001`.
- Upper-body garments also have the highest repeat rate: **22.6%** of their buyers bought from the group again within
  30 days.

### Customers (`03_gold_customers`)

RFM scores (recency, frequency, monetary, 1–5 each) mapped to rule-based segments:

| Segment | Share of customers | Share of revenue |
|---|---|---|
| Champions | 27.7% | 67.9% |
| Loyal | 18.5% | 16.5% |
| At risk | 13.7% | 9.8% |
| Lost | 26.3% | 3.8% |
| Promising | 12.1% | 1.8% |
| New | 1.7% | 0.3% |

- **28% of customers (Champions) bring 68% of revenue**; Lost customers are a quarter of the base but bring under 4%.
- **67.1%** of purchasing customers bought on more than one day.

### Unusual days (`daily_anomalies`)

Each day is compared with the previous 28 days; |z| > 3 on revenue or transactions flags it.

- **23 of 734 days** are anomalies, 13 of them major.
- Calendar matches: Black Friday (23 Nov 2018, z = 13.3; 29 Nov 2019, z = 6.4) and the COVID-19 spring of 2020
  (11 Apr 2020, z = 9.0).
- The largest spike, **28 Sep 2019 (z = 28.9)**, has no known explanation yet.

### Recommender (optional extension, `06*`)

MAP@12 on the last week of data (16–22 Sep 2020, 68,984 customers):

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Repeat purchases, last 4 weeks | **0.0263** | 0.054 |
| ALS, 4 weeks, rank 32, alpha 40 | 0.0178 | 0.043 |
| Popular items, last week | 0.0087 | 0.026 |

- The simple repeat-purchase baseline beats ALS by 48%: shoppers often buy an item again in another size or colour.
- ALS does better on customers it has seen (about 0.03) than on cold-start customers (about 0.01), so a hybrid is the
  next step.
- The final model `hm.ml.als_recommender@champion` serves 12 articles for 233,174 active customers
  (`hm.gold.recommendations`), with last week's top 12 as the cold-start fallback.

## Technical results

### Data quality (`02c_dq_checks`)

- 23 checks on Silver: every critical check passed, 0 rows quarantined, Silver = Bronze − quarantine row for row.
- One warning: 15,861 customers have no age (they get the `Unknown` age group). One info: 416 articles have no
  description.

### Performance

See [bronze_and_performance.md](bronze_and_performance.md) for the method and all numbers.

| Strategy | Effect on this data |
|---|---|
| Delta instead of CSV | 8.4× smaller (397 MB vs 3,326 MB), 8.7× faster full scan |
| explicit schema instead of `inferSchema` | 3.3× faster read, and `article_id` keeps its leading zero |
| broadcast join for `articles` | 2.2× faster than sort-merge (1.22 s vs 2.69 s) |
| partitioning `transactions` by month | month filter 25% faster, 17% more storage |
| Z-order by `customer_id` | no gain: the table is only ~300 MB in 4 files |
| `cache()` / materialized table | no gain over recomputing on serverless with Photon |
| AQE on/off | cannot be changed on serverless (always on) |

The main lesson: the biggest wins come from the storage format and from avoiding shuffles of the big table; layout
tuning and caching matter little at this data size on serverless compute.

### Platform notes

- Every notebook runs on serverless compute with environment version 6.
- Spark ML's `recommendForAllUsers` / `recommendForUserSubset` are blocked on serverless Unity Catalog
  (`UC_COMMAND_NOT_SUPPORTED`: Spark higher-order functions). The recommender ranks ALS factors with numpy instead
  (`recsys.als_recommend`), the same code the registered model uses.
