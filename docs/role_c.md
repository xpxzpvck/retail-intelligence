# Role C — Analytics Engineer / BI

## Execution order

1. On the shared Databricks workspace, confirm `02b_silver.py` and `02c_dq_checks.py` have successfully run against the same source snapshot.
2. Run `04a_gold_sales.py` and then `04b_gold_products.py` as Databricks Python notebooks. They overwrite only their own Gold tables. Do not run concurrently with Silver refreshes. Check the printed reconciliation assertions.
3. Import and run `04c_sql_analytics.sql` as a SQL notebook. The queries can also be run individually in SQL Editor.
4. Import `bi/retail_sales.lvdash.json` in the AI/BI Dashboards UI; select a SQL warehouse with access to `hm.gold`. Refresh and inspect all widgets before publishing. The overview KPIs cover the entire dataset.
5. Follow `docs/genie.md` to configure and benchmark the Genie space.

## Data contract

Source: `hm.silver.sales_enriched` from `02b_silver.py`. Required columns are `t_dat`, `customer_id`, `article_id`, `price`, `sales_channel_id`, `product_group_name`. Optional `prod_name` and `product_type_name` become NULL in Gold if absent.

| Gold table | Grain | Contents |
|---|---|---|
| sales_overview | Entire dataset | Exact purchasing customers, units, scaled revenue, mean item price, channel 2 revenue, dates |
| daily_sales | Observed purchase date | Units, revenue, unique customers, average item price |
| monthly_sales | Observed calendar month | Same metrics, boundary flag and comparable MoM growth |
| channel_performance | Channel ID | Full-period channel metrics |
| monthly_channel_sales | Month and channel ID | Channel metrics by month |
| product_performance | Article ID | Full-period article metrics and optional product labels |
| category_performance | Month and product group | Product group metrics by month |
| product_seasonality | Month and product group | Monthly units and revenue, share of total monthly units, boundary flag |

`units_sold` counts valid transaction rows; identical rows are retained as in Silver. Revenue is the sum of scaled prices, not currency. Average item price is the weighted mean of transaction prices, not average order value. No order ID is available. Unique customers are non-additive across periods, products and channels; use the overview for exact all-period distinct customers. Do not average already-averaged prices without weighting by units. Channel IDs 1 and 2 are used without assigning business labels because the upstream repository does not establish their meanings. `Unknown` groups represent missing group metadata. Product labels use MAX within article ID; this relies on the Silver dimension contract. Only sold products are included.

The date boundary flag indicates calendar months entirely within the observed dataset's global min/max dates, not proof of complete data capture. The first and last months may be partial. MoM growth is NULL unless both adjacent months are within those boundaries and prior revenue is positive. Months with no observed purchases are not materialized; no growth is computed across gaps. Category seasonality here is descriptive monthly mix, not a forecast or a statistical seasonality test.

## Validation

Each roll-up notebook checks exact unit reconciliation, revenue reconciliation (floating-point tolerance), and unique grain. Run against the same Silver snapshot.

Local portable smoke tests (Python standard library only):

```sh
python -m unittest discover -s tests -v
python 04d_genie_evaluation.py bi/genie_results_template.csv
```

Tests execute the Gold SELECT logic using SQLite with adapted catalog names and date functions, and validate all 20 benchmark queries and dashboard dataset projections on a seven-row synthetic fixture. They do not validate Spark SQL runtime, Delta writes, dashboard import schema or real H&M results. Genie scores are pending until reviewed in the workspace.

## Deployment prerequisites

Databricks notebook compute, permissions to read Silver and create/overwrite Gold tables, SQL warehouse access, and AI/BI/Genie availability.

References: [Databricks dashboard import/export](https://docs.databricks.com/aws/en/dashboards/automate/import-export), [Genie instructions](https://docs.databricks.com/gcp/en/genie/add-instructions), [Genie benchmarks](https://www.databricks.com/blog/building-confidence-your-genie-space-benchmarks-and-ask-review).
