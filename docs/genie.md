# Genie — H&M Sales and Products

## Setup

Create a Genie space called `H&M Sales and Products` in the shared workspace. Select an authorized SQL warehouse. Attach these eight Gold tables from `hm.gold`: `sales_overview`, `daily_sales`, `monthly_sales`, `channel_performance`, `monthly_channel_sales`, `product_performance`, `category_performance`, `product_seasonality`.

Add the following general instructions:

> Use only the attached Gold sales tables. Revenue is SUM(price) in scaled units, not currency. Items sold are the number of valid transaction rows; duplicate-looking rows may represent additional units. Unique customers are distinct purchasing customers at the stated grain. Never sum distinct customer counts across groups or dates. Use sales_overview for all-period exact purchasing customers. Average item price is revenue divided by units sold; do not average group averages without weights. Sales channel IDs are 1 and 2; do not infer online/store labels. Product refers to article_id, and product category refers to product_group_name. For all-time category revenue sum category_performance.revenue over months; for a particular month filter month_start. Dates are historical; do not use the current date as the dataset endpoint. Complete-month MoM growth comes from monthly_sales.mom_revenue_growth_pct. Do not infer orders, profit, returns, or exact distinct customers for arbitrary cross-grain filters from these aggregates. If data is insufficient, state the limitation. Use stable tie-breaking for top-N results.

Optionally add a few **separate** example SQL queries (not the held-out benchmark questions), e.g.:

- "Show the three cheapest articles on average that sold at least 100 units" → `SELECT article_id, avg_item_price FROM hm.gold.product_performance WHERE units_sold >= 100 ORDER BY avg_item_price, article_id LIMIT 3`
- "Compare September 2019 category sales" → `SELECT product_group_name, units_sold FROM hm.gold.category_performance WHERE month_start = DATE '2019-09-01' ORDER BY units_sold DESC, product_group_name`

## Evaluation

`bi/genie_benchmarks.json` contains 20 held-out questions with reference SQL. Add them to the Genie Benchmarks UI and run all. Do not add these same questions to examples before measuring the baseline. Verify reference SQL on the actual warehouse first. Compare returned values and rows (allow small floating-point rounding differences); ordering matters for rankings. Mark correct results `pass`, wrong results or failed execution `fail`, and unreviewed results `pending`. Document ambiguous outcomes in notes. Do not mark based only on SQL text equality.

Copy `bi/genie_results_template.csv` to a new file, record reviewed outcomes, and run:

```sh
python 04d_genie_evaluation.py bi/genie_results.csv
```

The script reports pass/fail/pending, accuracy among reviewed cases and review coverage. Preserve baseline and final results separately if instructions are tuned; report coverage alongside accuracy.
