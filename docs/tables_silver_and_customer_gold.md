# Silver, data quality and customer Gold (owner: B)

Prices in the dataset are scaled, they are **not** euros. `article_id` is always a STRING (leading zero, e.g. `0108775015`).

Run order: `02a_profile_bronze` → `02b_silver` → `02c_dq_checks` → `03_gold_customers`.
`02b` and `02a` are heavy runs: announce them in the team chat first.

## Data quality checks

Critical = the pipeline stops (`02c_dq_checks` raises an error). Warning = reported only. Info = a fact, never fails.

| Table | Check | Severity |
|---|---|---|
| transactions | no null in `t_dat`, `customer_id`, `article_id` | critical |
| transactions | `price` > 0 | critical |
| transactions | `t_dat` in 2018-09-20 … 2020-09-22 | critical |
| transactions | `sales_channel_id` in {1, 2} | critical |
| transactions | every `article_id` exists in articles | critical |
| transactions | every `customer_id` exists in customers | critical |
| transactions | rows = Bronze − quarantine; `sales_enriched` rows = transactions rows | critical |
| transactions | rows moved to quarantine | warning |
| customers | `customer_id` unique and not null | critical |
| customers | `FN`, `Active` not null (null → 0) | critical |
| customers | `fashion_news_frequency` is one of NONE / REGULARLY / MONTHLY | critical |
| customers | `club_member_status` not null (null → UNKNOWN) | critical |
| customers | `age` in 16–99 | warning |
| customers | `age` not null | warning |
| articles | `article_id` unique, not null, starts with `0` | critical |
| articles | `detail_desc` null | info (allowed) |

A transaction that breaks a critical row-level rule is moved to `silver.transactions_quarantine` (with the reason), never deleted silently.
Repeated identical transactions are **kept**: there is no quantity column, so a repeated row is another purchased unit.

## hm.silver

### articles
All columns of `bronze.articles_raw` except `_ingested_at`, `_source_file`.

| Column | Type | Note |
|---|---|---|
| article_id | STRING | unique, leading zero kept |
| product_code, product_type_no, graphical_appearance_no, colour_group_code, perceived_colour_value_id, perceived_colour_master_id, department_no, index_group_no, section_no, garment_group_no | INT | numeric codes |
| prod_name, product_type_name, product_group_name, graphical_appearance_name, colour_group_name, perceived_colour_value_name, perceived_colour_master_name, department_name, index_code, index_name, index_group_name, section_name, garment_group_name | STRING | |
| detail_desc | STRING | null allowed |

### customers
| Column | Type | Note |
|---|---|---|
| customer_id | STRING | unique |
| FN | INT | 1 / 0 (null → 0) |
| Active | INT | 1 / 0 (null → 0) |
| club_member_status | STRING | ACTIVE, PRE-CREATE, LEFT CLUB, UNKNOWN (null → UNKNOWN) |
| fashion_news_frequency | STRING | NONE, REGULARLY, MONTHLY (`NONE` / `None` / null → `NONE`) |
| age | INT | may be null |
| postal_code | STRING | hashed |
| age_group | STRING | 16-24, 25-34, 35-44, 45-54, 55+, Unknown (age null or outside 16–99) |

### transactions
| Column | Type | Note |
|---|---|---|
| t_dat | DATE | purchase date |
| customer_id | STRING | |
| article_id | STRING | |
| price | DOUBLE | scaled, not euros |
| sales_channel_id | INT | 1 or 2 |
| year, month | INT | from `t_dat` |
| week | INT | ISO week of year (`weekofyear`) |

### transactions_quarantine
Columns `t_dat`, `customer_id`, `article_id`, `price`, `sales_channel_id`, `_ingested_at`, `_source_file` as in Bronze, plus `_dq_reason` STRING: the failed rules joined with `;`
(`null_customer_id`, `null_article_id`, `date_invalid`, `price_invalid`, `channel_invalid`, `article_not_in_articles`, `customer_not_in_customers`).

### sales_enriched
One row per transaction: all columns of `transactions`, plus

- from articles: `product_code`, `prod_name`, `product_type_name`, `product_group_name`, `colour_group_name`, `department_name`, `index_name`, `index_group_name`, `section_name`, `garment_group_name`;
- from customers: `age`, `age_group`, `club_member_status`, `fashion_news_frequency`, `FN`, `Active`.

### dq_results
One row per check per run (history is kept).

| Column | Type | Note |
|---|---|---|
| run_id | STRING | `yyyyMMdd_HHmmss` of the run |
| checked_at | TIMESTAMP | |
| table_name | STRING | |
| check_name | STRING | |
| severity | STRING | critical / warning / info |
| total_rows | BIGINT | rows checked |
| bad_rows | BIGINT | rows that violate the check |
| status | STRING | PASSED / FAILED (critical) / WARNING / INFO |

### bronze_profile
Output of `02a_profile_bronze`: `table_name`, `column_name`, `total_rows`, `null_count`, `distinct_count`, `min_value`, `max_value`, `profiled_at`.

## hm.gold (customer side)

### daily_anomalies
Grain: one row per calendar day (days without sales are included with zeros).

| Column | Type | Note |
|---|---|---|
| t_dat | DATE | |
| revenue, n_transactions | DOUBLE, BIGINT | daily totals |
| revenue_ma28, revenue_std28, n_ma28, n_std28 | DOUBLE | mean and std of the **previous** 28 days (null for the first 14 days) |
| revenue_z, n_z | DOUBLE | `(x − mean) / std` |
| is_anomaly | BOOLEAN | `|z| > 3` for revenue or transactions |
| direction | STRING | spike / drop (null if not an anomaly) |
| severity | STRING | major (`|z| ≥ 5`) / minor (null if not an anomaly) |
| explanation | STRING | calendar hypothesis; `needs manual explanation` if no known event. Verify before presenting |

### customer_rfm
Grain: one row per customer with at least one transaction. Reference date = last day of the data.

| Column | Type | Note |
|---|---|---|
| customer_id | STRING | |
| first_purchase_date, last_purchase_date | DATE | |
| recency_days | INT | days from the last purchase to the end of the data |
| days_since_first | INT | days from the first purchase to the end of the data |
| frequency | BIGINT | number of distinct days with purchases |
| n_items | BIGINT | number of purchased units (transaction rows) |
| monetary | DOUBLE | sum of `price` |
| r_score, f_score, m_score | INT | 1–5 by `ntile(5)`, 5 is best; ties broken by `monetary`, then `customer_id` |
| rfm_score | STRING | concatenation, e.g. `535` |
| segment | STRING | rule-based, see below |

Segment rules (first match wins): **New** first purchase ≤ 28 days before the end; **Champions** R ≥ 4 and F ≥ 4; **Loyal** R ≥ 3 and F ≥ 3; **At risk** R ≤ 2 and F ≥ 3; **Lost** R ≤ 2 and F ≤ 2; otherwise **Promising**.

### customer_segments
Grain: one row per segment: `segment`, `customers`, `share_of_customers`, `revenue`, `share_of_revenue`, `avg_recency_days`, `avg_frequency`, `avg_monetary`.

### repeat_purchase
| Column | Type | Note |
|---|---|---|
| scope | STRING | `overall` or `product_group` |
| product_group_name | STRING | `ALL` for the overall row |
| customers | BIGINT | overall: customers with a purchase. Product group: customers whose first purchase of the group is at least 30 days before the end of the data |
| repeat_customers | BIGINT | overall: purchase days ≥ 2. Product group: bought the same group again on a later day within 30 days of their first purchase of it |
| repeat_rate | DOUBLE | `repeat_customers / customers` |
