# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02b · Silver: typed and cleaned tables
# MAGIC
# MAGIC | Table | What happens |
# MAGIC |---|---|
# MAGIC | `hm.silver.articles` | types cast, technical columns dropped |
# MAGIC | `hm.silver.customers` | types cast, `FN`/`Active` null → 0, `fashion_news_frequency` unified, `club_member_status` null → `UNKNOWN`, `age_group` added |
# MAGIC | `hm.silver.transactions` | types cast, `year`/`month`/`week` added. **Duplicate rows are kept** (no quantity column: a repeated row is another unit) |
# MAGIC | `hm.silver.transactions_quarantine` | rows that fail a critical row-level rule, with the reason. Nothing is dropped silently |
# MAGIC | `hm.silver.sales_enriched` | transactions + articles + customers for analytics |
# MAGIC
# MAGIC Invariant: `silver.transactions` = `bronze.transactions_raw` − `silver.transactions_quarantine`.
# MAGIC
# MAGIC This is a heavy run (full write of 31.8M rows twice): announce it in the team chat.

# COMMAND ----------

from pyspark.sql import functions as F

BRONZE = "hm.bronze"
SILVER = "hm.silver"
TECH_COLS = ["_ingested_at", "_source_file"]

# Date range of the dataset; anything outside is a data error
DATE_MIN, DATE_MAX = "2018-09-20", "2020-09-22"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SILVER}")
spark.sql("CREATE SCHEMA IF NOT EXISTS hm.gold")


def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{SILVER}.{name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. silver.articles
# MAGIC `article_id` stays a STRING (leading zero). `try_cast` gives null instead of failing on a bad value.

# COMMAND ----------

INT_COLS = ["product_code", "product_type_no", "graphical_appearance_no", "colour_group_code",
            "perceived_colour_value_id", "perceived_colour_master_id", "department_no",
            "index_group_no", "section_no", "garment_group_no"]

articles = spark.table(f"{BRONZE}.articles_raw").drop(*TECH_COLS)
print("articles_raw columns:", articles.columns)

# cast only the numeric-code columns that exist in this copy of the data
missing = [c for c in INT_COLS if c not in articles.columns]
if missing:
    print("not in articles_raw, skipped:", missing)
for c in INT_COLS:
    if c in articles.columns:
        articles = articles.withColumn(c, F.expr(f"try_cast({c} AS INT)"))

save(articles, "articles")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. silver.customers
# MAGIC - `FN`, `Active`: `1.0` / null in the CSV → INT, null → 0.
# MAGIC - `fashion_news_frequency`: `NONE` / `None` / null → `NONE`; the rest is upper-cased (`REGULARLY`, `MONTHLY`).
# MAGIC - `club_member_status`: upper-cased, null → `UNKNOWN`.
# MAGIC - `age_group`: 16-24, 25-34, 35-44, 45-54, 55+; a missing or out-of-range (<16, >99) age gives `Unknown`.

# COMMAND ----------

age = F.col("age")

customers = (spark.table(f"{BRONZE}.customers_raw").drop(*TECH_COLS)
    .withColumn("age", F.expr("try_cast(age AS INT)"))
    .withColumn("FN", F.coalesce(F.expr("try_cast(try_cast(FN AS DOUBLE) AS INT)"), F.lit(0)))
    .withColumn("Active", F.coalesce(F.expr("try_cast(try_cast(Active AS DOUBLE) AS INT)"), F.lit(0)))
    .withColumn("club_member_status",
                F.coalesce(F.upper(F.trim("club_member_status")), F.lit("UNKNOWN")))
    .withColumn("fashion_news_frequency",
                F.coalesce(F.upper(F.trim("fashion_news_frequency")), F.lit("NONE")))
    .withColumn("age_group",
                F.when(age.isNull() | (age < 16) | (age > 99), "Unknown")
                 .when(age <= 24, "16-24")
                 .when(age <= 34, "25-34")
                 .when(age <= 44, "35-44")
                 .when(age <= 54, "45-54")
                 .otherwise("55+")))

save(customers, "customers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Row-level rules for transactions
# MAGIC A row that breaks any of these rules is **critical**: it goes to `transactions_quarantine` with the rule names in
# MAGIC `_dq_reason` (several rules are joined with `;`). A null makes a rule fail, so nulls are never passed through.
# MAGIC
# MAGIC The existence checks join with the *distinct* ids of `silver.articles` / `silver.customers`, so the join cannot
# MAGIC multiply transaction rows.

# COMMAND ----------

TX_COLS = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

article_ids = (spark.table(f"{SILVER}.articles").select("article_id").distinct()
               .withColumn("_article_ok", F.lit(True)))
customer_ids = (spark.table(f"{SILVER}.customers").select("customer_id").distinct()
                .withColumn("_customer_ok", F.lit(True)))

bronze_tx = spark.table(f"{BRONZE}.transactions_raw")

with_flags = (bronze_tx
              .join(F.broadcast(article_ids), "article_id", "left")
              .join(customer_ids, "customer_id", "left"))

RULES = {
    "null_customer_id": F.col("customer_id").isNull(),
    "null_article_id": F.col("article_id").isNull(),
    "date_invalid": ~F.coalesce(
        F.col("t_dat").between(F.lit(DATE_MIN).cast("date"), F.lit(DATE_MAX).cast("date")), F.lit(False)),
    "price_invalid": ~F.coalesce(F.col("price") > 0, F.lit(False)),
    "channel_invalid": ~F.coalesce(F.col("sales_channel_id").isin(1, 2), F.lit(False)),
    "article_not_in_articles": F.col("article_id").isNotNull() & F.col("_article_ok").isNull(),
    "customer_not_in_customers": F.col("customer_id").isNotNull() & F.col("_customer_ok").isNull(),
}

# concat_ws skips nulls, so the reason holds only the rules that fired; "" means a clean row
reason = F.concat_ws(";", *[F.when(cond, F.lit(name)) for name, cond in RULES.items()])
flagged = with_flags.withColumn("_dq_reason", reason)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write quarantine and silver.transactions

# COMMAND ----------

quarantine = (flagged.filter(F.col("_dq_reason") != "")
              .select(*TX_COLS, *TECH_COLS, "_dq_reason"))
save(quarantine, "transactions_quarantine")

transactions = (flagged.filter(F.col("_dq_reason") == "")
                .select(*TX_COLS)
                .withColumn("year", F.year("t_dat"))
                .withColumn("month", F.month("t_dat"))
                .withColumn("week", F.weekofyear("t_dat")))
save(transactions, "transactions")

# COMMAND ----------

bronze_n = spark.table(f"{BRONZE}.transactions_raw").count()
quarantine_n = spark.table(f"{SILVER}.transactions_quarantine").count()
silver_n = spark.table(f"{SILVER}.transactions").count()

print(f"bronze     {bronze_n:>12,}")
print(f"quarantine {quarantine_n:>12,}")
print(f"silver     {silver_n:>12,}")
assert silver_n == bronze_n - quarantine_n, "silver.transactions != bronze - quarantine"

display(spark.table(f"{SILVER}.transactions_quarantine")
        .groupBy("_dq_reason").count().orderBy(F.desc("count")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. silver.sales_enriched
# MAGIC transactions ⟕ articles ⟕ customers. Left joins keep every transaction (the existence rules above already guarantee a match).
# MAGIC `postal_code` and the long text columns are left out: analytics does not use them.

# COMMAND ----------

ARTICLE_COLS = ["product_code", "prod_name", "product_type_name", "product_group_name",
                "colour_group_name", "department_name", "index_name", "index_group_name",
                "section_name", "garment_group_name"]
CUSTOMER_COLS = ["age", "age_group", "club_member_status", "fashion_news_frequency", "FN", "Active"]

# keep only the columns that exist in silver.articles; product_group_name is required by 03_gold_customers
silver_article_cols = spark.table(f"{SILVER}.articles").columns
print("not in silver.articles, skipped:", [c for c in ARTICLE_COLS if c not in silver_article_cols])
ARTICLE_COLS = [c for c in ARTICLE_COLS if c in silver_article_cols]
assert "product_group_name" in ARTICLE_COLS, "silver.articles has no product_group_name"

sales_enriched = (spark.table(f"{SILVER}.transactions")
    .join(F.broadcast(spark.table(f"{SILVER}.articles").select("article_id", *ARTICLE_COLS)),
          "article_id", "left")
    .join(spark.table(f"{SILVER}.customers").select("customer_id", *CUSTOMER_COLS),
          "customer_id", "left")
    .select("t_dat", "year", "month", "week", "customer_id", "article_id", "price", "sales_channel_id",
            *ARTICLE_COLS, *CUSTOMER_COLS))

save(sales_enriched, "sales_enriched")

# COMMAND ----------

enriched_n = spark.table(f"{SILVER}.sales_enriched").count()
print(f"sales_enriched {enriched_n:,} rows (transactions: {silver_n:,})")
assert enriched_n == silver_n, "a join changed the row count: check for duplicate ids in articles / customers"

# COMMAND ----------

# MAGIC %md
# MAGIC Next: `02c_dq_checks` writes `hm.silver.dq_results` and stops the pipeline on a critical failure.
