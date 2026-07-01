# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Generate Synthetic Historical Housing Data
# MAGIC
# MAGIC **Goal of this notebook:** create realistic, *time-stamped* historical data and land it in a
# MAGIC governed Delta table in Unity Catalog. In production you almost never train on a static CSV —
# MAGIC you train on a table that grows over time, has data-quality issues, and drifts. We simulate all
# MAGIC of that here so the rest of the lifecycle (training, monitoring, retraining) has something real
# MAGIC to chew on.
# MAGIC
# MAGIC **Concepts you'll touch:** Unity Catalog (catalog/schema/table), Delta Lake, medallion
# MAGIC architecture (bronze → silver), partitioning by date, and deliberately injected drift/noise.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parameters (widgets)
# MAGIC Widgets let the same notebook run in dev/staging/prod against different catalogs. A Databricks
# MAGIC Job passes these in, so nothing is hard-coded.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("n_rows", "50000", "Rows to generate")
dbutils.widgets.text("start_date", "2021-01-01", "History start date")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
N_ROWS = int(dbutils.widgets.get("n_rows"))
START_DATE = dbutils.widgets.get("start_date")

print(f"Target: {CATALOG}.{SCHEMA}  |  rows={N_ROWS}  |  from {START_DATE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create catalog + schema if they don't exist
# MAGIC Unity Catalog is the governance layer: `catalog.schema.table` is the three-level namespace.
# MAGIC Everything downstream (models, feature tables, monitors) is registered under this namespace.

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate the data with a realistic, *drifting* price process
# MAGIC The "true" model is multi-feature (size, bedrooms, bathrooms, age, location, lot size) plus
# MAGIC **year-over-year price inflation**. That inflation is the key: it means a model trained on
# MAGIC 2021 data slowly goes stale, which is what forces retraining later. This is the whole point.

# COMMAND ----------

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

start = pd.Timestamp(START_DATE)
# Spread sales across ~3 years of history.
days_span = 3 * 365
sale_offsets = rng.integers(0, days_span, size=N_ROWS)
sale_dates = start + pd.to_timedelta(sale_offsets, unit="D")
sale_year = sale_dates.year

# Raw features
size_sqft = rng.normal(1900, 650, N_ROWS).clip(500, 6000)
bedrooms = rng.integers(1, 6, N_ROWS)
bathrooms = rng.integers(1, 5, N_ROWS)
age_years = rng.integers(0, 80, N_ROWS)
lot_size = rng.normal(7000, 2500, N_ROWS).clip(1000, 30000)
location = rng.choice(["urban", "suburban", "rural"], N_ROWS, p=[0.35, 0.45, 0.20])
loc_premium = np.select(
    [location == "urban", location == "suburban", location == "rural"],
    [1.35, 1.10, 0.85],
)

# "True" pricing function (the real world we're trying to learn).
base = (
    160 * size_sqft
    + 15000 * bedrooms
    + 22000 * bathrooms
    - 900 * age_years
    + 4 * lot_size
    + 40000
)
# Year-over-year appreciation: ~8% compounding from the start year. THIS creates drift.
years_since_start = sale_year - start.year
appreciation = (1.08 ** years_since_start)
price = base * loc_premium * appreciation

# Heteroskedastic noise + a few outliers, like real transactions.
noise = rng.normal(0, 0.06 * price)
price = price + noise
outlier_idx = rng.choice(N_ROWS, size=int(0.01 * N_ROWS), replace=False)
price[outlier_idx] *= rng.uniform(1.4, 2.2, size=outlier_idx.size)
price = price.clip(50000, None)

pdf = pd.DataFrame(
    {
        "sale_date": sale_dates,
        "size_sqft": size_sqft.round(0),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "lot_size": lot_size.round(0),
        "location": location,
        "price": price.round(0),
    }
)

# Inject realistic data-quality issues: ~1.5% missing size, a handful of dup rows.
missing_idx = rng.choice(N_ROWS, size=int(0.015 * N_ROWS), replace=False)
pdf.loc[missing_idx, "size_sqft"] = np.nan

display(pdf.head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: land the raw data as a Delta table
# MAGIC Bronze = raw, append-only, "as received." We keep the messiness (nulls, outliers) here on
# MAGIC purpose. Cleaning happens in silver so we never lose the original signal.

# COMMAND ----------

sdf = spark.createDataFrame(pdf)

(
    sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.sales_bronze")
)

print("Wrote bronze:", spark.table(f"{CATALOG}.{SCHEMA}.sales_bronze").count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: cleaned, typed, deduplicated
# MAGIC Silver is the trustworthy training source. We impute missing size with the median, drop
# MAGIC exact duplicates, and enforce sane bounds. Downstream training reads *only* silver.

# COMMAND ----------

from pyspark.sql import functions as F, Window

bronze = spark.table(f"{CATALOG}.{SCHEMA}.sales_bronze")

median_size = bronze.approxQuantile("size_sqft", [0.5], 0.01)[0]

silver = (
    bronze
    .withColumn("size_sqft", F.coalesce("size_sqft", F.lit(median_size)))
    .dropDuplicates()
    .filter((F.col("price") > 0) & (F.col("size_sqft") > 0))
    .withColumn("sale_year", F.year("sale_date"))
    .withColumn("sale_month", F.date_format("sale_date", "yyyy-MM"))
)

(
    silver.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("sale_year")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.sales_silver")
)

print("Wrote silver:", spark.table(f"{CATALOG}.{SCHEMA}.sales_silver").count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity check: does price actually drift over time?
# MAGIC If this trend is real, a stale model will lose accuracy and our monitoring will catch it later.

# COMMAND ----------

trend = spark.sql(f"""
  SELECT sale_year,
         count(*)              AS n_sales,
         round(avg(price), 0)  AS avg_price,
         round(avg(size_sqft),0) AS avg_size
  FROM {CATALOG}.{SCHEMA}.sales_silver
  GROUP BY sale_year
  ORDER BY sale_year
""")
display(trend)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output of this notebook
# MAGIC - `sales_bronze` — raw, messy history
# MAGIC - `sales_silver` — cleaned training source, partitioned by year, with visible price drift
# MAGIC
# MAGIC Next: **02_feature_engineering** turns silver into modeling features (and shows the Feature Store).
