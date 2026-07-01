# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Feature Engineering & the Feature Store
# MAGIC
# MAGIC **Goal:** turn cleaned silver rows into model-ready features, and register them in the
# MAGIC **Databricks Feature Store** (backed by a Unity Catalog table). The Feature Store's whole reason
# MAGIC to exist is to kill **training/serving skew** — the #1 silent production bug, where the features
# MAGIC you compute at training time differ subtly from what you compute at inference time. With a
# MAGIC feature table + lookup, the *same* transformation logic feeds both.
# MAGIC
# MAGIC **Concepts:** feature tables, primary keys, point-in-time correctness, one-hot / derived
# MAGIC features, and why you separate feature computation from model training.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build derived features
# MAGIC We add a stable primary key, one-hot the location, and derive interpretable ratios. Keep this
# MAGIC logic in ONE place so training and serving share it.

# COMMAND ----------

from pyspark.sql import functions as F

silver = spark.table(f"{CATALOG}.{SCHEMA}.sales_silver")

features = (
    silver
    .withColumn("house_id", F.md5(F.concat_ws("|",
        F.col("sale_date").cast("string"), "size_sqft", "bedrooms",
        "bathrooms", "age_years", "lot_size", "location")))
    .withColumn("rooms_total", F.col("bedrooms") + F.col("bathrooms"))
    .withColumn("size_per_room", F.col("size_sqft") / F.greatest(F.col("rooms_total"), F.lit(1)))
    .withColumn("is_urban", (F.col("location") == "urban").cast("int"))
    .withColumn("is_suburban", (F.col("location") == "suburban").cast("int"))
    .withColumn("is_rural", (F.col("location") == "rural").cast("int"))
    .withColumn("lot_to_size", F.col("lot_size") / F.col("size_sqft"))
    .select(
        "house_id", "sale_date", "sale_year",
        "size_sqft", "bedrooms", "bathrooms", "age_years", "lot_size",
        "rooms_total", "size_per_room", "lot_to_size",
        "is_urban", "is_suburban", "is_rural",
        "price",  # label kept alongside for convenience; feature lookups can exclude it
    )
    .dropDuplicates(["house_id"])
)

display(features.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register a Feature Store table
# MAGIC `FeatureEngineeringClient` writes a UC-governed feature table keyed by `house_id`. At serving
# MAGIC time we'll do a **feature lookup** by key instead of recomputing — same values, guaranteed.
# MAGIC
# MAGIC > If the Feature Engineering client isn't available on your runtime, the `except` branch simply
# MAGIC > writes a plain Delta table — the rest of the project still works.

# COMMAND ----------

feature_table = f"{CATALOG}.{SCHEMA}.house_features"

try:
    from databricks.feature_engineering import FeatureEngineeringClient

    fe = FeatureEngineeringClient()
    # Drop the label from the pure feature table; labels live with the training set.
    feat_only = features.drop("price")

    # create_table is idempotent-ish: guard so re-runs don't explode.
    existing = [t.name for t in spark.catalog.listTables(f"{CATALOG}.{SCHEMA}")]
    if "house_features" not in existing:
        fe.create_table(
            name=feature_table,
            primary_keys=["house_id"],
            timestamp_keys=["sale_date"],   # enables point-in-time lookups
            df=feat_only,
            description="Point-in-time housing features keyed by house_id.",
        )
    else:
        fe.write_table(name=feature_table, df=feat_only, mode="merge")
    print("Feature Store table ready:", feature_table)

except Exception as e:
    print("Feature Engineering client unavailable, falling back to Delta table.")
    print("Reason:", repr(e))
    (features.drop("price").write.format("delta").mode("overwrite")
        .option("overwriteSchema", "true").saveAsTable(feature_table))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Also persist a flat training table (features + label)
# MAGIC Convenient for the training notebook and for reproducibility. Real teams often keep both:
# MAGIC the feature table (for serving lookups) and a materialized training snapshot (for audit).

# COMMAND ----------

(
    features.write.format("delta").mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.training_set")
)
print("Wrote training_set:", spark.table(f"{CATALOG}.{SCHEMA}.training_set").count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - `house_features` — Feature Store table (point-in-time, keyed by `house_id`)
# MAGIC - `training_set` — flat features + `price` label for training/eval
# MAGIC
# MAGIC Next: **03_train_and_register** — MLflow experiment tracking + Unity Catalog Model Registry.
