# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Batch Inference (Scheduled Scoring)
# MAGIC
# MAGIC **Goal:** score a batch of houses with the current `@champion` and write predictions to a Delta
# MAGIC table. Batch scoring is the workhorse of most real ML systems — cheaper and simpler than
# MAGIC real-time, and it covers the majority of use cases (nightly scores, lead lists, risk tables).
# MAGIC
# MAGIC **Concepts:** loading a model by alias, Spark UDF for distributed scoring, writing a predictions
# MAGIC table with lineage columns (model version + scored_at) so you can always trace a prediction back
# MAGIC to the exact model that made it.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
mlflow.set_registry_uri("databricks-uc")

champ = MlflowClient().get_model_version_by_alias(FQN, "champion")
print(f"Scoring with {FQN} v{champ.version} (@champion)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the model as a Spark UDF and score distributed
# MAGIC `mlflow.pyfunc.spark_udf` gives you a vectorized UDF that runs the model across the cluster —
# MAGIC this is how you score millions of rows without pulling them to the driver.

# COMMAND ----------

from pyspark.sql import functions as F

FEATURES = ["size_sqft","bedrooms","bathrooms","age_years","lot_size",
            "rooms_total","size_per_room","lot_to_size","is_urban","is_suburban","is_rural"]

# In reality this would be *new, unscored* houses. We reuse the feature table for the demo.
to_score = spark.table(f"{CATALOG}.{SCHEMA}.training_set").select("house_id", *FEATURES)

predict_udf = mlflow.pyfunc.spark_udf(spark, f"models:/{FQN}@champion", result_type="double")

scored = (
    to_score
    .withColumn("predicted_price", predict_udf(F.struct(*FEATURES)))
    .withColumn("model_version", F.lit(str(champ.version)))
    .withColumn("scored_at", F.current_timestamp())
)

display(scored.select("house_id", "predicted_price", "model_version", "scored_at").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write predictions (append, with lineage)
# MAGIC Appending keeps a history of every scoring run. `model_version` + `scored_at` are the lineage
# MAGIC columns that make predictions auditable and let you compare model versions over time.

# COMMAND ----------

(
    scored.select("house_id", "predicted_price", "model_version", "scored_at")
    .write.format("delta").mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.predictions")
)
print("Appended predictions:",
      spark.table(f"{CATALOG}.{SCHEMA}.predictions").count(), "total rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - `predictions` — Delta table of scores tagged with model version and timestamp
# MAGIC
# MAGIC Schedule this notebook as a Databricks Job (daily/hourly) and it's a production batch pipeline.
# MAGIC Next: **07_realtime_serving** for low-latency online predictions.
