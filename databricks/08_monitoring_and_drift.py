# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Monitoring, Drift Detection & Retraining Triggers
# MAGIC
# MAGIC **Goal:** the part that makes it "operationalized." A model in production silently rots as the
# MAGIC world changes (remember the 8%/yr price appreciation we baked in). This notebook (1) measures
# MAGIC **data drift** on incoming features, (2) measures **performance/accuracy drift** once labels
# MAGIC arrive, and (3) **emits a signal** that a Workflow uses to auto-trigger retraining.
# MAGIC
# MAGIC **Concepts:** baseline vs current window, PSI (Population Stability Index) for feature drift,
# MAGIC rolling error metrics for concept drift, alert thresholds, and closing the loop back to training.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
dbutils.widgets.text("psi_threshold", "0.2", "PSI alert threshold")
dbutils.widgets.text("rmse_degrade_pct", "15", "Max acceptable RMSE degradation %")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
PSI_THRESHOLD = float(dbutils.widgets.get("psi_threshold"))
RMSE_DEGRADE_PCT = float(dbutils.widgets.get("rmse_degrade_pct"))
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Option A (recommended in prod): Databricks Lakehouse Monitoring
# MAGIC For a real system you'd attach a **monitor** to the predictions/inference table and let
# MAGIC Databricks compute drift + quality metrics on a schedule, with a dashboard and alerts. Sketch:
# MAGIC
# MAGIC ```python
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInferenceLogProblemType
# MAGIC w = WorkspaceClient()
# MAGIC w.quality_monitors.create(
# MAGIC     table_name=f"{CATALOG}.{SCHEMA}.predictions",
# MAGIC     inference_log=MonitorInferenceLog(
# MAGIC         timestamp_col="scored_at",
# MAGIC         model_id_col="model_version",
# MAGIC         prediction_col="predicted_price",
# MAGIC         label_col="price",                # once actuals arrive
# MAGIC         problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_REGRESSION,
# MAGIC         granularities=["1 day"],
# MAGIC     ),
# MAGIC     output_schema_name=f"{CATALOG}.{SCHEMA}",
# MAGIC     assets_dir=f"/Workspace/Shared/monitoring/{MODEL_NAME}",
# MAGIC )
# MAGIC ```
# MAGIC
# MAGIC Below we implement **Option B**: a transparent, from-scratch drift check so you can *see* the
# MAGIC math. Same idea, no managed dependency.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature drift via PSI (Population Stability Index)
# MAGIC PSI compares the distribution of a feature in a **baseline** window (what the model trained on)
# MAGIC vs a **current** window (recent data). Rule of thumb: `<0.1` stable, `0.1–0.2` moderate shift,
# MAGIC `>0.2` significant drift → investigate/retrain.

# COMMAND ----------

import numpy as np, pandas as pd

df = spark.table(f"{CATALOG}.{SCHEMA}.training_set").toPandas().sort_values("sale_date")
# Baseline = oldest 60%, Current = newest 20% (simulating "recent production traffic").
baseline = df[df["sale_date"] <= df["sale_date"].quantile(0.6)]
current = df[df["sale_date"] > df["sale_date"].quantile(0.8)]

def psi(expected, actual, bins=10):
    """PSI between two 1-D distributions using quantile bins from the baseline."""
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    e_counts, _ = np.histogram(expected, bins=quantiles)
    a_counts, _ = np.histogram(actual, bins=quantiles)
    e_pct = np.clip(e_counts / e_counts.sum(), 1e-6, None)
    a_pct = np.clip(a_counts / a_counts.sum(), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

FEATURES = ["size_sqft","bedrooms","bathrooms","age_years","lot_size",
            "rooms_total","size_per_room","lot_to_size"]
psi_rows = [{"feature": f, "psi": round(psi(baseline[f], current[f]), 4)} for f in FEATURES]
# Drift in the *target* is often the loudest signal (our price inflation lives here).
psi_rows.append({"feature": "price(target)", "psi": round(psi(baseline["price"], current["price"]), 4)})
psi_df = pd.DataFrame(psi_rows).sort_values("psi", ascending=False)
display(psi_df)

feature_drift = bool((psi_df["psi"] > PSI_THRESHOLD).any())
print("Feature/target drift detected:", feature_drift)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance drift: is the champion's error growing on recent data?
# MAGIC Data drift is a leading indicator; **accuracy drift is the thing you actually care about.** We
# MAGIC compare the champion's RMSE on an "early" window vs the "recent" window. A big jump means the
# MAGIC model no longer fits reality.

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_squared_error
mlflow.set_registry_uri("databricks-uc")

model = mlflow.pyfunc.load_model(f"models:/{FQN}@champion")
MODEL_FEATURES = ["size_sqft","bedrooms","bathrooms","age_years","lot_size",
                  "rooms_total","size_per_room","lot_to_size","is_urban","is_suburban","is_rural"]

def rmse_on(window):
    pred = model.predict(window[MODEL_FEATURES])
    return float(np.sqrt(mean_squared_error(window["price"], pred)))

early = df[df["sale_date"] <= df["sale_date"].quantile(0.6)]
rmse_early = rmse_on(early)
rmse_recent = rmse_on(current)
degradation = (rmse_recent - rmse_early) / rmse_early * 100
print(f"RMSE early={rmse_early:.0f}  recent={rmse_recent:.0f}  degradation={degradation:.1f}%")

perf_drift = degradation > RMSE_DEGRADE_PCT
print("Performance drift detected:", perf_drift)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log metrics + decide whether to trigger retraining
# MAGIC We persist the monitoring metrics to a Delta table (so you can chart drift over time) and set a
# MAGIC task value. A Databricks Workflow reads `retrain_needed` and, if true, kicks the training +
# MAGIC tuning + promotion notebooks — the loop closes automatically.

# COMMAND ----------

from pyspark.sql import functions as F

retrain_needed = bool(feature_drift or perf_drift)

metrics_row = spark.createDataFrame([{
    "checked_at": None,  # filled by current_timestamp below
    "max_psi": float(psi_df["psi"].max()),
    "target_psi": float(psi_df.loc[psi_df.feature == "price(target)", "psi"].iloc[0]),
    "rmse_early": rmse_early,
    "rmse_recent": rmse_recent,
    "rmse_degradation_pct": degradation,
    "feature_drift": feature_drift,
    "perf_drift": perf_drift,
    "retrain_needed": retrain_needed,
}]).withColumn("checked_at", F.current_timestamp())

(metrics_row.write.format("delta").mode("append").option("mergeSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.monitoring_metrics"))

print("=" * 50)
print("RETRAIN NEEDED:", retrain_needed)
print("=" * 50)
dbutils.jobs.taskValues.set(key="retrain_needed", value=retrain_needed)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - `monitoring_metrics` — a growing Delta table of drift/accuracy over time (chart it!)
# MAGIC - `retrain_needed` task value that a Workflow branches on
# MAGIC
# MAGIC **The full loop:** 08 detects drift → triggers 03/04 (retrain + tune) → 05 gates promotion →
# MAGIC 07 endpoint auto-serves the new `@champion`. That's operationalized ML.
