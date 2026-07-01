# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Evaluate & Promote (Champion vs Challenger)
# MAGIC
# MAGIC **Goal:** the governance gate. Load the current `@champion` and the newest `@challenger`, score
# MAGIC BOTH on a fresh, held-out evaluation slice, and promote the challenger to champion **only if it
# MAGIC wins by a meaningful margin**. This is the automated decision that lets you upgrade models safely
# MAGIC without a human eyeballing every metric.
# MAGIC
# MAGIC **Concepts:** champion/challenger, promotion gates & guardrails, avoiding "metric-chasing"
# MAGIC regressions, and keeping a full audit trail via tags.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
dbutils.widgets.text("min_improvement_pct", "1.0", "Min RMSE improvement % to promote")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
MIN_IMPROVEMENT = float(dbutils.widgets.get("min_improvement_pct"))
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# COMMAND ----------

import mlflow, numpy as np, pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluation set = the most recent sales
# MAGIC We evaluate on the newest data on purpose — that's the slice most sensitive to drift and the
# MAGIC best proxy for "how will this do on tomorrow's houses."

# COMMAND ----------

df = spark.table(f"{CATALOG}.{SCHEMA}.training_set").toPandas().sort_values("sale_date")
FEATURES = ["size_sqft","bedrooms","bathrooms","age_years","lot_size",
            "rooms_total","size_per_room","lot_to_size","is_urban","is_suburban","is_rural"]
TARGET = "price"
eval_df = df[df["sale_date"] > df["sale_date"].quantile(0.9)]
X_eval, y_eval = eval_df[FEATURES], eval_df[TARGET]
print("Eval rows:", len(eval_df))

# COMMAND ----------

def score(alias):
    """Load a model by alias and return its metrics on the eval set (or None if missing)."""
    try:
        mv = client.get_model_version_by_alias(FQN, alias)
    except Exception:
        return None, None
    model = mlflow.pyfunc.load_model(f"models:/{FQN}@{alias}")
    pred = model.predict(X_eval)
    metrics = {
        "version": mv.version,
        "rmse": float(np.sqrt(mean_squared_error(y_eval, pred))),
        "mae": float(mean_absolute_error(y_eval, pred)),
        "r2": float(r2_score(y_eval, pred)),
    }
    return mv, metrics

champ_mv, champ = score("champion")
chall_mv, chall = score("challenger")
print("Champion :", champ)
print("Challenger:", chall)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Promotion decision
# MAGIC Rules: (1) a challenger must exist; (2) if no champion, challenger wins by default; (3) otherwise
# MAGIC the challenger must reduce RMSE by at least `MIN_IMPROVEMENT`%. The margin prevents flapping on
# MAGIC noise. Everything is tagged for audit.

# COMMAND ----------

decision = "no_action"
if chall is None:
    print("No challenger to evaluate.")
elif champ is None:
    client.set_registered_model_alias(FQN, "champion", chall_mv.version)
    decision = "promoted_first_champion"
elif chall_mv.version == champ_mv.version:
    print("Challenger == champion; nothing to compare.")
else:
    improvement = (champ["rmse"] - chall["rmse"]) / champ["rmse"] * 100
    print(f"RMSE improvement: {improvement:.2f}%  (threshold {MIN_IMPROVEMENT}%)")
    if improvement >= MIN_IMPROVEMENT:
        # Keep the old champion recoverable, then move the alias.
        client.set_registered_model_alias(FQN, "previous_champion", champ_mv.version)
        client.set_registered_model_alias(FQN, "champion", chall_mv.version)
        client.set_model_version_tag(FQN, chall_mv.version, "promoted_reason",
                                     f"beat champion by {improvement:.2f}% RMSE")
        decision = "promoted_challenger"
    else:
        client.set_model_version_tag(FQN, chall_mv.version, "rejected_reason",
                                     f"only {improvement:.2f}% < {MIN_IMPROVEMENT}%")
        decision = "rejected_challenger"

print("DECISION:", decision)
dbutils.jobs.taskValues.set(key="promotion_decision", value=decision)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - `@champion` now points at the best model on recent data
# MAGIC - `@previous_champion` preserved for instant rollback
# MAGIC - Version tags record *why* each promotion/rejection happened
# MAGIC
# MAGIC The `promotion_decision` task value lets a Databricks Workflow branch (e.g. only redeploy the
# MAGIC serving endpoint when a promotion actually happened). Next: **06_batch_inference** and
# MAGIC **07_realtime_serving**.
