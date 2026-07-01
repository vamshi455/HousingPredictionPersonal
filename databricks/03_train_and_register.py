# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Train, Track (MLflow) & Register to Unity Catalog
# MAGIC
# MAGIC **Goal:** train a model, log *everything* to an **MLflow experiment** (params, metrics, the model
# MAGIC artifact, a signature, and an input example), then register the best run into the **Unity Catalog
# MAGIC Model Registry**. This is the heart of reproducibility: every model that ever exists is tied to
# MAGIC the exact code, data snapshot, and metrics that produced it.
# MAGIC
# MAGIC **Concepts:** experiments vs runs, autologging, model signature, the model registry, model
# MAGIC versions, and aliases (`@champion` / `@challenger`) — the modern replacement for stage names.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"   # fully-qualified UC model name

# COMMAND ----------

import mlflow

# Tell MLflow to use the Unity Catalog registry (not the legacy workspace registry).
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Shared/{SCHEMA}_house_price")
print("Registering as:", FQN)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load data and split by TIME, not randomly
# MAGIC A classic production mistake is a random train/test split on time-series-ish data — it leaks the
# MAGIC future into the past. We split chronologically: train on older sales, validate on the newest.
# MAGIC This is also what makes drift show up honestly.

# COMMAND ----------

import pandas as pd

df = spark.table(f"{CATALOG}.{SCHEMA}.training_set").toPandas()
df = df.sort_values("sale_date")

FEATURES = [
    "size_sqft", "bedrooms", "bathrooms", "age_years", "lot_size",
    "rooms_total", "size_per_room", "lot_to_size",
    "is_urban", "is_suburban", "is_rural",
]
TARGET = "price"

cutoff = df["sale_date"].quantile(0.8)
train = df[df["sale_date"] <= cutoff]
valid = df[df["sale_date"] > cutoff]

X_train, y_train = train[FEATURES], train[TARGET]
X_valid, y_valid = valid[FEATURES], valid[TARGET]
print(f"train={len(X_train)}  valid={len(X_valid)}  cutoff={cutoff.date()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train two candidate models and log both as MLflow runs
# MAGIC We deliberately train a simple baseline (LinearRegression) and a stronger model
# MAGIC (GradientBoosting). Logging both lets us *compare runs* in the MLflow UI and pick a winner on
# MAGIC held-out metrics — the everyday reality of model selection.

# COMMAND ----------

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models.signature import infer_signature

def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": r2_score(y, pred),
    }

candidates = {
    "linreg": LinearRegression(),
    "gbr": GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
    ),
}

results = {}
for name, model in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_valid, y_valid)

        mlflow.log_param("model_type", name)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_valid, model.predict(X_valid))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_valid.head(3),
        )
        results[name] = {"run_id": run.info.run_id, **metrics}
        print(f"{name}: {metrics}")

pd.DataFrame(results).T

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pick the winner and register it to Unity Catalog
# MAGIC Lower RMSE wins. We register that run's model as a **new version** of `house_price_model`.
# MAGIC Registration is what makes a model *deployable* — serving and batch jobs reference the registry,
# MAGIC never a random notebook path.

# COMMAND ----------

best_name = min(results, key=lambda k: results[k]["rmse"])
best = results[best_name]
print(f"Winner: {best_name}  RMSE={best['rmse']:.0f}  R2={best['r2']:.3f}")

model_uri = f"runs:/{best['run_id']}/model"
mv = mlflow.register_model(model_uri=model_uri, name=FQN)
print(f"Registered {FQN} version {mv.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tag the version and set the `challenger` alias
# MAGIC New versions come in as **challengers**. They must beat the current **champion** (in notebook 05)
# MAGIC before we promote them. Aliases are movable pointers — deployment references `@champion`, so
# MAGIC promoting a model is just moving the alias, with zero code change downstream.

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()
client.set_registered_model_alias(name=FQN, alias="challenger", version=mv.version)
client.set_model_version_tag(FQN, mv.version, "algorithm", best_name)
client.set_model_version_tag(FQN, mv.version, "val_rmse", f"{best['rmse']:.0f}")
client.set_model_version_tag(FQN, mv.version, "val_r2", f"{best['r2']:.3f}")

# If there is no champion yet (first ever run), promote this one so downstream has something to serve.
try:
    client.get_model_version_by_alias(FQN, "champion")
    print("Champion already exists; new model set as challenger.")
except Exception:
    client.set_registered_model_alias(FQN, "champion", mv.version)
    print("No champion existed — promoted this version to champion.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - An MLflow experiment with 2 comparable runs
# MAGIC - A registered UC model `house_price_model` with a new version, tagged and aliased `@challenger`
# MAGIC   (and `@champion` on first run)
# MAGIC
# MAGIC Next: **04_hyperparameter_tuning** — sweep the model space with Hyperopt + MLflow, then
# MAGIC **05_evaluate_and_promote** decides champion vs challenger.
