# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Hyperparameter Tuning with Hyperopt + MLflow
# MAGIC
# MAGIC **Goal:** search the hyperparameter space intelligently (Bayesian, not brute grid), with every
# MAGIC trial logged as a child MLflow run so the whole sweep is one auditable experiment. Then register
# MAGIC the best trial as a new challenger.
# MAGIC
# MAGIC **Concepts:** search spaces, `fmin`/TPE, parallel trials on the cluster (`SparkTrials`), nested
# MAGIC MLflow runs, and why "tune, then compare to champion" is a loop you run forever — not once.

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
dbutils.widgets.text("max_evals", "24", "Tuning iterations")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
MAX_EVALS = int(dbutils.widgets.get("max_evals"))
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# COMMAND ----------

import mlflow
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Shared/{SCHEMA}_house_price_tuning")

# COMMAND ----------

import pandas as pd, numpy as np

df = spark.table(f"{CATALOG}.{SCHEMA}.training_set").toPandas().sort_values("sale_date")
FEATURES = ["size_sqft","bedrooms","bathrooms","age_years","lot_size",
            "rooms_total","size_per_room","lot_to_size","is_urban","is_suburban","is_rural"]
TARGET = "price"
cutoff = df["sale_date"].quantile(0.8)
train, valid = df[df["sale_date"] <= cutoff], df[df["sale_date"] > cutoff]
X_train, y_train = train[FEATURES], train[TARGET]
X_valid, y_valid = valid[FEATURES], valid[TARGET]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the search space and objective
# MAGIC Hyperopt minimizes a loss. Our loss is validation RMSE. Each trial logs its params + score as a
# MAGIC **nested run** under one parent run, so the MLflow UI shows the whole sweep as a tree you can
# MAGIC sort and plot.

# COMMAND ----------

from hyperopt import fmin, tpe, hp, STATUS_OK, Trials, space_eval
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

search_space = {
    "n_estimators": hp.quniform("n_estimators", 100, 600, 50),
    "max_depth": hp.quniform("max_depth", 2, 6, 1),
    "learning_rate": hp.loguniform("learning_rate", np.log(0.01), np.log(0.3)),
    "subsample": hp.uniform("subsample", 0.6, 1.0),
}

def objective(params):
    params = {**params,
              "n_estimators": int(params["n_estimators"]),
              "max_depth": int(params["max_depth"])}
    with mlflow.start_run(nested=True):
        model = GradientBoostingRegressor(random_state=42, **params)
        model.fit(X_train, y_train)
        rmse = float(np.sqrt(mean_squared_error(y_valid, model.predict(X_valid))))
        mlflow.log_params(params)
        mlflow.log_metric("val_rmse", rmse)
        return {"loss": rmse, "status": STATUS_OK}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the sweep
# MAGIC TPE (Tree-structured Parzen Estimator) is Bayesian — it learns from past trials instead of
# MAGIC blindly gridding. On a real cluster, swap `Trials()` for `SparkTrials(parallelism=8)` to fan the
# MAGIC trials across workers.

# COMMAND ----------

trials = Trials()
with mlflow.start_run(run_name="gbr_hyperopt_sweep") as parent:
    best = fmin(
        fn=objective,
        space=search_space,
        algo=tpe.suggest,
        max_evals=MAX_EVALS,
        trials=trials,
    )
    best_params = space_eval(search_space, best)
    best_params["n_estimators"] = int(best_params["n_estimators"])
    best_params["max_depth"] = int(best_params["max_depth"])
    best_rmse = min(t["result"]["loss"] for t in trials.trials)
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_metric("best_val_rmse", best_rmse)

print("Best params:", best_params)
print("Best val RMSE:", round(best_rmse))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Retrain on the best params, log with signature, register as challenger
# MAGIC The tuned model becomes a new **challenger** version. Notebook 05 will decide whether it earns
# MAGIC the champion alias.

# COMMAND ----------

from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

with mlflow.start_run(run_name="gbr_best_refit") as run:
    model = GradientBoostingRegressor(random_state=42, **best_params)
    model.fit(X_train, y_train)
    rmse = float(np.sqrt(mean_squared_error(y_valid, model.predict(X_valid))))
    sig = infer_signature(X_valid, model.predict(X_valid))
    mlflow.log_params(best_params)
    mlflow.log_metric("val_rmse", rmse)
    mlflow.sklearn.log_model(model, "model", signature=sig, input_example=X_valid.head(3))
    run_id = run.info.run_id

mv = mlflow.register_model(f"runs:/{run_id}/model", FQN)
client = MlflowClient()
client.set_registered_model_alias(FQN, "challenger", mv.version)
client.set_model_version_tag(FQN, mv.version, "algorithm", "gbr_tuned")
client.set_model_version_tag(FQN, mv.version, "val_rmse", f"{rmse:.0f}")
print(f"Registered tuned model as {FQN} v{mv.version} (@challenger)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - A tuning experiment with `MAX_EVALS` nested trials you can sort/plot
# MAGIC - A tuned model version aliased `@challenger`
# MAGIC
# MAGIC Next: **05_evaluate_and_promote** — champion vs challenger, gated promotion.
