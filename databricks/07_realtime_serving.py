# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Real-Time Model Serving (REST Endpoint)
# MAGIC
# MAGIC **Goal:** stand up a **Databricks Model Serving** endpoint that serves the `@champion` over HTTPS
# MAGIC with autoscaling, then call it. This is how apps get sub-second predictions. Because the endpoint
# MAGIC targets the `@champion` **alias**, promoting a new model (notebook 05) can auto-update what the
# MAGIC endpoint serves — deployment decouples from model selection.
# MAGIC
# MAGIC **Concepts:** serving endpoints, scale-to-zero, alias-based deployment, request/response schema,
# MAGIC and inference tables (auto-logging every request for monitoring).

# COMMAND ----------

dbutils.widgets.text("catalog", "ml_dev", "Unity Catalog")
dbutils.widgets.text("schema", "housing", "Schema")
dbutils.widgets.text("model_name", "house_price_model", "Registered model")
dbutils.widgets.text("endpoint_name", "house-price-endpoint", "Serving endpoint")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_NAME = dbutils.widgets.get("model_name")
ENDPOINT = dbutils.widgets.get("endpoint_name")
FQN = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
mlflow.set_registry_uri("databricks-uc")
champ = MlflowClient().get_model_version_by_alias(FQN, "champion")
print(f"Deploying {FQN} v{champ.version} to endpoint '{ENDPOINT}'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or update the serving endpoint
# MAGIC We use the Python SDK. `scale_to_zero_enabled=True` means you pay nothing when idle (cold start
# MAGIC on first request) — ideal for dev. Set `workload_size` up and scale-to-zero off for prod traffic.
# MAGIC `auto_capture_config` turns on the **inference table** that logs every request/response into
# MAGIC Delta — that table is the fuel for drift monitoring in notebook 08.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput, ServedEntityInput, AutoCaptureConfigInput,
)

w = WorkspaceClient()

served = ServedEntityInput(
    entity_name=FQN,
    entity_version=champ.version,
    workload_size="Small",
    scale_to_zero_enabled=True,
)
auto_capture = AutoCaptureConfigInput(
    catalog_name=CATALOG,
    schema_name=SCHEMA,
    table_name_prefix="serving_inference",
    enabled=True,
)
config = EndpointCoreConfigInput(
    served_entities=[served],
    auto_capture_config=auto_capture,
)

existing = [e.name for e in w.serving_endpoints.list()]
if ENDPOINT in existing:
    print("Updating existing endpoint config...")
    w.serving_endpoints.update_config(name=ENDPOINT, served_entities=[served],
                                      auto_capture_config=auto_capture)
else:
    print("Creating endpoint (first deploy can take several minutes)...")
    w.serving_endpoints.create(name=ENDPOINT, config=config)

print("Endpoint request submitted. Track status in the Serving UI.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query the endpoint
# MAGIC Once the endpoint is `Ready`, send a JSON payload. The `dataframe_records` format matches the
# MAGIC model signature we logged in notebook 03. In an app you'd hit this URL with a bearer token.

# COMMAND ----------

sample = {
    "dataframe_records": [
        {"size_sqft": 2200, "bedrooms": 3, "bathrooms": 2, "age_years": 12,
         "lot_size": 8000, "rooms_total": 5, "size_per_room": 440.0,
         "lot_to_size": 3.64, "is_urban": 0, "is_suburban": 1, "is_rural": 0}
    ]
}

# Programmatic call once the endpoint reports Ready:
try:
    resp = w.serving_endpoints.query(name=ENDPOINT, dataframe_records=sample["dataframe_records"])
    print("Prediction:", resp.predictions)
except Exception as e:
    print("Endpoint not ready yet (this is normal right after create). Reason:")
    print(repr(e))
    print("\nOnce Ready, you can also curl it:")
    print(f"""
    curl -X POST \\
      https://<workspace-host>/serving-endpoints/{ENDPOINT}/invocations \\
      -H "Authorization: Bearer $DATABRICKS_TOKEN" \\
      -H "Content-Type: application/json" \\
      -d '{{"dataframe_records": [{{"size_sqft":2200,"bedrooms":3,"bathrooms":2,"age_years":12,"lot_size":8000,"rooms_total":5,"size_per_room":440.0,"lot_to_size":3.64,"is_urban":0,"is_suburban":1,"is_rural":0}}]}}'
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ✅ Output
# MAGIC - A REST serving endpoint `house-price-endpoint` serving `@champion`
# MAGIC - An **inference table** auto-capturing every request/response for monitoring
# MAGIC
# MAGIC Next: **08_monitoring_and_drift** — detect when the model is going stale and trigger retraining.
