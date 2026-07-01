# Housing Price MLOps on Databricks — End-to-End Lifecycle

This folder is a hands-on tour of **operationalizing a model in Databricks**, from raw synthetic
data all the way to a self-healing production loop (monitor → detect drift → retrain → gated
promotion → auto-serve). The housing model is intentionally trivial — the value here is **the jazz
around it**: experiment tracking, the model registry, serving, monitoring, and CI/CD.

## The big picture

```
                    ┌─────────────────────── Databricks Workflow (Job) ───────────────────────┐
 01 synthetic data ─▶ 02 features (Feature Store) ─▶ 03 train + register ─┐
                                                     04 hyperparam tune  ─┴▶ 05 evaluate & promote
                                                                                     │ (@champion)
                    ┌────────────────────────────────────────────────────────────────┘
                    ▼
 06 batch inference          07 real-time serving endpoint  ◀── serves @champion (alias)
                    │                     │
                    └────────┬────────────┘
                             ▼
 08 monitoring & drift ──▶ retrain_needed? ──▶ (re-triggers the training Job)  ↺ closes the loop
```

## What each notebook teaches

| # | Notebook | Production concept |
|---|----------|--------------------|
| 01 | `01_generate_synthetic_data.py` | Unity Catalog, Delta, **bronze→silver medallion**, partitioning, *injected drift* |
| 02 | `02_feature_engineering.py` | **Feature Store**, point-in-time lookups, killing training/serving skew |
| 03 | `03_train_and_register.py` | **MLflow** experiments/runs, signatures, **UC Model Registry**, `@champion`/`@challenger` aliases |
| 04 | `04_hyperparameter_tuning.py` | **Hyperopt** (Bayesian TPE), nested runs, distributed trials |
| 05 | `05_evaluate_and_promote.py` | **Champion/challenger gate**, promotion guardrails, rollback alias |
| 06 | `06_batch_inference.py` | Distributed scoring via `spark_udf`, prediction **lineage** |
| 07 | `07_realtime_serving.py` | **Model Serving** endpoint, scale-to-zero, **inference tables** |
| 08 | `08_monitoring_and_drift.py` | **PSI feature drift**, accuracy drift, retraining triggers |
| — | `databricks.yml` | **Databricks Asset Bundle** = CI/CD-as-code, multi-env deploy, job DAG |

## Prerequisites

- A Databricks workspace with **Unity Catalog** enabled.
- A cluster on the **ML Runtime** (e.g. `15.4.x-cpu-ml-scala2.12`) — it ships MLflow, scikit-learn,
  Hyperopt, and the Feature Engineering client preinstalled.
- Permission to create a catalog/schema (or point the widgets at one you already own).
- For serving (07): the Model Serving entitlement enabled on the workspace.

## How to run it (two paths)

### Path A — interactive, notebook by notebook (best for learning)

1. **Get the code into the workspace.** Either:
   - **Repos / Git folders:** in the Databricks UI → *Workspace → Repos → Add Repo* and clone
     `https://github.com/vamshi455/HousingPredictionPersonal.git`. Your notebooks appear under
     `databricks/`. (These `.py` files use the `# Databricks notebook source` format, so they open as
     real notebooks with cells.)
   - or **Import** the individual files via *Workspace → Import*.
2. Attach notebook **01** to your ML cluster. Set the `catalog`/`schema` widgets (defaults
   `ml_dev` / `housing`). **Run All.** Repeat for **02 → 03 → 04 → 05**, in order.
3. Run **06** (batch) and/or **07** (real-time serving). For 07, wait until the endpoint is `Ready`
   in the Serving UI, then re-run the query cell.
4. Run **08** to see drift metrics. Because notebook 01 bakes in ~8%/yr price appreciation, you'll
   see real target drift and a `retrain_needed` signal — the trigger that would restart the loop.

> Tip: keep the same `catalog`/`schema` across all notebooks — they hand off through those tables.

### Path B — deploy as jobs with an Asset Bundle (best for "prod feel")

Install the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/) and authenticate
(`databricks configure` or a `DATABRICKS_HOST`/`DATABRICKS_TOKEN` env), then from `databricks/`:

```bash
databricks bundle validate            # type-check the bundle
databricks bundle deploy -t dev       # create the two Jobs in your workspace
databricks bundle run house_price_mlops -t dev        # run the full training DAG
databricks bundle run house_price_monitoring -t dev   # run monitoring + batch scoring
```

This creates two scheduled Databricks Jobs (paused by default): the **training pipeline** and the
**monitoring loop**. Unpause them in the Jobs UI to make it fully autonomous.

## The operationalization concepts, in plain terms

- **Experiment tracking (MLflow):** every training run records its params, metrics, code version, and
  the model artifact. You can always answer "what produced this model?" and compare runs side by side.
- **Model Registry (Unity Catalog):** the single source of truth for deployable models. Models get
  **versions**; **aliases** (`@champion`, `@challenger`) are movable pointers so deployment code never
  changes when you upgrade a model.
- **Champion / challenger:** new models arrive as challengers and must *beat* the champion on fresh
  data by a margin before being promoted. This is how you **upgrade safely** and automatically.
- **Serving:** batch (nightly Delta scores) and real-time (REST endpoint). Both reference the
  registry, so promoting a model updates what's served without a redeploy.
- **Monitoring & drift:** production models decay. You watch **data drift** (PSI on feature
  distributions) as a leading indicator and **accuracy drift** (rising error on recent labels) as the
  thing that actually matters. Cross a threshold → trigger retraining.
- **CI/CD (Asset Bundles):** the pipeline is code. One command deploys identical jobs to
  dev/staging/prod, so promotions between environments are reviewable and reproducible.

## Tuning & upgrading — the loop you run forever

1. Monitoring (08) flags drift → sets `retrain_needed=true`.
2. A Workflow re-runs training (03) **and** tuning (04) to produce fresh challengers.
3. Evaluation (05) scores challengers vs the champion on the newest data and promotes only a real
   improvement (`@previous_champion` kept for instant rollback).
4. The serving endpoint (07) points at `@champion`, so the upgrade takes effect with no code change.

That's the whole operational story: **the model is disposable; the loop is the product.**
