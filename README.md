# SHELF — Smart Handling, Error-detection and Lateness Forecasting

A reproducible machine-learning project on a **real footwear-warehouse
order-picking dataset** (ECE 1513 course project).

In large warehouses, workers walk through aisles to retrieve items from shelves for customer orders. When this retrieval is prolonged or a worker picks the wrong item, shipments are delayed and operating costs soar. Managers typically estimate task-execution time using simple rules based on item counts or walking distance. Such formulaic approaches ignore complex, nonlinear relationships between item locations, timing, and worker activity. Since huge datastores related to this challenge already exist, Machine learning is ideal here since it learns these patterns directly from historical logs and can flag orders with potential delays before work begins. Approach: We intend to work with a real-world footwear warehouse dataset containing 32,634 orders, 122,370 retrieval events, and 24 workers. We will engineer temporal, spatial, error-detection, and fair productivity features. Then through an iterative improvement process, we will implement business-rule baselines and statistical error tolerances to establish performance benchmarks. Next, we will develop and compare machine learning models for operational delay prediction and picking error detection, optimizing their performance against our baselines. Finally, we will integrate these insights into order-batching and simulations for route optimization. We plan to evaluate the improvements our approach delivers in walking distance, workload balance, throughput, and operational fairness.

## What SHELF does

Given a customer order at **release time** (before picking starts), SHELF:

1. **Estimates the picking effort** of the order — specifically the **walking
   (route) distance** needed to collect all its items, using the warehouse's
   real storage coordinates. A model progression from a simple rule to a tuned
   neural network.
2. **Flags anomalous retrieval picks** for inspection (unsupervised).
3. **Simulates** whether a smarter pick route reduces walking distance, and
   reports workload balance across operators.

## What SHELF does NOT claim

- It does **not** predict customer-order *lateness*: the dataset has **no due
  time or completion timestamp**, so lateness cannot be defined or measured. We
  predict route-distance effort instead (see `docs/data_audit.md`).
- The anomaly detector is **not** a verified error detector: the data has no
  recorded picking-error labels, so flags are candidates for inspection, not
  confirmed errors.
- Simulation results are **estimates under stated assumptions**, not measured
  real-warehouse outcomes.

## Dataset

Order Picking Dataset from a Footwear Manufacturing Company — Mendeley Data,
DOI [10.17632/pf2w725pw3.1](https://data.mendeley.com/datasets/pf2w725pw3/1).
Verified counts: **32,634 orders · 122,370 order lines · 24 operators · 208
SKUs**, with full (x, y, z) storage coordinates.

Place the unzipped dataset folder here:

```
data/raw/Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company/
```

## Environment setup

```powershell
# Create a Python 3.11 environment (example using uv)
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## Reproduce the results

```powershell
# 1. Data audit (findings already written to docs/data_audit.md)
.venv\Scripts\python.exe scripts\audit_explore.py

# 2. Build the per-order feature table + target
.venv\Scripts\python.exe scripts\build_features.py

# 3. Full pipeline: models + anomaly detection + simulation + figures
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m shelf.pipeline            # or --quick for a fast run
```

Outputs land in `results/`:
- `results/metrics/model_comparison.csv`, `model_metrics.json`
- `results/metrics/anomaly_summary.json`, `simulation_summary.json`, `batching_summary.json`
- `results/figures/*.png`

### Optional dashboard

```powershell
# Save the selected model, then launch the Streamlit demo
.venv\Scripts\python.exe scripts\save_model.py
$env:PYTHONPATH='src'
.venv\Scripts\streamlit run app\dashboard.py
```

The dashboard (`app/dashboard.py`) has four tabs: live order-effort prediction,
the model comparison, anomaly inspection, and the policy simulation. It only
reads artifacts the pipeline produced — it does not train or invent results.

## Headline results (test set, chronological split)

| Model | MAE (m) | RMSE (m) | MedAE (m) | R² |
|---|---|---|---|---|
| Baseline: mean | 1687.6 | 4332.8 | 779.1 | −0.02 |
| Baseline: per-location rule | 813.3 | 1069.6 | 630.6 | 0.938 |
| Ridge (classic ML) | 772.6 | 1038.3 | 587.6 | 0.942 |
| Random Forest | 730.4 | 1039.6 | 565.3 | 0.941 |
| **HistGradientBoosting** | **726.8** | 1123.8 | **550.2** | 0.932 |
| Neural Net (MLP) | 741.3 | 1066.3 | 557.1 | 0.938 |

Simulation:
- Single-order nearest-neighbour routing saves ≈ **6%** walking distance.
- **Wave batching** (grouping a wave's orders into one trip) saves ≈ **40%**,
  and routing within the batch a further ≈ **27%**, for ≈ **56% total** vs.
  single-order picking.

## Project layout

```
src/shelf/        reusable pipeline (config, data_io, geometry, features,
                  baselines, models, anomaly, simulate, plots, pipeline)
scripts/          thin runnable entry points for each stage
notebooks/        exploration & visualisation (narrative; import from src/)
docs/             data_audit, feature_dictionary, model_decisions,
                  error_analysis, simulation_assumptions
results/          metrics, figures, models (generated)
data/raw/         the Mendeley dataset (not committed)
data/processed/   cached feature table (generated)
```

## Documentation map

| File | Contents |
|---|---|
| `docs/data_audit.md` | schema, count reconciliation, target-feasibility matrix |
| `docs/feature_dictionary.md` | every feature, source, leakage check |
| `docs/model_decisions.md` | alternatives compared + improvement story |
| `docs/error_analysis.md` | where the best model fails, fairness check |
| `docs/simulation_assumptions.md` | policies, distance model, honest scope |
| `experiment_log.csv` | one row per model run |
