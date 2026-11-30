# SHELF: warehouse picking time, short-pick risk and batching simulation

ECE 1513 project on the footwear-warehouse order-picking dataset (Mendeley, DOI 10.17632/pf2w725pw3.1).
All numbers below are produced by `python -m shelf.pipeline` and written to `results/metrics/`. Nothing is hard-coded.

## Run

```bash
uv venv --python 3.11 .venv && uv pip install -r requirements.txt   # macOS / Linux
# data goes in data/raw/Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company/
PYTHONPATH=src .venv/bin/python -m shelf.pipeline
PYTHONPATH=src .venv/bin/python -m pytest tests/test_core.py
```

For the plain-language presentation, launch the dashboard and open
[localhost:8501](http://localhost:8501):

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

The interactive warehouse uses an illustrative layout. The results section reads
the saved research CSVs and compares simulated policies, not measured savings.

## Layout

`src/shelf/`: `data_io` (loaders, size fix), `geometry` (corridor-graph walking distance, NN / 2-opt routing),
`tables` (wave and line tables, leak-free history features), `models`, `evaluate`, `simulate`, `pipeline`.

## What the data does and does not contain

- 32,634 orders, 122,370 order lines, 215,192 unit picks, 24 operators (22 in picks). One release timestamp per wave; **no completion time and no due date**, so true delay and lateness are not observable.
- Sizes of 50 or more are stored x10 (85 = US 8.5) and are normalised. After this, ordered vs picked reconciles for 95.3% of (wave, SKU, size) keys.
- Only 89.0% of picks map to storage coordinates, so modelling and simulation use the 7,680 waves with at least 95% located picks.
- Wrong-item (excess) picks are essentially absent (36 keys in the full data, 0 in the modelled set). The measurable error signal is **short picks** (4.5% of lines, falling over the year), probably stock-outs.

## Assumptions (stated, not measured)

Walking speed 1.2 m/s, handling 10 s per unit, depot at (66, -29), cart capacity 24 units and at most 25 stops, no congestion, shelf height ignored.
"Delay" is a **proxy**: estimated wave time above the training 75th percentile (86.3 min).
Chronological 60/20/20 split (train 4,875 / val 1,227 / test 1,578 waves); tuning on validation only; 5 seeds for stochastic models.

## Results (test period)

**Wave walking distance (m), feature set B = composition + history route features**

| Model | MAE | R2 |
|---|---|---|
| Mean baseline | 1232 | -0.02 |
| Count rule (n_lines) | 737 | 0.60 |
| Ridge | 550 | 0.78 |
| Random Forest | 530 | 0.78 |
| Gradient Boosting | 526 | 0.79 |
| MLP (5 seeds) | 547 +/- 7 | 0.77 |

Composition-only features give 614-629 MAE for the ML models, so history route features help (about 15%).
Paired bootstrap: Gradient Boosting beats the count rule by 211 m MAE (95% CI 184 to 236). Gains among Ridge, RF, GB and MLP are small (within about 25 m), so no model is clearly best.

**Delay-risk proxy (test prevalence 30.7% vs 25.0% in training: drift)**

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Prevalence | 0.31 | 0.50 | 0.47 |
| n_lines rule | 0.63 | 0.85 | 0.67 |
| Logistic | 0.85 | 0.93 | 0.78 |
| RF / GB / MLP | 0.84 / 0.85 / 0.85 | 0.92 / 0.92 / 0.93 | 0.77 / 0.78 / 0.77 |

The label depends partly on picked units and distance, which are strongly tied to the features; this is a workload-risk proxy, not observed lateness.

**Short-pick risk (line level; test prevalence 1.6% vs 5.5% in training: heavy drift)**

The single-feature history-rate rule is competitive: ROC-AUC 0.97 (rule) vs 0.92 to 0.97 (models); PR-AUC 0.50 (rule) vs 0.51 to 0.56 (RF best, 0.56). ML gives only a small PR-AUC gain, and the rule has the best F1 (0.52). Most of the signal is the SKU's recent short-pick history.

**Simulation (32 test days, same operators, same picks; distances from the corridor-graph model)**

| Policy | Distance vs recorded (95% CI) | Makespan vs recorded (95% CI) | Load CV |
|---|---|---|---|
| A recorded | - | - | 0.52 |
| B + NN/2-opt routing | -16.4% (-17.4, -15.0) | -15.6% (-16.9, -14.2) | 0.51 |
| C + ML-balanced assignment | -16.4% | -51.7% (-55.2, -47.6) | 0.05 |
| C' oracle-balanced bound | -16.4% | -53.2% | 0.04 |
| D re-batched carts + routing + balance | -42.6% (-44.9, -39.2) | -66.6% (-69.5, -63.2) | 0.05 |

Throughput (orders/h by makespan): 9.9 -> 11.8 -> 20.5 -> 29.7. Using ML-predicted workload for balancing captures most of the oracle gain.
These are simulated upper-end gains under the stated assumptions (no congestion, free reassignment of waves and picks within a day, recorded routes assumed to be first-appearance order).
The recorded-route baseline is an assumption, so absolute savings are likely optimistic.

**Fairness (test operators)**: 12 operators, workload Gini 0.49 (CV 0.88). Prediction residuals differ across the 7 operators with 30 or more waves (Kruskal-Wallis p = 0.012), so the model is not equally accurate for everyone; see `operator_fairness.csv`.

## Limitations

Time and delay are modelled, not observed; wrong-item detection could not be evaluated; no anomaly-detection comparison was run (no usable labels); the dataset has one year of one warehouse; simulation re-batching ignores order-completion constraints beyond a day.
