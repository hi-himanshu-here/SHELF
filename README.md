# SHELF: warehouse picking time, short-pick risk and batching simulation

ECE 1513 project on the footwear-warehouse order-picking dataset (Mendeley, DOI 10.17632/pf2w725pw3.1).
The experimental results below are produced by `python -m shelf.pipeline` and saved in `results/metrics/`.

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

### Rebuild the report

From the repository root, generate the figures from the saved metrics (no raw
data or model training required), then compile the LaTeX source with an
installation that includes IEEEtran and TikZ:

```bash
PYTHONPATH=src .venv/bin/python -m shelf.plots
pdflatex -halt-on-error SHELF_Report.tex
pdflatex -halt-on-error SHELF_Report.tex
```

The plot command recreates `results/figures/distance_parity.pdf` from the saved
held-out predictions and regression metrics.

## Layout

`src/shelf/`: `data_io` (loaders, size fix), `geometry` (corridor-graph walking distance, NN / 2-opt routing),
`tables` (wave and line tables, leak-free history features), `models`, `evaluate`, `simulate`, `pipeline`.

## What the data does and does not contain

- 32,634 orders, 122,370 order lines, and 215,192 pick-plan rows. One release timestamp per wave; **no completion time and no due date**, so true delay and lateness are not observable.
- Sizes stored x10 (85 = US 8.5) are normalised before reconciling ordered and planned quantities.
- Only 89.0% of pick-plan rows map to storage coordinates. Wave-level forecasts and simulation use the 7,680 waves with at least 95% mapped rows.
- The discrepancy task uses **plan gaps**, not verified picking errors: 5,014 of 112,165 ordered (wave, SKU, size) keys were short. There were 36 excess keys overall, 3 in that task's test period.

## Assumptions (stated, not measured)

Walking speed 1.2 m/s, handling 10 s per unit, depot at (66, -29), cart capacity 24 units and at most 25 stops, no congestion, shelf height ignored.
"Long work" is a **proxy**: estimated wave time above the training 75th percentile (86.25 min).
The wave split is approximately 60/20/20 and keeps calendar days intact: 4,558 training, 1,521 validation, and 1,601 test waves, with test starting August 28, 2023. Tuning uses validation only; random forest and MLP metrics are averaged over five seeds.

## Results (test period)

**Wave walking distance (m), feature set B = composition + history route features**

| Model | MAE | R2 |
|---|---|---|
| Mean baseline | 1240 | -0.020 |
| Count rule (n_lines) | 737 | 0.608 |
| Linear Regression | 554 | 0.776 |
| Random Forest | 534 | 0.779 |
| Histogram Gradient Boosting | 527 | 0.787 |
| MLP | 557 | 0.764 |

Composition-only models give 619-634 m MAE. Shelf history reduced linear MAE from 631 to 554 m. Boosting had the lowest validation MAE (523 m) and beat the count rule on test by 210 m MAE (95% paired bootstrap CI 184 to 234 m).

**Long-work alerts (test prevalence 30.9% vs 25.0% in training)**

| Model | Average precision | Brier | F1 |
|---|---|---|---|
| Prevalence | 0.309 | 0.2171 | 0.472 |
| n_lines rule | 0.636 | 0.1451 | 0.691 |
| Logistic | 0.850 | 0.1014 | 0.764 |
| Random Forest | 0.848 | 0.1026 | 0.780 |
| Histogram Gradient Boosting | 0.850 | 0.1017 | 0.746 |
| MLP | 0.853 | 0.1005 | 0.769 |

At its validation-chosen threshold, logistic regression had 79% precision and 74% recall. This is a workload-risk proxy based on reconstructed distance and planned units, not observed lateness.

**Plan-discrepancy alerts (wave, SKU, size; test prevalence 1.6% vs 5.6% in training)**

The historical product-size rate rule had average precision 0.509 versus 0.521 for the random forest. The rule caught 77% of gaps versus 58% for the forest, at about 35% precision for both, and had lower Brier error (0.0107 versus 0.0119).

**Simulation (32 test days, same operators, same picks; distances from the corridor-graph model)**

| Policy | Distance vs recorded (95% CI) | Makespan vs recorded (95% CI) | Load CV |
|---|---|---|---|
| A original plan | - | - | 0.517 |
| B + NN/2-opt routing | -16.3% (-17.4, -15.0) | -15.5% (-16.8, -14.2) | 0.514 |
| C + ML-balanced assignment | -16.3% (-17.4, -15.1) | -52.0% (-55.5, -47.9) | 0.052 |
| C' hindsight-balanced assignment | -16.3% (-17.4, -14.9) | -53.3% (-57.0, -49.2) | 0.035 |
| D hindsight re-batching + routing + balance | -45.4% (-48.0, -41.5) | -68.2% (-71.0, -64.8) | 0.043 |

Throughput rose from 60.4 to 125.8 planned units per simulated hour from A to C. Policy C uses release-time features for each forecast, but the replay balances the full day's jobs across the workers observed that day. Makespan is the largest total simulated workload assigned to one worker; it ignores release times and idle gaps. The 52.0% reduction is a whole-day replay result, not a live-dispatch or measured savings estimate.

**Fairness (test operators)**: 13 operators, workload Gini 0.525 (CV 0.956). Prediction residuals differ across the 7 operators with 30 or more waves (Kruskal-Wallis p = 0.0077); this does not establish worker productivity or fairness. See `operator_fairness.csv`.

## Limitations

Time and delay are modelled, not observed. The original walking route is inferred from file order. The replay covers one warehouse and omits congestion and staffing constraints. Actual wrong-item picking could not be evaluated.
