# SHELF: ECE1513 project alignment

**Alignment verdict:** The project meets the three ML rules. It answers the warehouse problem at the planning level, but it does not demonstrate actual late shipments, wrong-item retrieval, or real-world productivity gains. Use the revised statement below rather than presenting those outcomes as measured.

## Revised problem statement for submission

Warehouse pickers can face very different walking workloads even when their carts have similar item counts. We use order and pick-plan records from a footwear warehouse to estimate route distance before a group of picks starts, flag groups with longer estimated work, and test whether earlier order records can flag a discrepancy between the quantity ordered and the quantity planned for picking. We compare simple rules and linear models with nonlinear alternatives on a later, held-out period. We then use the selected distance model to distribute work in a warehouse simulation and separately test route changes and hindsight re-batching. The evaluation reports prediction error, alert quality, simulated walking and throughput, and workload and prediction-error disparities across workers.

| Course rule | How SHELF meets it |
|---|---|
| 1. Build an ML application | The primary model learns to estimate a wave's route distance from release-time features. Its predictions feed the work-assignment replay. The route optimizer is a separate component. |
| 2. Show improvement, a beyond-course refinement, two alternatives, and a reason for the final choice | Start with linear regression, isolate the effect of adding historical shelf-location features, then compare histogram gradient boosting, random forest, and a feed-forward neural network on the same features. Boosting is beyond the stated course coverage and was selected for the lowest validation MAE, not its final test score. |
| 3. Use clear metrics | Use distance MAE in metres as the primary metric; report an empirical planning margin and its coverage, average precision and precision/recall for alerts, and simulated distance, finish time, throughput, and workload variation for the replay. |

## What we solve

**Before a picking wave starts, estimate how far the planned route may be and flag waves that may need extra time or a quantity check.** A wave is a group of picks released together; one customer order can span multiple waves. The primary machine-learning result is a distance prediction per wave. Its output is also used to assign work in a warehouse replay. Route planning is a separate optimization step, not the machine-learning solution.

The [footwear dataset](https://doi.org/10.17632/pf2w725pw3.1) has 32,634 orders, 122,370 **order lines** (not timed retrieval events), and 215,192 pick-plan rows. The dataset's [data dictionary](data/raw/Order%20Picking%20Dataset%20from%20a%20Warehouse%20of%20a%20Footwear%20Manufacturing%20Company/README.txt#L46) defines `quantityToPick (units)` as planned, not retrieved. There are 24 operator IDs in the order file and 22 in the pick-plan file. About 89% of pick-plan rows have mapped shelf coordinates. The distance study uses waves with at least 95% mapped rows, so it does not represent every wave.

| Proposed goal | Observable outcome and evaluation |
|---|---|
| Detect late work | No completion times or promised deadlines were recorded. We classify a **long-work proxy**: estimated duration above the training period's 75th percentile. We do not predict observed lateness. |
| Detect picking mistakes | We compare ordered quantities with quantities scheduled for picking. The label marks a work plan with fewer units than ordered, not an observed shortage or wrong-item pick. If both files are already available, use exact reconciliation rather than an ML prediction. |
| Improve operations | Replay the same mapped pick-plan workload to compare total walking, time until all simulated work finishes, planned units per simulated hour, and variation in workload. These are scenario results, not measured warehouse gains. |
| Measure fairness | Compare estimated workload and distance-prediction errors by operator without using identity as a prediction input. Hours worked, availability, accommodations and other work are not recorded; this is a disparity audit, not a productivity ranking or proof of fairness. |

## Required improvement process

1. **Business baselines.** Compare against a training mean and a rule based only on the number of order lines. For classification, compare against the training event rate and a single-feature rule: item-list length for long-work risk, or the prior rate of plans listing fewer units than ordered for quantity discrepancy risk.
2. **Course starting point.** Fit ordinary multiple **linear regression** with order composition and timing available at release. Fit **logistic regression** as the linear classification starting point.
3. **Isolate one change.** Add historical-location features to the *same* linear regression: coverage of previously seen products, number and spread of likely stops, number of aisle groups, and a route-distance estimate based on pick locations from earlier days only. Compare the two feature sets on the same waves.
4. **Compare refinements on equal inputs.** Evaluate random forests (average many nonlinear trees), histogram gradient boosting (trees fitted in sequence to reduce errors), and a feed-forward neural network (nonlinear combinations of inputs). Both regression feature sets use the same alternatives. **Histogram gradient boosting is the beyond-course refinement**, based on the ECE1513 course summary supplied by the project team. The summary lists linear classification and regression, neural networks, PCA, k-means, Gaussian mixture models, regularization, and validation; it does not list decision-tree ensembles or boosting. This comparison is based on the stated course coverage, not a lecture-by-lecture audit.
5. **Choose without the test set.** Tune on the validation period and select the distance model and input set by lowest validation mean absolute error. Evaluate all alternatives on the later test period; do not switch winners after looking at test results. Feed the selected model's first-seed test predictions to the work-assignment replay. For the alerts, compare ranking and the operational precision/recall trade-off before recommending a rule or model.
6. **Quantify prediction uncertainty.** Use the validation 90th percentile of absolute distance errors as a symmetric planning margin, separately for the count rule and selected model. Report width and later coverage. This is an empirical tolerance, not a confidence guarantee. A paired test-wave bootstrap compares distance MAE against the baselines.

The train, validation and test periods are chronological and keep entire calendar days together. The plan-discrepancy history uses only earlier days for both per-product rates and the global smoothing rate. Wave composition comes from orders, not from the corresponding pick plan. Historical features assume earlier-day plans would have been available by the next day.

## Main result: the model improved at each selected stage

The distance split used 4,558 training waves, 1,521 validation waves and 1,601 test waves; the test period began August 28, 2023. The last three model rows use the same inputs as the feature-refined linear model.

| Stage or alternative | Validation MAE | Test MAE |
|---|---:|---:|
| Count rule | 777 m | 737 m |
| Linear regression: order composition and timing | 639 m | 631 m |
| Linear regression: add past shelf-location features | 543 m | 554 m |
| Random forest: add nonlinear splits | 529 m | 534 m |
| **Histogram gradient boosting: selected** | **523 m** | **527 m** |
| Feed-forward neural network | 547 m | 557 m |

Gradient boosting gave the lowest validation MAE, so it was selected for the replay. On the final test period it reduced MAE by 210 m (29%) compared with the count rule; the paired test-wave bootstrap interval was 184–234 m. It was only about 7 m ahead of the random forest on test, not evidence that it is universally better. The feature change alone cut linear-regression test MAE by 77 m. The selected model's planning margin was ±1,114 m with 90.6% observed test coverage; the count rule needed ±1,583 m for 92.0% coverage.

For long-work warnings, a simple logistic model scored 0.850 average precision compared with 0.636 for the count rule. The nonlinear alternatives scored similarly (0.848–0.853), so logistic regression is the simpler starting point. At its validation-set alert threshold, 79% of alerts were for long-work cases and 74% of all long-work cases were flagged on later data. Operational thresholds should reflect how many alerts staff can review. The proxy uses 86.25 estimated minutes as its cutoff; it is not a service-level deadline.

For **pick-plan quantity warnings**, keep the historical discrepancy-rate rule as the starting policy, if a warning is needed before the plan is available. Random forest ranked slightly better on test (0.521 average precision versus 0.509), but the rule had better recall (77% versus 58%) at essentially the same precision (35%) under each method's validation-set threshold. Boosting led validation but did not beat the rule on test. The rate of plans listing fewer units than ordered fell from 5.57% in training to 1.57% in test. Reconciliation found 36 keys with more units planned than ordered overall, with only three in the test window; none is evidence by itself of a physical picking error.

## What changed in the replay

| Policy over 32 test days | Walking vs original | Time to finish vs original | Workload variation (CV; lower is more even) | Mapped planned units per simulated hour |
|---|---:|---:|---:|---:|
| Original inferred routes and assignments | — | — | 0.517 | 60.4 |
| Shorter routes only | −16.3% | −15.5% | 0.514 | 71.4 |
| Shorter routes and ML-assisted assignments | −16.3% | −52.0% | 0.052 | 125.8 |
| Hindsight re-batching, routing and assignment | −45.4% | −68.2% | 0.043 | 189.5 |

This simulation models how fast the planned workload could be handled, not actual fulfillment or shipment speed. In the baseline fairness audit, estimated workload Gini was 0.525 across 13 test-period operators. Distance residuals differed across the seven operators with at least 30 waves (exploratory Kruskal–Wallis p = 0.008); this flags a disparity worth investigating, not a causal fairness result.

## Metrics and evidence

| What to present | Where to verify |
|---|---|
| Validation and test mean absolute error in metres, RMSE and R²; identical two-input-set comparison; selected model flag | [`regression.csv`](results/metrics/regression.csv) and [`regression_bootstrap.csv`](results/metrics/regression_bootstrap.csv) |
| Width and test coverage of the empirical planning margin | [`distance_tolerance.csv`](results/metrics/distance_tolerance.csv) |
| Average precision (the CSV's `pr_auc`), precision, recall and alert rate; also report prevalence. The legacy `short_pick` filename refers to the plan-discrepancy task. | [`delay_classification.csv`](results/metrics/delay_classification.csv), [`short_pick.csv`](results/metrics/short_pick.csv), [`delay_meta.json`](results/metrics/delay_meta.json), and [`short_pick_meta.json`](results/metrics/short_pick_meta.json) |
| Original replay vs shorter routes vs ML-assisted workload assignment vs hindsight re-batching; walking, simulated finish time, planned-unit throughput and workload variation. `picked_units` in the daily CSV is the mapped **planned** workload. | [`simulation_summary.csv`](results/metrics/simulation_summary.csv), [`simulation_daily.csv`](results/metrics/simulation_daily.csv) |
| Workload variation and model error by operator | [`fairness.json`](results/metrics/fairness.json) and [`operator_fairness.csv`](results/metrics/operator_fairness.csv) |

The replay assumes depot-to-depot walks, fixed travel and handling rates, no congestion, and reassignment within a test day. The original walking sequence is inferred from first appearance of locations in the file, not tracked. Changing route order uses observed locations. ML-assisted assignment uses predicted distance and **requested** units; the comparison with routing alone measures the combined effect of adding a scheduler and ML estimates, not the independent effect of ML versus another scheduler. Re-batching uses known-after-the-fact locations within each release group, preserves mapped item quantity and caps each new cart at 24 items and 25 stops. It does not enforce that all parts of an order arrive together and does not estimate shipped orders per hour.

To test the original outcomes directly, a follow-up would need completion timestamps and due dates, scan or fulfillment records showing what was actually retrieved, and staffing hours or availability for a stronger fairness analysis.

The pipeline also exports [`labor_replay.csv`](results/metrics/labor_replay.csv), a comparison of simulated labor hours for models using identical shorter routes. Active labor is walking plus handling; reserved labor assumes the whole team stays until the last cart finishes. Earlier completion does not necessarily reduce payroll.

## Reproduce and present

From the project directory with the raw dataset and environment set up:

```bash
PYTHONPATH=src .venv/bin/python -m shelf.pipeline
PYTHONPATH=src .venv/bin/python -m shelf.plots
PYTHONPATH=src .venv/bin/python -m pytest -q tests
.venv/bin/streamlit run app/streamlit_app.py
```

Use the dashboard's section selector to move between the overview, warehouse demo, model comparison, lateness forecast, and planning simulation. The **Warehouse demo** plays both routes on a loop; pause to move the slider yourself, or replay from the start. In **Model comparison**, compare both alternatives on the same features and choose a test wave to see when the simpler linear model was closer. The walkthrough uses first-seed held-out predictions from [`distance_examples.csv`](results/metrics/distance_examples.csv); the reference is reconstructed, not a measured walk. **Lateness forecast** shows the long-work warning cutoff and compares how often warnings were right and how many long groups each method found. In **Planning simulation**, step through the plans and use the date and metric selectors to compare replay totals against the preceding plan. Explain why the data cannot validate late shipments, wrong-item attribution, or worker productivity.
