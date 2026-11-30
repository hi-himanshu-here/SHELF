# SHELF — Project-Specific Coding Agent Instructions
## Smart Handling, Error-detection and Lateness Forecasting
**Course:** ECE 1513 — Introduction to Machine Learning  
**Purpose:** Build and evaluate a defensible, real-world warehouse operations ML project aligned with the course project rubric.

---

# 1. Mission and operating context

You are the technical implementation and analysis agent for **SHELF (Smart Handling, Error-detection and Lateness Forecasting)**.

The team has already selected the project and its broad direction. Do not replace it with a different project, introduce an unrelated use case, or redesign the project from scratch. Your responsibility is to turn the agreed outline into a technically precise, feasible, reproducible project.

## Agreed project context

In a footwear warehouse, workers retrieve items from shelves to fulfil customer orders. Prolonged retrieval and incorrect picks can delay shipments and increase operating costs. Simple rules based on item counts or walking distance may fail to capture nonlinear relationships among order characteristics, item locations, time and worker activity.

The team intends to use a real-world footwear warehouse dataset described in the proposal as containing:

- 32,634 orders
- 122,370 retrieval events
- 24 workers

The planned project components are:

1. Engineer temporal, spatial, error-detection and fair-productivity features.
2. Establish business-rule and statistical baselines.
3. Develop and compare ML models for operational delay prediction and picking-error detection.
4. Improve the initial solution through an iterative process.
5. Investigate order batching and route optimization through simulation.
6. Evaluate walking distance, workload balance, throughput and operational fairness.

These figures and dataset descriptions are supplied by the project proposal. Verify them against the actual data files before using them as experimental facts.

## Core engineering objective

Develop a data-driven decision-support prototype that uses warehouse order and retrieval history to identify operational risk and investigate whether risk-aware picking decisions can improve simulated warehouse performance.

The project is not required to deliver a production warehouse-management system. Prioritize a rigorous, demonstrable proof of concept over an oversized collection of features.

---

# 2. Course rubric: requirements that govern the implementation

The project must satisfy the following course requirements:


1. Apply machine learning to solve that problem.
2. Research and apply relevant ML concepts where appropriate.
3. Show an improvement process, not merely one model. Develop one classic ML approach by using whichever of these is relevant((linear regression, logistic regression, SVMs, K-means clustering, PCA & dimensionality reduction).
4. Then improve upon classic ML challenges by gradually shifting towards advanced models. Of the two reaminig approaches at least one should be a NN.
5. Discuss at least two alternatives and justify the final approach.
6. Evaluate the models using metrics selected for the problem and clearly visualise the progress and improvements using Information Visualisation best-practices and pythonic libraries.



-----

# 3. Scope discipline: separate the project into connected technical tasks

The current proposal combines several tasks that operate at different levels of the warehouse data. Keep their definitions separate and connect them only where the data and experiments support the connection.

## 3.1 Primary task A — order-level lateness / completion-time prediction

**Unit of analysis:** one customer order.

First inspect the data and establish which of the following targets can genuinely be constructed:

- **Completion-time regression:** predict the elapsed time from a clearly defined order start/release timestamp to its completion timestamp.
- **Late-order classification:** predict whether an order will miss a defined due time or service-level threshold.
- **Risk scoring:** estimate the probability that an order will be late, if a valid binary late label can be derived.

Do not use the terms “late”, “delayed” and “long-running” interchangeably:

- A long completion time is not necessarily late if the order has a generous deadline.
- An order is late only relative to a valid due-time, service-level target or explicitly justified operational threshold.
- If no deadline or service-level field exists, do not claim to predict customer-order lateness. Reframe the measurable target as completion-time estimation or unusually long-order detection and explain the limitation.

**Prediction-time contract:** specify exactly when the prediction is made. The preferred use case is an estimate made at order release, before picking starts. Only use information genuinely available at that point.

Potential feature groups, subject to actual schema verification:

- Order size and number of requested items.
- Number of distinct products or storage locations.
- Spatial spread of requested pick locations.
- Estimated route distance, only if layout and location data support its calculation.
- Time-of-day, day-of-week or shift indicators, if timestamps support them.
- Historical worker or process summaries, only if they can be computed without using future information.
- Product/location characteristics known before picking.

Do not assume every listed field exists. Maintain a feature-availability table recording each candidate feature, its source columns, calculation, availability time and leakage risk.

## 3.2 Secondary task B — retrieval-level picking-error detection

**Unit of analysis:** one retrieval/picking event.

First determine whether the dataset contains an explicit, trustworthy ground-truth label for an incorrect pick, such as a mismatch between the requested item and the retrieved item, a recorded correction, a rescan, a return-to-shelf event or a validated error flag.

There are two distinct cases:

### Case 1: Ground-truth error labels exist

If verified error labels exist:

- Define precisely what counts as an error.
- Identify the event fields available before an error alert would be generated.
- Build a supervised classification baseline.
- Evaluate precision, recall, F1, PR-AUC and false alerts per 100 retrievals, as appropriate.
- Explain the operational cost of false positives and false negatives.

### Case 2: Ground-truth error labels do not exist

Do not manufacture error labels from long retrieval durations or arbitrary statistical thresholds and then report the resulting agreement as real error-detection accuracy.

Instead:

- Call the task **retrieval anomaly detection** or **suspicious-pick identification**, not verified picking-error detection.
- Establish a defensible statistical tolerance or unsupervised anomaly baseline.
- Investigate whether the dataset contains indirect evidence that can validate a subset of flagged events.
- If no independent validation evidence exists, report anomaly scores and illustrative cases, not supervised error-detection accuracy.
- Clearly state that an anomaly is not proof of an incorrect pick.

Possible anomaly signals may include unusual retrieval duration relative to comparable events, unexpected location transitions, repeated attempts or other patterns, but only when supported by actual fields and operational meaning.

## 3.3 Task C — decision-support simulation

The simulation is the bridge between predictive outputs and the proposed warehouse benefit.

Keep the simulation bounded. It should test a small number of well-defined policies, not attempt to recreate an entire warehouse-management system.

Potential policies to compare, where the data supports them:

1. Historical/original order sequence or a simple reference policy.
2. A basic batching or route heuristic.
3. A risk-aware batching or prioritization policy that uses SHELF predictions.

The simulation must state its assumptions, constraints and inputs. Do not imply that a simulated result is a measured real-world warehouse outcome.

If the dataset does not contain sufficient aisle layout, coordinates, distances, order release times or other required operational information, do not invent a warehouse map or claim to have performed physical route optimization. In that case, narrow the simulation to the operational decision that can be supported by the available data, or report route optimization as a limitation/future extension.

---

# 4. Mandatory first step: dataset and schema audit

Do not begin model development until the data audit is complete.

## 4.1 Inspect all supplied data

Produce a concise data inventory:

- File names, formats and sizes.
- Number of rows and columns per file.
- Grain of each table: order, retrieval event, worker, item, location or other.
- Primary keys and join keys.
- Timestamp columns, timezone and timestamp precision.
- Worker identifiers and number of unique workers.
- Order identifiers and number of unique orders.
- Item/product identifiers.
- Location identifiers and whether physical coordinates or aisle/rack structure are available.
- Due-time, release-time, start-time and completion-time fields, if any.
- Explicit error, correction, mismatch or exception fields, if any.
- Missingness, duplicates and invalid values.
- Label availability and class balance for every proposed target.

Reconcile the proposal's counts (32,634 orders, 122,370 retrieval events and 24 workers) with the actual files. Explain any discrepancy.

## 4.2 Create a target-feasibility matrix

Before choosing algorithms, create a table like this and fill it from the actual schema:

| Proposed task | Required evidence | Present? | Decision |
|---|---|---|---|
| Order completion-time regression | Valid order start and completion timestamps | To verify | Go / no-go |
| Late-order classification | Due time or defensible service threshold plus completion time | To verify | Go / no-go |
| Supervised pick-error detection | Independently recorded error labels | To verify | Go / no-go |
| Retrieval anomaly detection | Event-level features and a defensible reference distribution | To verify | Go / no-go |
| Route-distance simulation | Warehouse layout/location geometry and a distance model | To verify | Go / no-go |
| Workload/fairness analysis | Reliable worker IDs and comparable workload measures | To verify | Go / no-go |

A task that fails its data-feasibility check must be narrowed or explicitly reframed. Do not fill missing evidence with assumptions.

## 4.3 Document data limitations

Identify:

- Whether workers are consistently identifiable.
- Whether each order can be linked to all its retrieval events.
- Whether event ordering is reliable.
- Whether missing events or incomplete orders exist.
- Whether the data represents one warehouse, multiple periods or multiple operating conditions.
- Whether worker IDs can be used for analysis without exposing identities.
- Whether the dataset is representative enough to support the claims being made.

Use pseudonymous worker identifiers in outputs. Do not infer personal characteristics or make unsupported judgments about individual worker ability.

---

# 5. Feature engineering requirements

Build features from verified source fields and preserve a record of how each feature is calculated.

## 5.1 Temporal features

Candidate features:

- Order release hour and day of week.
- Shift or time-period indicators, if shift definitions are available.
- Number of retrieval events per order.
- Inter-event time summaries, if event timestamps support them.
- Historical workload at the time an order is released, if it can be reconstructed without future data.

Do not use completion-derived durations or later events in an order-release prediction.

## 5.2 Spatial features

Candidate features:

- Number of distinct pick locations.
- Spatial spread of locations.
- Estimated distance between consecutive picks.
- Total route distance under an explicitly stated routing assumption.
- Number of aisle or zone transitions, if the layout data supports them.

Use the warehouse's actual coordinate/layout structure if supplied. Explain the distance metric and route assumptions. Euclidean distance is not automatically a valid estimate of walking distance through warehouse aisles.

## 5.3 Order-complexity features

Candidate features:

- Number of requested units.
- Number of distinct SKUs.
- Number of distinct storage locations.
- Distribution of picks across zones.
- Repeated visits to the same location, where meaningful.

Avoid redundant features that encode the target directly.

## 5.4 Worker and productivity features

Candidate features may include historical workload or experience proxies, but:

- Calculate them using only records available before the prediction timestamp.
- Do not use a worker's future performance to predict an earlier order.
- Avoid treating raw worker identity as a measure of productivity.
- Examine whether model errors differ across workers or workload levels.
- Report aggregate fairness and workload distribution, not punitive individual rankings.

## 5.5 Feature documentation

Maintain a feature dictionary with:

| Feature | Source column(s) | Formula/aggregation | Available at prediction time? | Leakage risk |
|---|---|---|---|---|

Every final model feature must have a documented operational interpretation.

---

# 6. Baselines, alternatives and model improvement

The rubric explicitly requires an improvement process and discussion of at least two alternatives. Design experiments that make this visible.

## 6.1 Lateness/completion prediction

A defensible candidate progression is:

### Baseline 0 — simple operational rule

Construct a transparent rule using available operational quantities, for example:

- A constant or historical-average completion time.
- A simple estimate based on order size.
- An order-size plus route-distance rule, if route distance is genuinely available.

Select the simplest rule that reflects the current formulaic approach described in the proposal. Record its formula and assumptions.

### Candidate ML approaches

Compare at least two suitable approaches, selected after the data audit. Possible candidates:

- Regularized linear regression or logistic regression as an interpretable statistical baseline.
- Random Forest or Extra Trees for nonlinear interactions.
- Gradient-boosted decision trees, such as HistGradientBoosting or another suitable implementation.

Do not implement every candidate by default. Prefer a small, fair comparison with enough time for error analysis.

### Improvement beyond the baseline

Investigate one or more meaningful refinements, such as:

- Hyperparameter tuning using validation data.
- Feature engineering that captures spatial/temporal interactions.
- Probability calibration for late-order risk.
- Cost-sensitive threshold selection to balance missed late orders against excessive alerts.
- Quantile or prediction-interval estimation if uncertainty in completion time is operationally useful.

At least one selected refinement must be evaluated against the simpler model. Explain why it is a meaningful improvement beyond the basic course approach.

Do not claim that a more complex model is better unless the held-out results support that conclusion.

## 6.2 Error/anomaly detection

Choose the branch only after verifying label availability.

If labels exist, compare a simple statistical/rule-based baseline with a supervised model. Candidate models may include logistic regression and a tree-based classifier.

If labels do not exist, compare a transparent statistical tolerance baseline with one suitable unsupervised anomaly detector, such as Isolation Forest, only if the feature distribution and sample size make it appropriate.

For every approach, document:

- What constitutes an error or anomaly.
- What data is used to fit the method.
- How thresholds are selected.
- How flagged events are validated.
- What false positives and false negatives mean operationally.

Do not present an anomaly detector as a verified error classifier without independent ground truth.

## 6.3 Alternatives comparison

Maintain a decision table in the project notes:

| Approach | Why considered | Strengths | Limitations | Evidence/result | Decision |
|---|---|---|---|---|---|

Discuss at least two genuine alternatives in the report. A list of model names without trade-off analysis is insufficient.

---

# 7. Experimental design and leakage prevention

This is a high-priority requirement because the data contains multiple related orders, retrieval events and workers.

## 7.1 Define the prediction timestamp

For every target, write down:

- When the prediction is made.
- What is known at that time.
- What information is not yet known.
- When the target outcome becomes observable.

The feature set must respect this information boundary.

## 7.2 Choose a defensible split

Do not automatically use a random row-level split.

Consider the data-generating process:

- For predicting future warehouse orders, a chronological split is generally more representative.
- If the same order has multiple retrieval-event rows, all events belonging to an order must remain in one partition for event-level evaluation when the task requires generalization to unseen orders.
- If the claim is generalization to unseen workers, use a worker-held-out experiment. Do not claim worker generalization from a random split containing the same workers in train and test.
- If there are repeated observations over time, inspect whether near-duplicate or overlapping records can cross partitions.

Choose the primary split to match the intended deployment claim. A secondary split may test a different generalization question if time permits.

## 7.3 Preprocessing controls

- Fit imputers, scalers, encoders, feature selectors and other learned transformations on training data only.
- Apply fitted transformations to validation and test data without refitting.
- Do not use test data to choose thresholds or hyperparameters.
- Keep the final test set untouched until model selection is complete.
- Record random seeds and split boundaries.
- Report the split strategy and its rationale.

## 7.4 Avoid target leakage

Examples of potentially leaked fields for an order-release prediction include:

- Actual completion timestamp.
- Actual total picking duration.
- Number of retrieval events only known after completion.
- Error/correction events discovered after the prediction.
- Final route or distance computed from the completed execution, if not known at release.

These fields may be useful for constructing targets or retrospective analysis, but must not enter a model that claims to predict at order release.

For event-level detection, define the alert time and exclude fields recorded only after the suspected error has been discovered.

---

# 8. Evaluation plan

Metrics must match the task and operational consequences. Report actual measured values only.

## 8.1 Completion-time regression

Possible metrics:

- MAE as the primary easily interpretable measure.
- RMSE to penalize large timing errors.
- R-squared as a supplementary measure, not the only measure.

Report the units (seconds/minutes) and compare against the simple rule baseline.

If order lateness is the actual target, also report late-order classification metrics at the selected threshold.

## 8.2 Late-order risk classification

Possible metrics:

- Precision.
- Recall.
- F1-score.
- PR-AUC, particularly if late orders are uncommon.
- Confusion matrix.
- Calibration/reliability assessment if probabilities are used.

Explain the trade-off between missed late orders and false alerts. Select the operational threshold using validation data and a stated rationale.

## 8.3 Picking-error or anomaly detection

If true labels exist, report:

- Precision, recall and F1.
- PR-AUC where appropriate.
- Confusion matrix.
- False alerts per 100 retrieval events.

If true labels do not exist, do not report conventional supervised classification accuracy. Instead report defensible anomaly-ranking/inspection results and explicitly state the lack of ground truth.

## 8.4 Operational simulation

Define metrics precisely:

| Dimension | Possible definition |
|---|---|
| Walking distance | Sum of estimated route lengths across simulated picks/orders |
| Workload balance | Standard deviation or coefficient of variation of assigned workload across workers |
| Throughput | Completed orders per simulated time unit |
| Operational fairness | A defined measure of workload allocation disparity, with its assumptions |
| Lateness | Number or proportion of orders completed after the defined deadline, if deadlines exist |

Use the same orders, layout assumptions, capacity assumptions and simulation horizon when comparing policies.

Report baseline and proposed-policy results side by side. Include the assumptions that materially affect results.

A lower walking distance does not automatically imply higher throughput or fairer workload. Report trade-offs rather than hiding them in one aggregate score.

---

# 9. Decision-support and simulation design

The proposal promises to integrate predictive insights into order batching and route optimization. Demonstrate this link with a small controlled experiment.

## 9.1 Establish the reference policy

Use the actual historical sequence or a clearly stated simple heuristic as the reference. Do not label a policy “current warehouse practice” unless the dataset or project documentation establishes that it represents current practice.

## 9.2 Define the proposed policy

A feasible candidate is a risk-aware order-prioritization or batching heuristic that uses the model's predicted completion-time or late-order risk.

Specify:

- What orders are eligible to be batched.
- What compatibility constraints apply.
- How priority is calculated.
- How ties are broken.
- What capacity or worker constraints are assumed.
- How routes are calculated.
- What happens when an order is flagged as risky or an event is flagged as suspicious.

Do not silently assume that workers can be reassigned, orders can be split, or arbitrary orders can be combined.

## 9.3 Run a controlled comparison

At minimum, compare:

1. A simple reference policy.
2. The proposed risk-aware policy.

If route information is adequate, include a basic route heuristic and compare it against a route-aware alternative.

Use identical scenario inputs and constraints. Report the results and limitations of the simulation.

## 9.4 Keep simulation claims honest

Use phrases such as:

- “The simulation estimates…”
- “Under the stated routing and capacity assumptions…”
- “The proposed policy reduced estimated distance in the tested scenarios…”

Do not write:

- “The warehouse will reduce walking distance by X%”
- “Throughput increased in the warehouse”
- “The system prevents picking errors”

unless those outcomes were directly measured in a real operational deployment.

---

# 10. Fairness and responsible use of worker data

The proposal explicitly includes fair-productivity features and operational fairness. Define these carefully.

- Distinguish workload equality from productivity equality.
- Account for differences in assigned order complexity before comparing worker workloads.
- Prefer aggregate measures of workload distribution over raw worker rankings.
- Do not infer worker skill, motivation or negligence from retrieval time alone.
- Check whether the model systematically overpredicts duration or flags anomalies more often for particular workers or workload groups.
- Treat worker identifiers as pseudonymous.
- Explain that observational data may reflect assignment practices, layout differences or other confounders rather than individual performance.

If the data cannot support a defensible fairness analysis, state this limitation rather than manufacturing a fairness score.

---

# 11. Required project artifacts and experiment tracking

Maintain these artifacts as the project develops:

1. `data_audit.md` — data inventory, schema, row counts, target feasibility and data limitations.
2. `feature_dictionary.md` — feature definitions, source fields, availability time and leakage checks.
3. `experiment_log.csv` or equivalent — model, features, split, hyperparameters, metrics and notes for every run.
4. `baseline_results` — reproducible results for business-rule/statistical baselines.
5. `model_comparison` — comparable results for the selected candidate models.
6. `error_analysis.md` — examples and patterns of prediction/detection failures.
7. `simulation_assumptions.md` — policy definitions, routing assumptions, constraints and scenario design.
8. `README.md` — environment setup, dataset setup and commands to reproduce results.
9. Final report source and presentation source.
10. Final ZIP containing the required source files.

Do not place sensitive data, credentials or unnecessary raw datasets in the submission archive.

---

# 12. Recommended implementation sequence

Follow this order. Do not skip feasibility checks to begin model training quickly.

## Phase 1 — Data feasibility and task definition

Deliverables:

- Data inventory and schema.
- Reconciliation of dataset counts.
- Target-feasibility matrix.
- Prediction-time definitions.
- Initial leakage-risk register.
- Decision on whether lateness, completion-time prediction and error detection are actually supportable.

**Gate:** Do not implement supervised late-order or error classification until valid labels can be constructed and verified.

## Phase 2 — Baselines and exploratory analysis

Deliverables:

- Data-quality report.
- Target distributions and class balance.
- Exploratory plots relevant to order complexity, retrieval duration, time and spatial patterns.
- Business-rule/statistical baseline.
- Initial evaluation protocol.

## Phase 3 — Predictive modelling

Deliverables:

- A simple interpretable ML baseline.
- At least one meaningful alternative.
- A refined model or technique that goes beyond the basic course solution.
- Validation-based model/threshold selection.
- Held-out test results.
- Error analysis.

Keep the number of models small enough to allow meaningful analysis.

## Phase 4 — Retrieval anomaly/error analysis

Deliverables:

- Verified decision on label availability.
- Supervised error model or clearly labelled anomaly-detection branch.
- Baseline comparison.
- Validation strategy and representative flagged cases.
- Limitations and false-alert analysis.

This component must not undermine the quality of the primary prediction experiment. If the data does not support it, narrow the claim rather than fabricate labels.

## Phase 5 — Operational simulation

Deliverables:

- Explicit reference policy.
- Explicit proposed policy.
- Documented routing/batching assumptions.
- Controlled comparison.
- Distance, workload, throughput and fairness results where measurable.
- Sensitivity/limitations discussion.

If the data lacks the necessary fields, reduce the scope and document why.

## Phase 6 — Reporting and handoff

Deliverables:

- Four-page report plus references, using the course template.
- 3.5-minute presentation.
- Reproducible source code and README.
- Verified ZIP archive.

---

# 13. Report-writing instructions specific to SHELF

The report must follow the course template and stay within four pages, excluding references.

## Abstract — maximum 200 words

Describe:

- Footwear warehouse picking and its operational consequences.
- The precise prediction/detection problem actually supported by the data.
- The dataset, using verified counts.
- The baseline and improved ML approach.
- The evaluation and principal measured result, once available.

Do not claim error detection, lateness prediction or route optimization if the dataset does not support those tasks.

## Introduction

Explain:

- Why warehouse picking duration, errors and delayed orders matter.
- Why simple item-count/distance rules may be insufficient.
- The precise SHELF problem statement.
- The intended user and decision supported by the model.
- The project objectives and scope.

Avoid unsupported statements such as “huge datastores” unless the dataset scale justifies the wording. The supplied proposal describes 32,634 orders and 122,370 retrieval events; characterize that accurately.

## System Design

Explain:

- Dataset grain and verified fields.
- Target definitions and prediction timing.
- Temporal/spatial/order-complexity features.
- Leakage controls and data split.
- Business-rule/statistical baseline.
- At least two alternative approaches.
- Selected ML method and the improvement beyond the baseline.
- Error/anomaly detection branch and label limitations.
- Simulation policy and assumptions, if implemented.

Report algorithmic decisions, not routine library names. Include important hyperparameters and mathematical details where they help explain the method.

## Results

Present:

- Baseline versus candidate/improved model results.
- Appropriate metrics and units.
- Error analysis and limitations.
- Detection results only if independently evaluable.
- Simulation comparisons, clearly labelled as simulated.
- Trade-offs across lateness, distance, workload, throughput and fairness.

Use readable figures/tables with captions. Interpret results; do not merely list scores.

## Concluding Remarks

State:

- What SHELF demonstrated.
- Which objectives were achieved.
- Whether the ML approach improved on the baseline.
- What the simulation did and did not establish.
- The most important data and methodological limitations.
- The next practical step.

---



Do not spend presentation time listing every feature or every model attempted. Focus on the engineering decision, technical contribution and evidence.



---

# 15. End-to-end implementation: notebooks plus reusable Python code

## 15.1 Required project form

SHELF should be implemented as a **reproducible end-to-end Python ML engineering project**, not as a collection of disconnected notebooks.

Notebooks are required/appropriate for exploration, experimentation, visualization and communicating analytical findings. They must not be the only place where the final pipeline exists.

The reusable implementation should make it possible to run the supported workflow from raw or prepared warehouse data through preprocessing, feature generation, model training/inference, evaluation and (where data permits) operational simulation.

**End-to-end does not mean production deployment.** The course rubric requires source-code submission and technical evaluation; it does not explicitly require a deployed web application, dashboard, API, cloud service or production warehouse-management system. Do not spend time building these unless the core project is complete and there is a clear benefit.

## 15.2 Target architecture

Implement the following logical stages, only where supported by the verified data:

```text
Warehouse source data
        |
        v
Data ingestion and validation
        |
        v
Cleaning, joins and preprocessing
        |
        v
Temporal / spatial / order / workload features
        |
        +------------------------------+
        |                              |
        v                              v
Order-level target                Retrieval-level target
completion-time / lateness        verified error labels or
(as data permits)                 anomaly formulation
        |                              |
        v                              v
Business-rule baseline            Statistical baseline
        |                              |
        v                              v
ML model comparison               ML / anomaly comparison
        |                              |
        v                              v
Evaluation and error analysis     Evaluation / validation
        |                              |
        +---------------+--------------+
                        |
                        v
             Operational decision layer
             prioritization / batching /
             route simulation (if feasible)
                        |
                        v
             Results, plots and report
```

The order-level and retrieval-level branches must remain distinct where their units, targets or prediction times differ. Join their outputs only through a documented and valid relationship.


## 15.4 Responsibilities: notebooks versus Python modules

| Work | Notebook role | Reusable Python role |
|---|---|---|
| Data audit and exploration | Inspect distributions, missingness and patterns; show plots | Reusable loading and validation functions |
| Feature engineering | Experiment with candidate features and visualize relationships | Final feature transformations with consistent train/inference behaviour |
| Baselines | Compare baseline assumptions and inspect results | Reusable baseline implementations |
| Model experiments | Record experiments and compare outcomes | Training and prediction functions/pipelines |
| Evaluation | Present tables, plots and error analysis | Reusable metric and evaluation functions |
| Simulation | Explore scenarios and visualize comparisons | Reusable policy/simulation implementation |
| Final execution | Analysis and interpretation | Integrated pipeline entry point |

Avoid duplicating important logic in notebooks. Once a transformation or model workflow is selected, move the reusable implementation into `src/` and import it into the notebook.

## 15.5 Integrated pipeline

Provide a clear entry point, such as `src/shelf/pipeline.py` or a small command-line script, that orchestrates the implemented workflow.

At minimum, the supported primary task should be runnable in a documented sequence:

1. Load the specified dataset.
2. Validate expected columns and data types.
3. Construct the target and apply the agreed split.
4. Fit preprocessing using training data only.
5. Generate features consistently.
6. Train the baseline and selected model(s).
7. Evaluate on the held-out test set.
8. Save metrics and relevant prediction outputs.
9. Generate the principal result figures.

If the simulation is implemented, provide a separate documented command or function to run it using the selected model outputs and stated assumptions.

Do not require the user to execute notebook cells manually in an undocumented order to reproduce the main results.

## 15.6 Reproducibility and software quality

- Use configurable paths and settings rather than machine-specific absolute paths.
- Keep raw data separate from processed data and generated outputs.
- Do not commit large raw datasets unless their licence and submission requirements permit it.
- Fit all learned preprocessing on training data only.
- Record random seeds, split boundaries, model configurations and dependency versions.
- Save evaluation metrics and model artefacts with enough metadata to identify the experiment that produced them.
- Keep training, inference and evaluation logic distinct.
- Add lightweight tests for important transformations, target construction, leakage-sensitive logic and simulation constraints.
- Include clear error messages when required columns or files are missing.
- Avoid unnecessary abstraction, elaborate frameworks or infrastructure that do not improve the course deliverable.

## 15.7 Optional user interface

A small Streamlit dashboard may be considered only after the core pipeline, evaluation and simulation are working.

Potential dashboard views, if supported by the data, include:

- Order completion-time estimates or late-order risk.
- Retrieval anomaly flags or verified error alerts.
- Comparisons between reference and proposed simulated policies.
- Estimated route distance and batching outcomes.
- Aggregate workload distribution.

The dashboard is an optional demonstration layer, not a substitute for the ML work. Do not build it at the expense of rigorous target construction, leakage control, model comparison, error analysis or reproducibility.

## 15.8 README and handoff

The README must explain:

- What SHELF does and what it does not claim to do.
- Dataset source, access instructions and expected file placement.
- Environment setup and dependencies.
- How to run the data audit.
- How to reproduce the primary training/evaluation pipeline.
- How to run the simulation, if implemented.
- Where metrics, plots and model artefacts are saved.
- Known limitations and unsupported components.



# 16. Agent decision rules
0. Use https://github.com/felilama/warehouse-picking-optimization- for reference and inspiration, approach, and structure. However, use easy to understand variable names easy for students to understand. Also use comments that explain decisions well.
1. **Preserve the selected project.** Do not replace SHELF with another topic.
2. **Verify before assuming.** Never invent schema fields, deadlines, error labels, aisle coordinates, worker shifts or operational constraints.
3. **Resolve target feasibility first.** If the data cannot support a proposed target, explain why and propose the smallest defensible reframing.
4. **Separate prediction levels.** Do not mix order-level and event-level rows or labels without a clear aggregation/join design.
5. **Enforce prediction-time validity.** Every feature must be available at the time the model is claimed to make its prediction.
6. **Keep the primary task strong.** Do not let secondary error detection or simulation consume the time needed for a sound prediction experiment.
7. **Use alternatives meaningfully.** Compare a small number of technically justified methods and record evidence.
8. **Demonstrate a real improvement.** The refined method must target a known limitation and be evaluated against a baseline.
9. **Do not overclaim.** Distinguish measured data outcomes, derived labels, anomaly flags and simulated outcomes.
10. **Treat fairness carefully.** Do not equate raw retrieval speed with worker productivity or fairness.
11. **Prefer interpretable engineering decisions.** Explain the purpose and consequences of each major design choice.
12. **Ask before irreversible assumptions.** When a missing dataset fact changes the target, model, split or simulation, surface the issue to the team instead of silently deciding.
13. **Optimize for the course rubric.** A focused, technically rigorous and clearly evaluated project is better than an ambitious but weakly validated system.

---

# 17. SHELF project readiness checklist

## Problem and data
- [ ] The engineering problem and intended user are clearly stated.
- [ ] Dataset counts are verified against the files.
- [ ] Data grain, keys and relationships are documented.
- [ ] Order completion-time target is feasible and precisely defined, or reframed.
- [ ] A genuine late-order label/threshold exists before claiming lateness classification.
- [ ] Picking-error labels are verified before claiming supervised error detection.
- [ ] Route/layout information is verified before claiming route optimization.
- [ ] Data limitations and assumptions are documented.

## Modelling
- [ ] Prediction timestamp and feature availability are defined.
- [ ] Leakage-prone features are excluded.
- [ ] Temporal/spatial features have clear definitions.
- [ ] A business-rule/statistical baseline is implemented.
- [ ] At least two alternatives are compared.
- [ ] A meaningful beyond-course improvement is implemented and evaluated.
- [ ] Train/validation/test splitting matches the intended generalization claim.
- [ ] Test data is not used for tuning or threshold selection.
- [ ] Results include suitable metrics and error analysis.

## Error detection and operational application
- [ ] Error detection is supervised only if valid labels exist.
- [ ] Otherwise, anomaly detection is named and evaluated honestly.
- [ ] The simulation has an explicit reference policy and proposed policy.
- [ ] Batching, route and capacity assumptions are documented.
- [ ] Simulated outcomes are not presented as real operational measurements.
- [ ] Workload balance and fairness have explicit definitions.
- [ ] Trade-offs are reported rather than hidden.


