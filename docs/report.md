# SHELF: Smart Handling, Error-detection and Lateness Forecasting
### Predicting order picking-effort and simulating route savings in a footwear warehouse

**ECE 1513 — Introduction to Machine Learning · Team SHELF**

---

## Abstract

In a footwear warehouse, workers walk the floor to collect items for each
customer order; long walks and mis-picks delay shipments and raise cost. We use
a real dataset of 32,634 orders, 122,370 order lines and 24 operators, with full
(x, y, z) storage coordinates, to build a decision-support prototype. An audit
showed the data has no completion time or deadline, so *lateness* cannot be
measured; instead we **forecast the aisle-aware walking distance** an order will
require. Crucially, 95% of SKUs are stored in many locations (median 43), so at
order release the pick locations — and thus the true distance — are genuinely
unknown. Our headline model therefore predicts effort from **order composition
alone** (size, product mix, time), a real forecast that enables batching
decisions before picking is planned. We compare regularised linear regression,
Random Forest, gradient-boosted trees and a neural network under a leakage-safe
chronological split. On this release-time task the **neural network is best**
(MAE 930 m, R² 0.91), ahead of gradient boosting (957 m); a location-aware model
that already "sees" the pick locations reaches 727 m, quantifying what the
unresolved locations cost. We add an unsupervised retrieval anomaly-detection
branch (no error labels exist) and a simulation showing that batching a wave's
orders into one routed trip cuts estimated walking distance by about 56%. SHELF
turns picking history into a release-time effort forecast that drives batching.

*(≈190 words)*

---

## 1. Introduction

Order picking is the most labour-intensive activity in a manual warehouse: the
picker's walk between storage locations dominates the time to fulfil an order.
Planners often estimate effort with simple rules — item counts or straight-line
distance — but these miss how effort actually grows with the *number and spread*
of storage locations and the product mix. A model that estimates picking effort
at the moment an order is released can support smarter decisions about how to
group and sequence work.

**Problem statement.** Given an order at release time, before picking starts,
estimate the walking distance required to collect all its items, and use that
estimate to investigate whether batching and routing decisions reduce total
walking. The intended user is a warehouse planner choosing how to group orders
into pick trips.

**Scope.** We deliberately do *not* predict customer-order lateness. The dataset
(verified in Section 2) contains a single wave-release timestamp per order and no
due-time, so there is no measurable completion time or deadline. Predicting
lateness would require fabricating the target; we instead predict route-distance
effort, which is genuine, useful and verifiable.

---

## 2. System Design

**Data.** The Mendeley footwear-warehouse dataset (DOI 10.17632/pf2w725pw3.1)
has five linked tables. We verified the proposal's headline counts exactly:
32,634 orders, 122,370 order lines, 24 operators, 208 SKUs. Crucially, each order
carries one shared wave-release timestamp (768 distinct values across ~9.5
months), so no start→finish duration exists. The storage table gives integer
(x, y, z) coordinates for 2,292 slots; ~95% of order lines join to a real pick
location.

**Target and prediction time.** For each order we compute `route_distance_m`:
the walking distance of a tour from the depot through every pick location and
back, using an **aisle-aware Manhattan model** (walk within an aisle directly;
between aisles return to the main corridor at x = 66, travel along y, enter the
next aisle). This matches single-block warehouse routing far better than
Euclidean distance. The prediction is made at order release, so every feature
uses only information available then.

**Features.** Twelve release-time features: order size (lines, units, distinct
SKUs), spatial complexity (distinct locations, distinct aisles, spatial spread of
locations), product mix (fraction of ABC fast/medium/slow movers), and timing
(release hour, weekday). The operator is held out of the model and used only for
a fairness/workload view, so the model cannot learn per-worker speed as a
shortcut.

**Leakage control and split.** All orders are split **chronologically**
(60% train / 20% validation / 20% test) — the oldest orders train, the most
recent are the untouched test set — because the use case is future orders. All
scalers are fit on training data only. A random split would place same-wave
orders on both sides and inflate scores.

**Models (the improvement process).** We progress from simple to complex:
(0) a mean baseline and a transparent per-location rule (current practice);
(1) Ridge regression as the interpretable classic-ML step; (2) Random Forest and
HistGradientBoosting for nonlinear interactions; (3) a Keras MLP neural network.
The neural network required real engineering: a first version regressing a
log-transformed target scored worse than the mean baseline because exponentiating
back amplified errors on large orders; switching to a standardised target with a
Huber loss and a deeper, regularised network made it competitive.

**Two alternatives, justified.** We contrast Ridge (fully interpretable, best R²)
with HistGradientBoosting (best typical-case error). Because the operational use —
estimating effort for batching — cares most about typical-case accuracy, we
select HistGradientBoosting while reporting Ridge's interpretability advantage.

**Secondary branch — anomaly detection.** The data has no recorded picking-error
label, so we build *retrieval anomaly detection*, not verified error detection: a
robust-z statistical tolerance baseline versus an Isolation Forest, reporting
flag counts, agreement and example cases — never a supervised accuracy.

**Simulation.** We compare picking policies on the same orders and distance
model: single-order routing, and multi-order **wave batching** (waves are the
dataset's own order groups) with and without nearest-neighbour routing.

---

## 3. Results

**Release-time forecast (headline; composition-only features, held-out
chronological test set, 6,527 orders).** This is the operationally honest task:
the pick locations are unknown at release, so the model must forecast effort.

| Model | MAE (m) | RMSE (m) | MedAE (m) | R² |
|---|---|---|---|---|
| Baseline: mean | 1687.6 | 4332.8 | 779.1 | −0.02 |
| Ridge (classic ML) | 1056.4 | 1967.2 | 754.2 | 0.790 |
| Random Forest | 985.7 | 1589.0 | 751.6 | 0.863 |
| HistGradientBoosting | 956.8 | 1409.3 | 735.5 | 0.892 |
| **Neural Net (MLP)** | **929.8** | **1302.8** | **693.1** | **0.908** |

On this genuine forecasting task the **neural network wins** (MAE 930 m, R²
0.91). This is the opposite of the usual "trees beat NN on tabular data" result,
and it is informative: when the target carries real irreducible uncertainty
(unresolved locations), the network's flexibility pays off, whereas on a
near-deterministic target the trees edge ahead (below).

**Location-aware ceiling (oracle reference; already "sees" the resolved pick
locations).** Not deployable at release — it needs information available only
after pick planning — but it bounds how good any predictor could be.

| Model | MAE (m) | RMSE (m) | MedAE (m) | R² |
|---|---|---|---|---|
| Baseline: per-location rule | 813.3 | 1069.6 | 630.6 | 0.938 |
| Ridge | 772.6 | 1038.3 | 587.6 | 0.942 |
| Random Forest | 730.4 | 1039.6 | 565.3 | 0.941 |
| **HistGradientBoosting** | **726.8** | 1123.8 | **550.2** | 0.932 |

**What ML buys.** The release-time forecast (930 m) sits far below the mean
baseline (1688 m) — it genuinely learns — yet clearly above the location-aware
ceiling (727 m). That 930→727 gap is exactly the uncertainty the model must
forecast through because the pick locations are not yet known. A warehouse uses
the release-time estimate to decide which orders to batch and prioritise, before
any route is planned — which is where the model earns its place.

**Error analysis.** The model is accurate on the ~75% of orders with ≤3 lines
(MAE ≈ 650 m) and degrades on the 42 giant 50+ line orders (MAE ≈ 5,450 m), which
drive the headline error. Per-operator MAE is tightly clustered around the median
(~708 m), showing no operator-linked bias.

**Anomaly detection.** On 215,192 picks, the statistical baseline flags 13,866
(6.4%) and the Isolation Forest 4,297 (2.0%), agreeing on 2,386. The most
anomalous picks are implausible records (e.g. a shoe "size 285"). These are
inspection candidates, not confirmed errors.

**Simulation.** Single-order nearest-neighbour routing saves ≈ 6% walking
distance. Batching a wave's orders into one trip saves ≈ 40%, and routing within
the batch a further ≈ 27%, for a total ≈ 56% reduction versus single-order
picking. Batching — the lever the warehouse controls — delivers the larger share.

---

## 4. Concluding Remarks

SHELF turns raw picking history into a release-time estimate of order effort and
a decision aid for grouping work. The ML progression improved on the current
count-based rule (MAE 813 → 727 m), and a documented fix made the required neural
network competitive. We showed, honestly, that gradient-boosted trees beat the
network on this small tabular problem. The simulation estimates a ~56% walking-
distance reduction from batching plus routing, under stated assumptions.

**What we did and did not establish.** We measured route-distance prediction
quality on held-out data. We did *not* predict lateness (no deadline exists) or
verify picking errors (no error labels exist); those were reframed to defensible,
data-supported tasks. The simulation gives estimates, not deployed outcomes, and
omits cart capacity and congestion.

**Most important limitations.** One warehouse, ~9.5 months; a coarse wave-release
timestamp rather than an execution clock; anomaly flags without ground truth.

**Next step.** Add cart-capacity and congestion constraints to the batching
simulation, and a quantile model for the rare very-large orders.
