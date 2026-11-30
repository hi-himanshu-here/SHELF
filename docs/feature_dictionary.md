# SHELF — Feature Dictionary

Grain: **one row per customer order**. Target and all features are computed from
the raw tables and are available **at order release** (before picking starts),
with the one documented exception noted below.

## Target

| Target | Source | Formula | Units |
|---|---|---|---|
| `route_distance_m` | Storage_Location coords + per-order pick locations | aisle-aware Manhattan tour from depot through all pick locations and back (see `geometry.py`) | metres |

**Why this target:** the dataset has no completion time or deadline, so lateness
cannot be measured. Route distance is a geometry-grounded measure of picking
*effort* that is useful for batching/prioritisation and feeds the simulation.

## Features

| Feature | Source column(s) | Formula / aggregation | Available at release? | Leakage risk |
|---|---|---|---|---|
| `num_lines` | Customer_Order | count of order lines | Yes | none |
| `num_units` | Customer_Order `quantity (units)` | sum over lines | Yes | none |
| `num_distinct_skus` | Customer_Order `Reference` | nunique | Yes | none |
| `num_distinct_locs` | wave→location map | nunique locations | Yes (layout known) | low — derived from storage map, not execution |
| `num_distinct_aisles` | location prefix | nunique aisle letters | Yes | low |
| `num_distinct_sizes` | Customer_Order `Size (US)` | nunique | Yes | none |
| `spatial_spread` | Storage coords | mean distance of stops from centroid | Yes | low |
| `frac_class_a/b/c` | Product `ABCCOD` | share of lines per ABC class | Yes | none |
| `release_hour` | Customer_Order `creationDate` | hour of timestamp | Yes | none |
| `release_dayofweek` | Customer_Order `creationDate` | weekday of timestamp | Yes | none |

## Columns kept but NOT used as model features

| Column | Why kept | Why not a feature |
|---|---|---|
| `operator` | fairness / workload analysis only | risks encoding worker identity as "productivity"; also a routing outcome |
| `wave_number` | join key, simulation grouping | identifier, not predictive |
| `creation_date` | chronological split | raw timestamp, not a feature |
| `loc_coverage` | data-quality diagnostic | tells us join completeness, not order effort |

## Leakage controls

- The SKU→location map is built from the storage layout, which is fixed and
  known before an order is picked — it is not "future" execution data.
- Operator is deliberately excluded from the model (used only for the fairness
  view) so the model cannot learn per-worker speed as a shortcut.
- All scalers/encoders are fit on the training split only (see `models.py`).


---

## Update: release-time vs. location-aware feature groups

A data check revealed that **94.9% of SKUs are stored in multiple locations**
(median 43 per SKU; 42% of (wave, SKU) pairs resolve to >1 location). So at
**order release**, knowing *what* was ordered does **not** determine *where* it
will be picked — the pick locations, and therefore the true route distance, are
genuinely unknown until picking is planned.

This splits the features into two honest groups:

**Composition features — known at order release (the headline model).**
`num_lines, num_units, num_distinct_skus, num_distinct_sizes, frac_class_a/b/c,
release_hour, release_dayofweek`. A model using only these makes a *genuine
forecast* of picking effort, usable for batching/prioritisation decisions before
a route exists. This is SHELF's operational model (release-time MAE ≈ 930 m).

**Location-derived features — known only after pick planning (oracle ceiling).**
`num_distinct_locs, num_distinct_aisles, spatial_spread`. These essentially
encode the answer, so a model using them is an upper-bound reference, not a
deployable release-time predictor (ceiling MAE ≈ 727 m).

**Why this matters:** the earlier single-feature-set framing let the model "see"
the resolved locations, making the prediction near-deterministic and ML
redundant. Separating the groups is what makes the prediction a real,
value-adding forecast — and quantifies, via the 930→727 gap, what the unresolved
locations cost. The code exposes both sets as
`features.RELEASE_TIME_FEATURES` and `features.FEATURE_COLUMNS`.
