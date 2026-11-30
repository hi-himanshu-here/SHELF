# SHELF — Simulation Assumptions (Task C)

The simulation estimates how much walking distance a smarter pick route could
save. It is a **what-if estimate under stated assumptions**, not a measured
real-warehouse outcome.

## Policies compared

| Policy | Definition |
|---|---|
| **As recorded** (reference) | Visit each order's pick locations in the sequence given by `orderToCollect` — a proxy for current practice. |
| **Nearest-neighbour** (proposed) | Greedily reorder each order's stops to always walk to the closest next location. A classic routing heuristic. |

Both policies pick the **same orders**, the **same set of locations**, under the
**same distance model** — only the visiting order differs. This isolates the
effect of routing.

## Distance model

- Aisle-aware Manhattan distance (`geometry.pair_distance`): within an aisle,
  walk directly in X; between aisles, return to the main corridor (X = 66),
  travel in Y, and enter the target aisle.
- Every tour starts and ends at the **depot** = (corridor X, minimum Y) — the
  warehouse entrance on the main corridor.
- Locations without coordinates (a few special expedition/receiving zones, ~2%
  of codes) are skipped.

## Constraints and simplifications

- One picker completes one order (no order splitting, no multi-order batching in
  this version — a natural future extension).
- No congestion, no vertical (z / shelf-height) travel time.
- `orderToCollect` is assumed to reflect the recorded collection sequence.

## Metrics reported

| Metric | Definition |
|---|---|
| total distance (recorded / optimised) | sum of tour distances across simulated orders, metres |
| estimated saving % | (recorded − optimised) / recorded |
| mean saving per order | average per-order distance reduction, metres |
| workload CV across operators | std/mean of total optimised distance per operator (lower = more balanced) |

## Honest reading of results

The nearest-neighbour policy reduces **estimated** walking distance by roughly
**5–6%** on the simulated sample. This is a routing-only effect on recorded
orders; it does **not** claim a real throughput or cost change, and a lower
distance does not automatically imply faster service or fairer workload — those
are reported separately.


---

# Extension: Multi-order batching

Routing one order at a time forces one depot round-trip per order. Real
warehouses batch several orders into a single pick trip. The dataset already
groups orders into **waves** (mean ~5 orders / ~13 picks per wave, almost always
one operator), so a wave is a data-supported batch unit — we are not inventing
batches or a capacity limit.

## Three policies compared (same orders, same distance model)

| Policy | Definition |
|---|---|
| **Single-order** | each order is its own depot round-trip (the original baseline) |
| **Wave batched (as recorded)** | all orders in a wave picked in ONE trip, recorded stop order |
| **Wave batched + routing** | one trip, stops reordered nearest-neighbour |

## Results (6,000-wave sample)

| Policy | Total distance (km) |
|---|---|
| Single-order | 86,543 |
| Wave batched | 52,201 |
| Wave batched + routing | 38,100 |

Decomposition of the saving:
- **Batching (fewer depot trips): ≈ 40%**
- **Routing within the batch: ≈ 27%** (of the already-batched distance)
- **Total: ≈ 56%** vs. single-order picking

## Honest reading

Batching delivers the larger share of the saving, and it is the policy lever a
warehouse actually controls. The 56% figure is an **estimate** under the stated
aisle-aware distance model and the assumption that a wave is picked as one trip
by one picker. It is not a measured deployment outcome, and it ignores cart
capacity limits and congestion — natural next refinements.
