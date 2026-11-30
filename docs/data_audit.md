# SHELF — Data Audit

**Dataset:** Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company
**Source:** Mendeley Data, DOI 10.17632/pf2w725pw3.1 (published 24 Dec 2024)
**Audited:** against the actual extracted files in `data/raw/…`
**Status:** Phase 1 complete. Target feasibility resolved below.

---

## 1. File inventory

| File | Format | Rows (data) | Cols | Grain |
|---|---|---|---|---|
| `Customer_Order.csv` | `;`-separated | 122,370 | 9 | one **order line** (order × item × size) |
| `Picking_Wave.csv` | `;`-separated | 215,192 | 6 | one **pick line** within a wave |
| `Product.csv` | `;`-separated | 208 | 3 | one product (SKU) |
| `Storage_Location.csv` | `,`-separated | 2,292 | 5 | one storage slot + (x,y,z) coordinates |
| `Support_Points_Navigation.csv` | `;`-separated | 44 | 2 | navigation waypoints (depots/corners) |
| `Random/Class_Based/Dedicated/Hybrid_Storage.csv` | mixed | ~2,300 | 20 | storage-assignment strategy maps |
| `Full layout.dwg`, `Layout_Z*.pdf/.svg` | CAD/vector | — | — | warehouse layout drawings |
| `Order_Picking_dataset.ipynb` | notebook | — | — | authors' loading example |

**Note on separators:** most tables use `;`; `Storage_Location.csv` uses `,`. String columns carry trailing-whitespace padding from the WMS export and must be stripped before joining.

## 2. Reconciliation with the proposal

| Proposal claim | Actual | Verdict |
|---|---|---|
| 32,634 orders | 32,634 unique `orderNumber` | ✅ exact |
| 122,370 retrieval events | 122,370 rows in `Customer_Order.csv` | ✅ exact (these are **order lines**, not timed pick events) |
| 24 workers | 24 unique operators in `Customer_Order.csv` (22 in Picking_Wave) | ✅ (minor cross-table gap) |
| 208 SKUs | 208 products | ✅ exact |

The headline counts are trustworthy. **But the phrase "retrieval events" is misleading:** a row is an order line, and every line of an order shares one single timestamp.

## 3. The decisive finding: timestamp granularity

- `creationDate` parses cleanly for all 122,370 rows, range **2023-01-05 → 2023-10-19**.
- There are only **768 distinct timestamps**, at **minute** resolution.
- **Every order has exactly ONE distinct timestamp** (`orders with >1 distinct timestamp: 0`).
- **Every wave has exactly ONE distinct timestamp** too.
- A single timestamp is shared by a median of **27 orders** (up to 594) — it is effectively a **wave-release / batch marker**, not an event clock.

**Consequence:** there is **no order start→completion duration** in the data. There is no completion timestamp, no picking duration, no per-pick time, and no due-time / SLA field.

## 4. Error / correction fields

Columns available:
- `Customer_Order`: codCustomer, orderNumber, orderToCollect, Reference, Size (US), quantity (units), creationDate, waveNumber, operator
- `Picking_Wave`: waveNumber, reference, Size (US), quantityToPick (units), locations, operator

There is **no** error flag, mismatch field, rescan, correction, or return-to-shelf event. No ground truth for picking errors exists.

## 5. Layout / geometry (good news)

- `Storage_Location.csv` gives integer **(x, y, z)** coordinates for 2,292 slots.
- After whitespace stripping, **1,199 of 1,221** distinct wave locations (and 1,199/1,205 shelf-level, i.e. 2-dash, locations) match a storage slot. Only **6 shelf-level + 16 aisle-level** locations are unmatched (special zones: `EX-*` expedition, `RC-*` receiving, `C-0xx` aisle-level). → usable coordinate coverage ≈ **98%** of shelf picks.
- `Support_Points_Navigation.csv` gives 44 waypoints (depots, aisle corners) for routing.
- Four storage-strategy files (Random/Class-Based/Dedicated/Hybrid) support comparing assignment policies.

→ **Route-distance simulation is genuinely feasible** (unlike many warehouse datasets). Euclidean distance is only a rough proxy; aisle-aware distance via support points is the defensible metric.

## 6. Target-feasibility matrix

| Proposed task | Required evidence | Present? | Decision |
|---|---|---|---|
| Order completion-time **regression** | order start + completion timestamps | ❌ only one shared batch timestamp | **NO-GO** — cannot measure duration |
| Late-order **classification** | due-time / SLA + completion time | ❌ neither exists | **NO-GO** — cannot define "late" |
| Supervised **pick-error** detection | recorded error/mismatch labels | ❌ no such field | **NO-GO** — no ground truth |
| **Retrieval anomaly** detection | event features + reference distribution | ⚠️ partial — no per-event duration | **REFRAME** — see below |
| **Route-distance simulation** | layout geometry + distance model | ✅ coordinates + waypoints | **GO** |
| **Workload / fairness** analysis | reliable worker IDs + workload measure | ✅ 24 operators, order/line/qty counts | **GO** |

## 7. What the data DOES support (the honest reframing)

Because there is no time-to-complete and no deadline, the original "lateness / completion-time prediction" cannot be done as stated. The defensible, data-supported targets are:

**Primary task (Task A, reframed) — order "effort" / pick-complexity prediction at order release.**
Predict a **well-defined workload/effort target that is computable from the data and genuinely useful at order-release time**, e.g. the **estimated route distance** to fulfil an order, or the **number of distinct pick locations / pick lines** (order complexity). This keeps a legitimate supervised regression with a real train/test story, a business-rule baseline (size-based rule), classic→advanced model progression, and a neural-network step — satisfying the rubric without inventing a lateness label.

> Candidate decision still open for the team: regress **estimated route distance per order** (richest, uses geometry) vs. **pick-line/location count** (simplest). Recommendation leans to route distance because it chains directly into the simulation.

**Secondary task (Task B) — retrieval anomaly detection, explicitly NOT verified error detection.**
No error labels exist, so per the SHELF rules we build an **anomaly / suspicious-pick** branch (statistical tolerance baseline + an unsupervised detector) and report ranked anomalies and illustrative cases — never "error-detection accuracy."

**Task C — route & batching simulation.** Feasible with real coordinates; compare a reference policy vs. a route-/risk-aware policy; report distance, workload balance, throughput proxy, fairness, with stated assumptions.

## 8. Data limitations (for the report)

- Single warehouse, ~9.5 months of 2023.
- Timestamp is a coarse **wave-release batch marker** (minute precision, shared across many orders), not an execution clock → no durations, no latencies.
- Operators are pseudonymous (`Operator_1…24`); 2 operators appear in orders but not in waves.
- `Picking_Wave` has more rows than order lines (duplicate pick rows per unit); needs careful dedup/aggregation before joining to orders.
- 2% of wave locations lack coordinates (special zones) — handle explicitly, don't drop silently.
- No customer deadlines, no cost data, no returns.
