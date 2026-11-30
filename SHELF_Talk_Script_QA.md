# SHELF presentation — script and Q&A for approval

**Approval gate:** This is the text-first draft. No PowerPoint has been generated. Please approve or edit this script before I build the editable `.pptx`.

**Talk:** 6-slide CORE path, approximately 3:24 narrated and 3:29 with transitions at 150 spoken words/minute. The optional slide is not included in the timed path; put it in backup unless there is time. `[CORE]`, `[OPTIONAL]`, and `[BACKUP]` indicate deck tags.

**Hook / title:** **Walking is the hidden cost. Can we predict it before the route is chosen?**

## Timed CORE path

Slide windows use 150 wpm. Word counts below cover spoken narration only, not slide text or citations. The per-slide time is a target; practice to finish by 3:30 and never exceed 3:45.

| Slide | SHARE role | Spoken words | Slide time | Running clock |
|---|---|---:|---:|---:|
| 1. The walk behind an order | Situation | 79 | 0:32 | 0:32 |
| 2. What the records can tell us | Hindrance | 80 | 0:32 | 1:04 |
| 3. Teach, improve, choose | Actions | 93 | 0:37 | 1:41 |
| 4. How close were the guesses? | Results | 108 | 0:43 | 2:24 |
| 5. Try better plans | Results / Extensions | 81 | 0:32 | 2:56 |
| 6. What we learned | Extensions / honesty | 69 | 0:28 | **3:24** |
| **CORE total** |  | **510** | **3:24** | **about 3:29 with transitions** |

### Slide 1 — [CORE] The walk behind an order

**On-slide vocabulary flash:** **Pick** = collect an item; **SKU** = exact shoe type and size; **wave** = a group of jobs released together; **pick-path** = the shelves visited on a trip; **batch** = put nearby jobs on one cart; **release-time** = when a job becomes available.

**Visual:** One simple warehouse map, packing desk, numbered shelves, and one colored route. Keep each term beside its tiny picture-example.

**Speaker script (79 words; about 0:32):**

Walking is a hidden cost behind every order. SHELF asks: can we estimate the walk before a worker sets off? A **pick** is collecting an item; a **SKU** is one exact shoe type and size. A **wave** bundles jobs released together. A **pick-path** is the route between shelves. **Batching** puts nearby jobs together. **Release-time** is when work becomes available, not when it finishes. Like two treasure hunts with four clues, item count alone cannot show which trip is longer.

### Slide 2 — [CORE] What the records can tell us

**Visual:** Simple four-step data flow: customer order → planned shelf stops → warehouse map → reconstructed route. Call out the missing stopwatch and due-date fields.

**Speaker script (80 words; about 0:32):**

The footwear dataset has 32,634 orders, 122,370 order lines, and 215,192 planned-pick rows. A row says what to collect, not what was collected. We corrected shoe sizes recorded ten times too large, mapped the aisles, and kept waves with at least 95 percent of stops located. That left 7,680 waves, split by date: 4,558 training, 1,521 validation, and 1,601 test. There are no finish times or promised deadlines, so actual lateness is unobservable.

### Slide 3 — [CORE] Teach, improve, choose

**Visual:** Four-step model ladder: count lines → linear regression → add earlier shelf history → gradient boosting. Small alternatives rail: random forest / neural network.

**Speaker script (93 words; about 0:37):**

We started with the rule: more lines mean more walking. Linear regression added order mix and timing; test error fell from 737 to 631 metres. Keeping that model, we added each product’s most common shelf from earlier days; error fell to 554. Then we compared random forest, gradient boosting, and a neural network on the same features. Boosting builds trees that correct earlier misses. We chose it using validation error, never the final test. Your course summary lists linear models and neural networks, not boosting; you confirmed boosting qualifies as the beyond-course refinement.

### Slide 4 — [CORE] How close were the guesses?

**Visual:** Left: model-comparison bars (MAE, metres). Right: predicted-vs-reconstructed route scatter with a diagonal “perfect guess” line. Use `results/figures/regression_mae.png` for the left panel; create the scatter from `results/metrics/distance_examples.csv` for the deck.

**Speaker script (108 words; about 0:43):**

On 1,601 later waves, boosting’s mean absolute error was 527 metres. That is the average gap between each guess and a route reconstructed from planned stops—not trip length or distance saved. Counting lines missed by 737 metres, so prediction error fell 29 percent. With the same shelf history, linear regression missed by 554, random forest by 534, and the neural network by 557; the gain over random forest is small. For a separate long-work warning, logistic regression reached 0.85 average precision versus 0.64 for counting. The warning marks estimated work above 86 minutes using assumed walking and handling rates; it is not a deadline.

### Slide 5 — [CORE] Try better plans

**Visual:** Two panels: “same stops, different route” routing race, then carts/work assigned across workers. Show original → route optimization → ML workload balancing → hindsight batching. Use the existing simulation metrics; generate clear race frames and a batching chart for the deck.

**Speaker script (81 words; about 0:32):**

Prediction is not route optimization. We replayed 32 test days. Reordering the same stops cut simulated walking 16 percent. Then the distance model assigned longer-looking waves to workers with less work. Distance stayed the same, but last-worker finish time fell 43 percent versus routing alone. Finally, grouping nearby planned stops on new carts cut simulated distance 45 percent versus the original. That last result uses shelf locations from completed plans—hindsight, not a live forecast. These are simulations, not warehouse measurements.

### Slide 6 — [CORE] What we learned

**Visual:** Three compact labels: **Predict workload** / **Plan routes and batches** / **Measure real outcomes next**. End on the closing hook.

**Speaker script (69 words; about 0:28):**

Our result is a better early estimate of planned walking, and evidence that route and workload changes help in a replay. We do not claim on-time delivery, verified picking errors, or payroll savings. Next we need assigned shelves, actual paths, finish times, and deadlines. If shelves are known, calculate the route directly; use ML only for uncertainty the map cannot resolve. Walking is hidden—but measure it before optimizing.

## Optional slide — [OPTIONAL; default to BACKUP] What might distance be worth?

**Not in the 3:20 CORE path.** Allow about 25 seconds if included. The term is **labor-cost equivalent**, not revenue: distance saved does not automatically create cash or reduce fixed payroll.

**Visual:** Formula followed by month / quarter / year. Mark every input as an assumption or observed test statistic. There is no predicted-vs-actual scatter or route-race image in the current `results/figures/`; generate these from the held-out prediction and daily simulation CSVs only after the deck is approved.

**Speaker script (about 56 words; about 0:22):**

For scale only, the route-only replay saved about 268 metres per test order. At 100 orders a day, 30 days a month, 1.2 metres per second, and an illustrative 25 dollars per worker-hour, that is about 186 walking hours—or 4,660 dollars of labor-time equivalent monthly; 13,980 quarterly; 55,930 annually. This is not revenue or guaranteed payroll savings.

**Transparent math and assumptions**

1. **Observed test replay:** Original 8,140.746 km versus optimized route 6,810.606 km over 32 test days; saved 1,330.140 km. Source: [`simulation_summary.csv`](results/metrics/simulation_summary.csv).
2. **Observed volume for normalization:** 4,955 distinct orders linked to the held-out waves. Source: [`labor_replay.csv`](results/metrics/labor_replay.csv). The dataset does not identify completed shipments.
3. **Per-order distance:** 1,330.140 km × 1,000 ÷ 4,955 = **268.44 m/order**.
4. **Scenario volume:** 100 orders/day × 30 days/month = **3,000 orders/month**. This 100/day scenario is specified by the project prompt; 30 days/month is an assumption, not the warehouse calendar.
5. **Scaled distance:** 268.44 m/order × 3,000 orders = **805.33 km/month**; × 3 = **2,415.996 km/quarter**; × 12 = **9,663.984 km/year**.
6. **Walking time:** Use **1.2 m/s**, the project’s assumed walking speed in [`config.py`](src/shelf/config.py). Monthly hours = 805,332 m ÷ 1.2 m/s ÷ 3,600 = **186.42 worker-hours**. Quarter = **559.26 hours**; year = **2,237.03 hours**.
7. **Illustrative labor-time value:** Use **CAD $25/hour solely as an example scenario input** (no wage is in the dataset and this is not a local wage estimate). Monthly: 186.42 × $25 = **$4,660**; quarterly **$13,981**; annual **$55,926**. At $20/hour, monthly value is ~$3,728; at $30/hour, ~$5,593.

**Critical attribution caveat:** These are benefits from the *separate route-order heuristic*, not savings caused by the gradient-boosting distance predictor. The ML assignment policy itself did not reduce simulated total distance versus route-only. Treat the cost math as an illustrative upper-bound labor-time equivalent: the route baseline is inferred, walking speed is assumed, test orders may be partial, and real payroll often does not fall when a route gets shorter. Do not call it revenue savings.

## Extra slides to generate — prune as desired

### [OPTIONAL] Direct distance lookup: when does ML add value?

**Visual:** Known exact shelf locations → deterministic map route; unknown/unassigned shelf locations → ML forecast from prior pick history.

**One-line point:** If the system already knows the exact assigned shelf for every item, calculate the planned route directly. Our model targets earlier planning when exact wave locations are not yet selected. The dataset shows locations in historical pick plans; it does not prove a modern WMS lacks inventory/location knowledge.

### [BACKUP] Data engineering and leakage control

- Corrected shoe sizes recorded ×10 (for example 85 → US 8.5).
- Built corridor-graph distances from support coordinates; shelf height ignored.
- Only about 89% of planned-pick rows mapped to coordinates; retained waves with ≥95% mapped.
- Historical SKU modal location calculated from strictly earlier calendar days.
- Day-separated chronological split: 4,558 train / 1,521 validation / 1,601 test waves.
- Regression target is reconstructed route distance in metres; it is not actual tracked walking.

### [BACKUP] Error metrics and model-selection protocol

- **MAE 527 m:** mean absolute difference between predicted and reconstructed planned route lengths.
- **R² 0.787:** fraction of test target variation explained relative to a constant-mean baseline; does not mean 78.7% accurate.
- Selected gradient boosting by validation MAE: 523 m. Test MAE: 527 m.
- Count baseline test MAE: 737 m; paired bootstrap gain 210 m, 95% CI 184–234 m.
- Alternatives with the same history features: linear 554 m, random forest 534 m, neural net 557 m.

### [BACKUP] Delay proxy and the missing operational labels

- Estimated minutes = reconstructed route / assumed walking speed + planned units × assumed handling seconds.
- “Long” label: above the training 75th percentile, 86.25 estimated minutes.
- Test prevalence 30.9% versus 25.0% in train.
- No deadlines or completion timestamps: do not claim shipment lateness prediction.
- `quantityToPick` is planned quantity, not verified quantity retrieved. Reconciliation is a plan discrepancy, not an observed picker error.

### [BACKUP] Simulation assumptions and fairness

- Policies A–D use mapped planned stops, fixed 1.2 m/s walking speed, 10 seconds per planned unit, depot-to-depot routes, no congestion.
- Original stop sequence is inferred from first appearance in the file; it is not a tracked picker route.
- ML balancing uses test-period model predictions; it compares scheduler plus ML to routing-only. It does not isolate ML versus another scheduler.
- Rebatching uses hindsight shelf locations; not available as an early prediction.
- Baseline workload Gini 0.525 across 13 test operators; only 7 have ≥30 waves for residual comparison. The records omit hours worked, so this is not a productivity or fairness verdict.

## One-minute Q&A appendix

Answers are intentionally crisp; expand only if asked.

### Five easy questions

1. **What is a “wave”?** A group of item-picking jobs released to be handled together. One customer order can be split across waves.
2. **What does 527 metres mean?** The average size of the model’s distance-guessing error across 1,601 later waves. It is not a trip length or distance saved.
3. **Can SHELF tell us which package will be late?** No. The dataset has no promised delivery times or actual task finish times. It flags a proxy for long work.
4. **Did we prove workers picked wrong items?** No. The file records planned quantities, not verified retrieval. We only compare order quantities with planned quantities.
5. **What changed in the route simulation?** A heuristic changed shelf-visit order; routing alone reduced simulated total walking 16.3% versus the inferred recorded-order baseline.

### Five medium questions

1. **Why predict distance if the warehouse map can calculate it?** If exact pick shelves are assigned, use the map. ML is only potentially useful earlier, before exact wave locations are selected, or for time variation not represented by distance. We have not shown that ML beats a direct lookup of assigned locations.
2. **Why does linear plus history beat boosting on some waves?** The comparison is per example: a simpler linear model can match a mostly additive pattern or happen to fit that wave’s residual better. Boosting has lower aggregate MAE but does not win every case. The data supports the observation, not a causal explanation for a particular wave.
3. **What prevents leakage?** Features at release use order composition and historical location/quantity rates from earlier days. The split is chronological and keeps calendar days together. Outcomes on later dates are held for final testing.
4. **Why choose boosting if random forest is close?** Boosting had the lowest validation MAE (523 m); RF had 529 m validation and 534 m test, versus boosting’s 527 m test. The gap is modest, so this is a validation-based selection, not evidence of universal superiority.
5. **How did work balancing reduce finish time without reducing walking?** It assigned longer jobs to workers with less assigned time. The same routes were walked; simulated last-worker finish time and workload imbalance fell. This models capacity, not necessarily lower payroll or faster shipments.

### Two sharp questions to ask the audience / teaching team

1. **Operational owner:** “At what point in your WMS is the exact pick-face location chosen, and is that location available to the batching or staffing decision? If it is already known, a deterministic map route should be our baseline.”
2. **Course / research feedback:** “Would you prioritize collecting actual completion timestamps, due dates, and scan-verified picked quantities before developing richer models? Which missing label would most change the operational claim we can defend?”

## Sources and assumptions

- Dataset and data dictionary: Mendeley Data, DOI [10.17632/pf2w725pw3.1](https://doi.org/10.17632/pf2w725pw3.1); local data dictionary `data/raw/Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company/README.txt`.
- All model and simulation results: repository-generated files in [`results/metrics/`](results/metrics/), generated from this dataset; exact output paths are listed above.
- Walking speed 1.2 m/s and handling 10 seconds/unit: explicit project assumptions in [`src/shelf/config.py`](src/shelf/config.py), not measurements from this warehouse.
- 100 orders/day: scenario requested in the project prompt; 30 days/month: simplifying scenario assumption.
- CAD $25/hour: illustrative scenario input only; neither wage nor payroll data exists in the dataset. No external wage benchmark is claimed.
- Course-method status: user-provided ECE1513 course summary plus user confirmation that histogram gradient boosting qualifies as the beyond-course refinement.
- **No `.pptx` has been made yet.** After script approval, build an editable deck with native charts/shapes and figures generated from held-out predictions and the saved simulation CSVs.
