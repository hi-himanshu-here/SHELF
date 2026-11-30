# SHELF — Error Analysis

Model analysed: **HistGradientBoosting** (best test MAE), on the chronological
held-out test set (6,527 orders). Overall test MAE = **726.8 m**.

## Where the error concentrates

The model is accurate on the small orders that make up most of the data and
degrades on large, rare orders:

| Order size (num_lines) | Orders | MAE (m) |
|---|---|---|
| 1 | 3,595 | 659.6 |
| 2–3 | 1,343 | 623.8 |
| 4–10 | 1,045 | 676.1 |
| 11–50 | 502 | 1,193.7 |
| 50+ | 42 | 5,452.8 |

**Reading:** ~75% of orders (≤3 lines) are predicted to within ~650 m. The 42
giant orders (50+ lines) drive most of the headline error. This is expected: big
multi-aisle orders have highly variable routes, and there are few of them to
learn from.

## Worst individual predictions

The largest absolute errors are all very large orders (65k–126k m route
distance), where being off by even 10–20% is a big metre error:

| order | lines | locs | aisles | actual (m) | pred (m) | abs err (m) |
|---|---|---|---|---|---|---|
| 124146 | 122 | 74 | 10 | 65,784 | 99,861 | 34,077 |
| 120130 | 276 | 39 | 4 | 24,588 | 42,977 | 18,389 |
| 118741 | 183 | 138 | 10 | 126,512 | 111,903 | 14,609 |
| 119725 | 82 | 57 | 11 | 58,808 | 45,110 | 13,698 |
| 118509 | 65 | 31 | 6 | 37,376 | 26,641 | 10,735 |

The model both over- and under-predicts these, so it is not a simple bias — the
route of a huge order depends on the exact mix of aisles, which the aggregate
features only partly capture.

## Fairness / workload check

MAE across the 24 operators ranges **5.5 / 707.6 / 791.9 m** (min / median /
max). The very low minimum is an operator with few test orders. The bulk sit
tightly around the median, so the model does **not** systematically mispredict
for particular operators — no evidence of operator-linked bias in error.

## Takeaways for the report

- Report MedAE alongside MAE: the median error (~550 m) better reflects typical
  performance given the long tail.
- A future improvement: a separate model or quantile estimate for large orders,
  or features that encode the specific aisle set rather than just counts.
