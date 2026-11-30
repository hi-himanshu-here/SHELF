"""Where does the best model fail? Produce numbers for docs/error_analysis.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

import numpy as np
import pandas as pd

from shelf import config, data_split, features
from shelf.models import build_hist_gbr

table = pd.read_parquet(config.PROCESSED_DIR / "order_features.parquet")
train, val, test = data_split.chronological_split(table)
feat, target = features.FEATURE_COLUMNS, features.TARGET_COLUMN

X_tr = np.vstack([train[feat].values, val[feat].values])
y_tr = np.concatenate([train[target].values, val[target].values])
model = build_hist_gbr().fit(X_tr, y_tr)

test = test.copy()
test["pred"] = model.predict(test[feat].values)
test["abs_err"] = (test["pred"] - test[target]).abs()

print("overall MAE:", round(test["abs_err"].mean(), 1))

# Error by order size bucket
test["size_bucket"] = pd.cut(test["num_lines"], [0, 1, 3, 10, 50, 10000],
                             labels=["1", "2-3", "4-10", "11-50", "50+"])
print("\nMAE by order-size bucket (num_lines):")
print(test.groupby("size_bucket", observed=True)["abs_err"].agg(["mean", "count"]).round(1).to_string())

# Worst 5 predictions
print("\nWorst 5 predictions:")
cols = ["order_number", "num_lines", "num_distinct_locs", "num_distinct_aisles",
        target, "pred", "abs_err"]
print(test.nlargest(5, "abs_err")[cols].round(0).to_string(index=False))

# Fairness: does error differ across operators?
by_op = test.groupby("operator")["abs_err"].mean().sort_values()
print("\nMAE by operator (min / median / max):",
      round(by_op.min(), 1), round(by_op.median(), 1), round(by_op.max(), 1))
