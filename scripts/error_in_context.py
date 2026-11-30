"""Put the model error in context: is MAE ~930 m 'almost double' the actual?

We compare the release-time model's error to the actual route distances, both
overall and relative to order size, so we can talk about it honestly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

import numpy as np
import pandas as pd

from shelf import config, data_split, features
from shelf.models import build_hist_gbr

table = pd.read_parquet(config.PROCESSED_DIR / "order_features.parquet")
train, val, test = data_split.chronological_split(table)
feat = features.RELEASE_TIME_FEATURES
target = features.TARGET_COLUMN

X = np.vstack([train[feat].values, val[feat].values])
y = np.concatenate([train[target].values, val[target].values])
model = build_hist_gbr().fit(X, y)

test = test.copy()
test["pred"] = np.maximum(0, model.predict(test[feat].values))
test["abs_err"] = (test["pred"] - test[target]).abs()
test["pct_err"] = 100 * test["abs_err"] / test[target].clip(lower=1)
test["ratio"] = test["pred"] / test[target].clip(lower=1)

print("=== Actual route distance (test set) ===")
print(test[target].describe(percentiles=[.25,.5,.75,.9]).round(0).to_string())

print("\n=== Error in context ===")
print(f"MAE: {test['abs_err'].mean():.0f} m")
print(f"Median actual distance: {test[target].median():.0f} m")
print(f"MAE as % of MEDIAN order: {100*test['abs_err'].mean()/test[target].median():.0f}%")
print(f"Median absolute % error (typical order): {test['pct_err'].median():.0f}%")
print(f"Mean prediction/actual ratio: {test['ratio'].mean():.2f}  "
      f"(1.0 = perfect, 2.0 = double)")
print(f"Median prediction/actual ratio: {test['ratio'].median():.2f}")

print("\n=== Is it 'almost double'? Fraction of orders where pred > 1.8x actual ===")
print(f"{100*(test['ratio'] > 1.8).mean():.1f}% of orders")
print(f"within 25% of actual: {100*(test['pct_err'] <= 25).mean():.0f}% of orders")
print(f"within 50% of actual: {100*(test['pct_err'] <= 50).mean():.0f}% of orders")

print("\n=== Where big % errors come from (small orders) ===")
test["bucket"] = pd.cut(test["num_lines"], [0,1,3,10,1000],
                        labels=["1 line","2-3","4-10","11+"])
print(test.groupby("bucket", observed=True).agg(
    n=("pred","size"), median_actual=(target,"median"),
    mae=("abs_err","mean"), median_pct_err=("pct_err","median")).round(0).to_string())
