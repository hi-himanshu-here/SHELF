"""Train and compare all route-distance models; save metrics + figures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

import numpy as np
import pandas as pd

from shelf import config, data_split, evaluate, features
from shelf.baselines import MeanBaseline, PerLineBaseline
from shelf.models import (build_hist_gbr, build_random_forest, build_ridge,
                          KerasMLPRegressor)

config.ensure_output_dirs()

# --- load features and split chronologically ------------------------------
table = pd.read_parquet(config.PROCESSED_DIR / "order_features.parquet")
train, val, test = data_split.chronological_split(table)
print(f"split sizes -> train {len(train):,}  val {len(val):,}  test {len(test):,}")

feat = features.FEATURE_COLUMNS
target = features.TARGET_COLUMN

X_train, y_train = train[feat].values, train[target].values
X_val, y_val = val[feat].values, val[target].values
X_test, y_test = test[feat].values, test[target].values

# For baselines/trees we can train on train+val (no tuning needed after seed).
X_tr_full = np.vstack([X_train, X_val])
y_tr_full = np.concatenate([y_train, y_val])

results = {}

# --- baselines -------------------------------------------------------------
loc_idx = feat.index("num_distinct_locs")
for name, model in [
    ("Baseline: mean", MeanBaseline()),
    ("Baseline: per-location rule", PerLineBaseline(loc_idx)),
]:
    model.fit(X_tr_full, y_tr_full)
    results[name] = evaluate.regression_metrics(y_test, model.predict(X_test))

# --- classic ML: Ridge -----------------------------------------------------
ridge = build_ridge().fit(X_tr_full, y_tr_full)
results["Ridge (linear)"] = evaluate.regression_metrics(y_test, ridge.predict(X_test))

# --- advanced: trees -------------------------------------------------------
rf = build_random_forest().fit(X_tr_full, y_tr_full)
results["Random Forest"] = evaluate.regression_metrics(y_test, rf.predict(X_test))

gbr = build_hist_gbr().fit(X_tr_full, y_tr_full)
results["HistGradientBoosting"] = evaluate.regression_metrics(y_test, gbr.predict(X_test))

# --- neural network (uses explicit val set for early stopping) -------------
mlp = KerasMLPRegressor(epochs=80).fit(X_train, y_train, validation_data=(X_val, y_val))
results["Neural Net (MLP)"] = evaluate.regression_metrics(y_test, mlp.predict(X_test))

# --- report ----------------------------------------------------------------
comp = evaluate.comparison_frame(results)
print("\n=== Test-set comparison (route distance, metres) ===")
print(comp.to_string())

comp.to_csv(config.METRICS_DIR / "model_comparison.csv")
evaluate.save_metrics(results, config.METRICS_DIR / "model_metrics.json")
print(f"\nSaved -> {config.METRICS_DIR / 'model_comparison.csv'}")
