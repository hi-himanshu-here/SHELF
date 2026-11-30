"""Auto-regression guard: pin the proven model metrics.

If a future change to features, the split, or the models silently alters
behaviour, these tests fail loudly instead of quietly shipping worse (or
different) numbers. The expected values are the proven results recorded in
results/metrics/model_metrics.json and docs/report.md.

These tests need the processed feature table (run scripts/build_features.py).
They are skipped - not failed - if that cache is missing, so the fast unit
tests still run in a clean checkout.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from shelf import config, data_split, evaluate, features
from shelf.baselines import MeanBaseline, PerLineBaseline
from shelf.models import build_hist_gbr, build_random_forest, build_ridge

# Proven test-set metrics (MAE in metres). Tolerance is tight but allows for
# platform-level floating-point / threading nondeterminism in the tree models.
PROVEN_MAE = {
    "Baseline: mean": 1687.6,
    "Baseline: per-location rule": 813.3,
    "Ridge (linear)": 772.6,
    "Random Forest": 730.4,
    "HistGradientBoosting": 726.8,
}
MAE_TOLERANCE_M = 5.0  # metres


@pytest.fixture(scope="module")
def split():
    cache = config.PROCESSED_DIR / "order_features.parquet"
    if not cache.exists():
        pytest.skip("feature table not built; run scripts/build_features.py")
    table = pd.read_parquet(cache)
    return data_split.chronological_split(table)


def _train_full(model, split):
    train, val, test = split
    feat, target = features.FEATURE_COLUMNS, features.TARGET_COLUMN
    X = np.vstack([train[feat].values, val[feat].values])
    y = np.concatenate([train[target].values, val[target].values])
    model.fit(X, y)
    return evaluate.regression_metrics(test[target].values,
                                       model.predict(test[feat].values))


def test_feature_table_shape(split):
    train, val, test = split
    total = len(train) + len(val) + len(test)
    assert total == 32634, "order count drifted from the audited 32,634"


@pytest.mark.parametrize("name,builder", [
    ("Baseline: mean", lambda: MeanBaseline()),
    ("Baseline: per-location rule",
     lambda: PerLineBaseline(features.FEATURE_COLUMNS.index("num_distinct_locs"))),
    ("Ridge (linear)", build_ridge),
    ("Random Forest", build_random_forest),
    ("HistGradientBoosting", build_hist_gbr),
])
def test_model_mae_matches_proven(name, builder, split):
    metrics = _train_full(builder(), split)
    expected = PROVEN_MAE[name]
    assert abs(metrics["mae"] - expected) <= MAE_TOLERANCE_M, (
        f"{name} MAE {metrics['mae']:.1f} m drifted from proven {expected} m "
        f"(tolerance {MAE_TOLERANCE_M} m). A change may have altered behaviour."
    )


def test_improvement_ordering_holds(split):
    """The core narrative must survive: ML beats the rule, which beats the mean."""
    mean = _train_full(MeanBaseline(), split)["mae"]
    rule = _train_full(
        PerLineBaseline(features.FEATURE_COLUMNS.index("num_distinct_locs")),
        split)["mae"]
    hgb = _train_full(build_hist_gbr(), split)["mae"]
    assert hgb < rule < mean, "the baseline-to-ML improvement arc broke"


# --- Release-time framing (the honest headline) ---------------------------
# Composition-only features: the model forecasts effort BEFORE pick locations
# are known. Proven MAE values from the pipeline run of the reframe.
PROVEN_MAE_RELEASE = {
    "Ridge (linear)": 1056.4,
    "Random Forest": 985.7,
    "HistGradientBoosting": 956.8,
}
RELEASE_TOLERANCE_M = 8.0  # trees/NN have a little more run-to-run variance


def _train_release(model, split):
    train, val, test = split
    feat = features.RELEASE_TIME_FEATURES
    target = features.TARGET_COLUMN
    X = np.vstack([train[feat].values, val[feat].values])
    y = np.concatenate([train[target].values, val[target].values])
    model.fit(X, y)
    return evaluate.regression_metrics(test[target].values,
                                       model.predict(test[feat].values))


@pytest.mark.parametrize("name,builder", [
    ("Ridge (linear)", build_ridge),
    ("Random Forest", build_random_forest),
    ("HistGradientBoosting", build_hist_gbr),
])
def test_release_time_mae_matches_proven(name, builder, split):
    metrics = _train_release(builder(), split)
    expected = PROVEN_MAE_RELEASE[name]
    assert abs(metrics["mae"] - expected) <= RELEASE_TOLERANCE_M, (
        f"release-time {name} MAE {metrics['mae']:.1f} m drifted from proven "
        f"{expected} m (tol {RELEASE_TOLERANCE_M} m).")


def test_release_is_harder_than_ceiling(split):
    """The honest point: predicting at release (no location features) is a REAL
    problem, so it must be clearly harder than the location-aware ceiling, yet
    still clearly better than the mean baseline."""
    mean = _train_release(MeanBaseline(), split)["mae"]
    release = _train_release(build_hist_gbr(), split)["mae"]
    ceiling = _train_full(build_hist_gbr(), split)["mae"]
    assert ceiling < release < mean, (
        "expected ceiling < release-time < mean; the framing contrast broke")
    # The gap between release and ceiling must be material (not a rounding blip).
    assert release - ceiling > 100, "release vs ceiling gap too small to be real"
