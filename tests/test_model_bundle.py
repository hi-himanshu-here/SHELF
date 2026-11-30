"""Guard the dashboard's model bundle: it must load and predict for every model.

This protects the new multi-model dashboard feature without touching the proven
pipeline. Skipped (not failed) if the bundle has not been generated yet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pytest

from shelf import config, features

BUNDLE = config.MODELS_DIR / "route_distance_models.joblib"


@pytest.fixture(scope="module")
def bundle():
    if not BUNDLE.exists():
        pytest.skip("multi-model bundle not built; run scripts/save_model.py")
    return joblib.load(BUNDLE)


def test_bundle_has_expected_keys(bundle):
    for key in ("models", "metrics", "features", "selected",
                "low_effort_m", "high_effort_m"):
        assert key in bundle, f"bundle missing '{key}'"


def test_bundle_features_match_pipeline(bundle):
    assert bundle["features"] == features.FEATURE_COLUMNS


def test_every_model_predicts_a_finite_number(bundle):
    # Build the input with the bundle's OWN feature count (release-time bundles
    # have fewer features than the ceiling bundle). Values are a plausible order.
    defaults = {
        "num_lines": 4, "num_units": 6, "num_distinct_skus": 3,
        "num_distinct_locs": 4, "num_distinct_aisles": 3, "num_distinct_sizes": 3,
        "spatial_spread": 80.0, "frac_class_a": 0.4, "frac_class_b": 0.3,
        "frac_class_c": 0.3, "release_hour": 10, "release_dayofweek": 2,
    }
    x = np.array([[defaults[f] for f in bundle["features"]]], dtype=float)
    for name, model in bundle["models"].items():
        pred = float(model.predict(x)[0])
        # Linear models CAN extrapolate negative on unusual inputs - a real
        # limitation we clamp in the UI - so we only require a finite number.
        assert np.isfinite(pred), f"{name} predicted non-finite {pred}"


def test_selected_model_is_present(bundle):
    assert bundle["selected"] in bundle["models"]


def test_effort_thresholds_are_ordered(bundle):
    assert bundle["low_effort_m"] < bundle["high_effort_m"]
