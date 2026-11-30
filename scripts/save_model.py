"""Train and save dashboard model bundles for BOTH framings.

  * route_distance_models_release.joblib  — composition-only "release-time"
    models (the honest headline: forecast effort BEFORE pick locations known).
  * route_distance_models.joblib          — location-aware "ceiling" models
    (oracle reference; kept for backwards compatibility and comparison).

Each bundle stores every scikit-learn model + its held-out metrics, the feature
list, the selected model, and effort thresholds for the decision tiers. The
Keras NN is excluded from the live bundle (needs TF, slow to reload); its
metrics still appear via the pipeline's comparison files.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

import joblib
import numpy as np
import pandas as pd

from shelf import config, data_split, evaluate, features
from shelf.baselines import PerLineBaseline
from shelf.models import build_hist_gbr, build_random_forest, build_ridge

config.ensure_output_dirs()
table = pd.read_parquet(config.PROCESSED_DIR / "order_features.parquet")
train, val, test = data_split.chronological_split(table)
target = features.TARGET_COLUMN
y_tr_all = np.concatenate([train[target].values, val[target].values])


def build_bundle(feat_cols, selected, include_rule, include_nn=False):
    """Train the model line-up on `feat_cols`; return a dashboard bundle dict.

    include_nn: also train the Keras neural network and add it. We do this for
    the release-time bundle because the NN is the best model there, so the
    dashboard ranking should match the report.
    """
    X_tr = np.vstack([train[feat_cols].values, val[feat_cols].values])
    y_tr = y_tr_all
    X_test, y_test = test[feat_cols].values, test[target].values

    builders = {}
    if include_rule and "num_distinct_locs" in feat_cols:
        builders["Baseline: per-location rule"] = PerLineBaseline(
            feat_cols.index("num_distinct_locs"))
    builders["Ridge (linear)"] = build_ridge()
    builders["Random Forest"] = build_random_forest()
    builders["HistGradientBoosting"] = build_hist_gbr()

    trained, metrics = {}, {}
    for name, model in builders.items():
        model.fit(X_tr, y_tr)
        trained[name] = model
        metrics[name] = evaluate.regression_metrics(y_test, model.predict(X_test))

    if include_nn:
        # The NN uses the real train/val split for early stopping.
        from shelf.models import KerasMLPRegressor
        nn = KerasMLPRegressor().fit(
            train[feat_cols].values, train[target].values,
            validation_data=(val[feat_cols].values, val[target].values))
        trained["Neural Net (MLP)"] = nn
        metrics["Neural Net (MLP)"] = evaluate.regression_metrics(
            y_test, nn.predict(X_test))

    return {
        "models": trained,
        "metrics": metrics,
        "features": feat_cols,
        "target": target,
        "selected": selected,
        "low_effort_m": float(np.percentile(y_tr, 33)),
        "high_effort_m": float(np.percentile(y_tr, 66)),
    }


# Release-time bundle (the honest headline the dashboard should lead with).
# Include the NN here - it is the best model on the release-time task, so the
# dashboard ranking should match the report. 'selected' is the NN accordingly.
release = build_bundle(features.RELEASE_TIME_FEATURES,
                       selected="Neural Net (MLP)", include_rule=False,
                       include_nn=True)
joblib.dump(release, config.MODELS_DIR / "route_distance_models_release.joblib")
print("Saved release-time bundle (composition-only):")
for n, m in release["metrics"].items():
    print(f"  {n:32s} MAE {m['mae']:.0f} m")

# Location-aware ceiling bundle (oracle reference / backwards compatible).
ceiling = build_bundle(features.FEATURE_COLUMNS,
                       selected="HistGradientBoosting", include_rule=True)
joblib.dump(ceiling, config.MODELS_DIR / "route_distance_models.joblib")
print("\nSaved location-aware ceiling bundle:")
for n, m in ceiling["metrics"].items():
    print(f"  {n:32s} MAE {m['mae']:.0f} m")
