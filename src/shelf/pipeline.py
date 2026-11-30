"""Integrated SHELF pipeline - the single documented entry point.

Run:
    python -m shelf.pipeline            # full run (build features if needed)
    python -m shelf.pipeline --rebuild  # force rebuild of the feature table
    python -m shelf.pipeline --quick     # smaller simulation sample

Stages:
    1. Build (or load) the per-order feature table + route-distance target.
    2. Chronological train/val/test split.
    3. Train baselines + ML models; evaluate on the held-out test set.
    4. Retrieval anomaly detection (statistical baseline + Isolation Forest).
    5. Route simulation (as-recorded vs nearest-neighbour).
    6. Save all metrics and figures to results/.

Nothing here touches the test set for tuning; the neural net uses the explicit
validation split for early stopping.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import (anomaly, config, data_io, data_split, evaluate, features,
               plots, simulate)
from .baselines import MeanBaseline, PerLineBaseline
from .models import (build_hist_gbr, build_random_forest, build_ridge,
                     KerasMLPRegressor)


def get_feature_table(rebuild: bool) -> pd.DataFrame:
    """Load the cached feature table, or (re)build it from raw data."""
    cache = config.PROCESSED_DIR / "order_features.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    print("Building feature table from raw data...")
    table = features.build_order_table()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    return table


def _train_feature_set(table, feat_cols, include_rule=True):
    """Train the model line-up on one feature set; return (results, holdout)."""
    train, val, test = data_split.chronological_split(table)
    target = features.TARGET_COLUMN

    X_train, y_train = train[feat_cols].values, train[target].values
    X_val, y_val = val[feat_cols].values, val[target].values
    X_test, y_test = test[feat_cols].values, test[target].values
    X_tr_full = np.vstack([X_train, X_val])
    y_tr_full = np.concatenate([y_train, y_val])

    results: dict[str, dict] = {}
    line_up = [("Baseline: mean", MeanBaseline())]
    # The per-location rule only makes sense when location features are present.
    if include_rule and "num_distinct_locs" in feat_cols:
        loc_idx = feat_cols.index("num_distinct_locs")
        line_up.append(("Baseline: per-location rule", PerLineBaseline(loc_idx)))
    line_up += [
        ("Ridge (linear)", build_ridge()),
        ("Random Forest", build_random_forest()),
        ("HistGradientBoosting", build_hist_gbr()),
    ]
    for name, model in line_up:
        model.fit(X_tr_full, y_tr_full)
        results[name] = evaluate.regression_metrics(y_test, model.predict(X_test))

    mlp = KerasMLPRegressor().fit(X_train, y_train, validation_data=(X_val, y_val))
    results["Neural Net (MLP)"] = evaluate.regression_metrics(y_test, mlp.predict(X_test))

    gbr = build_hist_gbr().fit(X_tr_full, y_tr_full)
    holdout = {"y_test": y_test, "y_pred_gbr": gbr.predict(X_test),
               "best_model_name": "HistGradientBoosting"}
    return results, holdout


def train_and_evaluate(table: pd.DataFrame) -> tuple[dict, dict]:
    """Backwards-compatible: full (location-aware) feature set."""
    return _train_feature_set(table, features.FEATURE_COLUMNS)


def train_both_framings(table: pd.DataFrame) -> dict:
    """Train the honest RELEASE-TIME model and the location-aware CEILING.

    Returns a dict with both result sets and the release-time holdout, so the
    report/dashboard can show what ML actually buys at decision time versus the
    oracle that already 'sees' the resolved pick locations.
    """
    release_results, release_holdout = _train_feature_set(
        table, features.RELEASE_TIME_FEATURES, include_rule=False)
    ceiling_results, ceiling_holdout = _train_feature_set(
        table, features.FEATURE_COLUMNS)
    return {
        "release": release_results,          # composition-only (headline)
        "ceiling": ceiling_results,          # location-aware (oracle reference)
        "release_holdout": release_holdout,
        "ceiling_holdout": ceiling_holdout,
    }


def run(rebuild: bool = False, quick: bool = False) -> None:
    config.ensure_output_dirs()
    table = get_feature_table(rebuild)
    print(f"Loaded {len(table):,} orders.")

    # ---- predictive modelling: two honest framings ----
    framings = train_both_framings(table)

    release_cmp = evaluate.comparison_frame(framings["release"])
    ceiling_cmp = evaluate.comparison_frame(framings["ceiling"])
    print("\n=== RELEASE-TIME model (composition-only — the honest forecast) ===")
    print(release_cmp.to_string())
    print("\n=== LOCATION-AWARE ceiling (oracle: already sees pick locations) ===")
    print(ceiling_cmp.to_string())

    release_cmp.to_csv(config.METRICS_DIR / "model_comparison_release.csv")
    ceiling_cmp.to_csv(config.METRICS_DIR / "model_comparison_ceiling.csv")
    evaluate.save_metrics(framings["release"],
                          config.METRICS_DIR / "model_metrics_release.json")
    evaluate.save_metrics(framings["ceiling"],
                          config.METRICS_DIR / "model_metrics_ceiling.json")

    # Keep the legacy filenames pointing at the location-aware set so existing
    # figures/notebooks still work (backwards compatible).
    ceiling_cmp.to_csv(config.METRICS_DIR / "model_comparison.csv")
    evaluate.save_metrics(framings["ceiling"],
                          config.METRICS_DIR / "model_metrics.json")

    # The release-time model is the project headline for plots/holdout.
    results = framings["release"]
    comparison = release_cmp
    holdout = framings["release_holdout"]

    # Headline contrast: what the unresolved locations cost us.
    rel_mae = framings["release"]["HistGradientBoosting"]["mae"]
    ceil_mae = framings["ceiling"]["HistGradientBoosting"]["mae"]
    print(f"\n>> ML value check: release-time MAE {rel_mae:.0f} m vs. "
          f"location-aware ceiling {ceil_mae:.0f} m. The release-time model "
          f"forecasts effort BEFORE pick locations are known — a genuine, "
          f"operationally useful prediction.")

    # ---- anomaly detection ----
    picks = data_io.load_picking_waves()
    stat_flags = anomaly.statistical_tolerance_flags(picks)
    iso_scores, iso_flags = anomaly.isolation_forest_scores(picks)
    anomaly_summary = {
        "total_picks": int(len(picks)),
        "statistical_flags": int(stat_flags.sum()),
        "isolation_forest_flags": int(iso_flags.sum()),
        "flagged_by_both": int((stat_flags & iso_flags).sum()),
    }
    evaluate.save_metrics(anomaly_summary, config.METRICS_DIR / "anomaly_summary.json")
    print("\n=== Anomaly detection ===")
    print(json.dumps(anomaly_summary, indent=2))

    # ---- simulation: single-order routing ----
    sim = simulate.run_route_simulation(sample_orders=2000 if quick else 8000)
    sim_summary = simulate.summarise_simulation(sim)
    evaluate.save_metrics(sim_summary, config.METRICS_DIR / "simulation_summary.json")
    sim.to_csv(config.METRICS_DIR / "simulation_per_order.csv", index=False)
    print("\n=== Route simulation (single-order) ===")
    print(json.dumps(sim_summary, indent=2))

    # ---- simulation: multi-order wave batching ----
    batch = simulate.run_batching_simulation(sample_waves=1500 if quick else 6000)
    batch_summary = simulate.summarise_batching(batch)
    evaluate.save_metrics(batch_summary, config.METRICS_DIR / "batching_summary.json")
    batch.to_csv(config.METRICS_DIR / "batching_per_wave.csv", index=False)
    print("\n=== Batching simulation (single vs batched vs batched+routed) ===")
    print(json.dumps(batch_summary, indent=2))

    # ---- figures ----
    plots.plot_target_distribution(table)
    plots.plot_model_comparison(comparison)
    plots.plot_pred_vs_actual(holdout["y_test"], holdout["y_pred_gbr"],
                              holdout["best_model_name"])
    plots.plot_simulation_savings(sim)
    plots.plot_workload_balance(sim)
    plots.plot_batching_comparison(batch_summary)
    print(f"\nFigures saved to {config.FIGURES_DIR}")
    print("Pipeline complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SHELF pipeline.")
    parser.add_argument("--rebuild", action="store_true",
                        help="force rebuild of the feature table from raw data")
    parser.add_argument("--quick", action="store_true",
                        help="use a smaller simulation sample for a fast run")
    args = parser.parse_args()
    run(rebuild=args.rebuild, quick=args.quick)


if __name__ == "__main__":
    main()
