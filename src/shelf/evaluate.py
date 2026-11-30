"""Metrics and plotting helpers, shared by every model.

Regression metrics we report (and why):
    MAE  - mean absolute error in metres; the most interpretable headline number.
    RMSE - penalises large misses more; shows whether we blow up on big orders.
    R2   - fraction of variance explained; a supplementary sanity check.
    MedAE- median absolute error; robust to the long right tail of huge orders.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, median_absolute_error,
)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute the standard regression metrics as a plain dict."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
    }


def save_metrics(metrics: dict, path: Path) -> None:
    """Write a metrics dict to JSON (so results are reproducible artifacts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def comparison_frame(results: dict[str, dict]) -> pd.DataFrame:
    """Turn {model_name: metrics_dict} into a tidy comparison table.

    MAE/RMSE/MedAE are in metres (1 decimal); R2 is a fraction (3 decimals),
    so we round them separately to keep the small R2 differences visible.
    """
    df = pd.DataFrame(results).T[["mae", "rmse", "medae", "r2"]]
    df[["mae", "rmse", "medae"]] = df[["mae", "rmse", "medae"]].round(1)
    df["r2"] = df["r2"].round(3)
    return df
