"""Transparent, non-ML baselines the ML models must beat.

These encode the "simple rules" a warehouse planner might use today. If a
machine-learning model cannot beat these, it is not earning its complexity.

Baseline 0a - global mean: predict the average route distance for every order.
Baseline 0b - per-line rule: distance grows linearly with the number of picks
              (fit a single slope on the training data). This mirrors the
              "count-based" heuristic the proposal says current practice uses.
"""
from __future__ import annotations

import numpy as np


class MeanBaseline:
    """Predict the training-set mean route distance for every order."""

    def __init__(self):
        self.mean_ = 0.0

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(shape=len(X), fill_value=self.mean_)


class PerLineBaseline:
    """Distance = intercept + slope * num_distinct_locs.

    A one-feature linear rule: the more distinct locations an order touches, the
    farther the walk. This is the honest "simple operational rule" to beat.
    """

    def __init__(self, loc_column_index: int):
        # index of 'num_distinct_locs' inside the feature matrix
        self.loc_idx = loc_column_index
        self.intercept_ = 0.0
        self.slope_ = 0.0

    def fit(self, X, y):
        locs = np.asarray(X)[:, self.loc_idx].astype(float)
        y = np.asarray(y, dtype=float)
        # Ordinary least squares for a single predictor.
        self.slope_, self.intercept_ = np.polyfit(locs, y, deg=1)
        return self

    def predict(self, X):
        locs = np.asarray(X)[:, self.loc_idx].astype(float)
        return self.intercept_ + self.slope_ * locs
