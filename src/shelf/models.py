"""The ML model progression for route-distance regression.

The rubric asks for an *improvement process*: start simple and interpretable,
then move to more expressive models, ending with a neural network. We build:

  1. Ridge regression        - classic, interpretable linear baseline (course
                               "classic ML": regularised linear regression).
  2. Random Forest           - captures nonlinear interactions between order
                               size, spread and product mix.
  3. HistGradientBoosting    - usually the strongest tabular model; our main
                               "advanced classic" contender.
  4. Keras MLP (neural net)  - the required neural network; tests whether a
                               small dense network can match/beat the trees.

Every model is wrapped in a scikit-learn Pipeline with a StandardScaler so that
preprocessing is fit on TRAIN ONLY and applied consistently - no leakage.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def build_ridge() -> Pipeline:
    """Regularised linear regression. Scaling matters for the penalty term."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=config.RANDOM_SEED)),
    ])


def build_random_forest() -> Pipeline:
    """Bagged trees. No scaling needed, but we keep the pipeline shape uniform."""
    return Pipeline([
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        )),
    ])


def build_hist_gbr() -> Pipeline:
    """Histogram gradient boosting - strong, fast tabular regressor."""
    return Pipeline([
        ("model", HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_depth=None,
            l2_regularization=1.0,
            random_state=config.RANDOM_SEED,
        )),
    ])


class KerasMLPRegressor:
    """A dense neural network wrapped with a scikit-like fit/predict API.

    Both the features AND the target are standardised (fit on train only). We
    standardise the target - rather than log-transforming it - because an
    earlier log-transform version exponentiated small errors on the few huge
    orders into large metre errors and wrecked the MAE. Standardising keeps the
    loss well-scaled while predicting back in the original metric space cleanly.

    A Huber loss makes training robust to the long right tail of giant orders
    without the instability the log transform caused.
    """

    def __init__(self, epochs: int = 150, batch_size: int = 128):
        self.epochs = epochs
        self.batch_size = batch_size
        self.x_scaler = StandardScaler()
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.model = None

    def _build_network(self, n_features: int):
        # Imported lazily so the rest of the package works without TensorFlow.
        from tensorflow import keras
        from tensorflow.keras import layers

        keras.utils.set_random_seed(config.RANDOM_SEED)
        net = keras.Sequential([
            layers.Input(shape=(n_features,)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.15),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.1),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),  # predict standardised distance
        ])
        net.compile(optimizer=keras.optimizers.Adam(1e-3),
                    loss=keras.losses.Huber(delta=1.0))
        return net

    def _scale_y(self, y):
        return (np.asarray(y, dtype=float) - self.y_mean_) / self.y_std_

    def _unscale_y(self, y):
        return y * self.y_std_ + self.y_mean_

    def fit(self, X, y, validation_data=None):
        from tensorflow import keras

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)

        Xs = self.x_scaler.fit_transform(X)
        ys = self._scale_y(y)
        self.model = self._build_network(Xs.shape[1])

        val = None
        if validation_data is not None:
            Xv, yv = validation_data
            val = (self.x_scaler.transform(np.asarray(Xv, dtype=float)),
                   self._scale_y(yv))

        early = keras.callbacks.EarlyStopping(
            monitor="val_loss" if val else "loss",
            patience=15, restore_best_weights=True,
        )
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss" if val else "loss", factor=0.5, patience=6,
        )
        self.model.fit(
            Xs, ys,
            validation_data=val,
            epochs=self.epochs, batch_size=self.batch_size,
            verbose=0, callbacks=[early, reduce_lr],
        )
        return self

    def predict(self, X):
        Xs = self.x_scaler.transform(np.asarray(X, dtype=float))
        pred = self.model.predict(Xs, verbose=0).ravel()
        return self._unscale_y(pred)
