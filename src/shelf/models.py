"""Model zoo: baselines -> classic ML -> trees -> neural network.

Every model exposes fit(X, y) / predict(X) for regression and
fit(X, y) / predict_proba(X)[:, 1] for classification (via `Scorer`).
Preprocessing (median imputation + scaling) is part of each pipeline, so it is
fitted on training rows only.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

class MeanBaseline(BaseEstimator):
    """Regression: predict the training mean. Classification: the prevalence."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)

    def predict_proba(self, X):
        p = np.full(len(X), self.mean_)
        return np.column_stack([1 - p, p])


class SingleFeatureRule(BaseEstimator):
    """The 'simple rule' baseline: a linear / logistic fit on ONE count feature."""

    def __init__(self, column: int, classify: bool = False):
        self.column = column
        self.classify = classify

    def fit(self, X, y):
        x = np.asarray(X, dtype=float)[:, [self.column]]
        if self.classify:
            self.m_ = LogisticRegression().fit(x, y)
        else:
            self.m_ = LinearRegression().fit(x, y)
        return self

    def predict(self, X):
        return self.m_.predict(np.asarray(X, dtype=float)[:, [self.column]])

    def predict_proba(self, X):
        return self.m_.predict_proba(np.asarray(X, dtype=float)[:, [self.column]])


class KerasMLP(BaseEstimator):
    """Dense neural network for regression (standardised target) or classification."""

    def __init__(self, classify=False, hidden=(64, 32), dropout=0.1, lr=1e-3,
                 epochs=100, batch_size=128, seed=0):
        self.classify, self.hidden, self.dropout = classify, hidden, dropout
        self.lr, self.epochs, self.batch_size, self.seed = lr, epochs, batch_size, seed

    def fit(self, X, y, validation=None):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow import keras
        from tensorflow.keras import layers

        keras.utils.set_random_seed(self.seed)
        self.pre_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Xs = self.pre_.fit_transform(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        self.mu_, self.sd_ = (0.0, 1.0) if self.classify else (y.mean(), y.std() or 1.0)
        ys = (y - self.mu_) / self.sd_
        net = keras.Sequential([layers.Input(shape=(Xs.shape[1],))])
        for h in self.hidden:
            net.add(layers.Dense(h, activation="relu"))
            net.add(layers.Dropout(self.dropout))
        net.add(layers.Dense(1, activation="sigmoid" if self.classify else None))
        net.compile(optimizer=keras.optimizers.Adam(self.lr),
                    loss="binary_crossentropy" if self.classify else keras.losses.Huber())
        val = None
        if validation is not None:
            Xv, yv = validation
            val = (self.pre_.transform(np.asarray(Xv, dtype=float)),
                   (np.asarray(yv, dtype=float) - self.mu_) / self.sd_)
        cb = [keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                            monitor="val_loss" if val else "loss"),
              keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4,
                                                monitor="val_loss" if val else "loss")]
        net.fit(Xs, ys, validation_data=val, epochs=self.epochs, batch_size=self.batch_size,
                verbose=0, callbacks=cb)
        self.net_ = net
        return self

    def _raw(self, X):
        return self.net_.predict(self.pre_.transform(np.asarray(X, dtype=float)),
                                 verbose=0, batch_size=4096).ravel()

    def predict(self, X):
        return self._raw(X) * self.sd_ + self.mu_

    def predict_proba(self, X):
        p = self._raw(X)
        return np.column_stack([1 - p, p])


def regressors(seed: int, rule_col: int):
    """name -> list of candidate factories (tuned on validation when >1)."""
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Mean baseline": [lambda: MeanBaseline()],
        "Count rule (n_lines)": [lambda: SingleFeatureRule(rule_col)],
        "Linear Regression": [lambda: make_pipeline(imp(), StandardScaler(), LinearRegression())],
        "Random Forest": [lambda m=m: make_pipeline(imp(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=m, n_jobs=-1, random_state=seed))
            for m in (3, 10, 30)],
        "Gradient Boosting": [lambda lr=lr, d=d: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=lr, max_depth=d, l2_regularization=1.0,
            random_state=seed) for lr in (0.03, 0.1) for d in (3, None)],
        "Neural Net (MLP)": [lambda h=h: KerasMLP(classify=False, hidden=h, seed=seed)
                             for h in ((32,), (64, 32), (128, 64, 32))],
    }


def classifiers(seed: int, rule_col: int):
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Prevalence baseline": [lambda: MeanBaseline()],
        "Single-feature rule": [lambda: SingleFeatureRule(rule_col, classify=True)],
        "Logistic Regression": [lambda c=c: make_pipeline(
            imp(), StandardScaler(), LogisticRegression(max_iter=1000, C=c))
            for c in (0.1, 1.0, 10.0)],
        "Random Forest": [lambda m=m: make_pipeline(imp(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=m, n_jobs=-1, random_state=seed))
            for m in (5, 20, 60)],
        "Gradient Boosting": [lambda lr=lr, d=d: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=lr, max_depth=d, l2_regularization=1.0,
            random_state=seed) for lr in (0.03, 0.1) for d in (3, None)],
        "Neural Net (MLP)": [lambda h=h: KerasMLP(classify=True, hidden=h, seed=seed)
                             for h in ((32,), (64, 32), (128, 64, 32))],
    }


def fit_model(model, X_train, y_train, X_val=None, y_val=None):
    """Fit; the neural net uses the validation rows for early stopping."""
    if isinstance(model, KerasMLP):
        return model.fit(X_train, y_train, validation=(X_val, y_val))
    return model.fit(X_train, y_train)


def score(model, X, classify: bool):
    return model.predict_proba(X)[:, 1] if classify else model.predict(X)
