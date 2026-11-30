"""Chronological splitting, metrics, tuning/evaluation loop and bootstrap CIs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error, median_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)

from . import config, models

STOCHASTIC = {"Random Forest", "Neural Net (MLP)"}


def chronological_split(df: pd.DataFrame, time_col: str):
    """Approximate 60/20/20 split without breaking a calendar day."""
    t = df[time_col].dt.normalize()
    times = t.sort_values(kind="stable").reset_index(drop=True)
    n = len(times)
    test_cut = times.iloc[int(n * (1 - config.TEST_FRACTION))]
    val_cut = times.iloc[int(n * (1 - config.TEST_FRACTION - config.VALIDATION_FRACTION))]
    train = df[t < val_cut]
    val = df[(t >= val_cut) & (t < test_cut)]
    test = df[t >= test_cut]
    if any(part.empty for part in (train, val, test)):
        raise ValueError("Chronological evaluation requires three nonempty day-separated splits")
    return train, val, test


def regression_metrics(y, p) -> dict:
    return {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "medae": median_absolute_error(y, p), "r2": r2_score(y, p)}


def classification_metrics(y, s, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (s >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "brier": brier_score_loss(y, np.clip(s, 0, 1)),
            "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "flag_rate": float(pred.mean())}


def best_f1_threshold(y, s) -> float:
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    return float(max(cands, key=lambda t: f1_score(y, (s >= t).astype(int), zero_division=0)))


def run_comparison(X, y, split_idx, factories_fn, classify: bool, seeds=config.SEEDS):
    """Tune each model on validation, evaluate on test; repeat stochastic models.

    X / y are aligned numpy arrays; split_idx = (train, val, test) positional indices.
    Returns the summary and first-seed validation and test predictions.
    """
    tr, va, te = split_idx
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    rows, val_preds, test_preds = {}, {}, {}
    names = list(factories_fn(0).keys())
    for name in names:
        n_seeds = len(seeds) if name in STOCHASTIC else 1
        cands0 = factories_fn(seeds[0])[name]
        best_i, best_val = 0, None
        for i, make in enumerate(cands0):
            if len(cands0) == 1:
                break
            m = models.fit_model(make(), Xtr, ytr, Xva, yva)
            s = models.score(m, Xva, classify)
            v = (-average_precision_score(yva, s)) if classify else mean_absolute_error(yva, s)
            if best_val is None or v < best_val:
                best_i, best_val = i, v
        per_seed = []
        for seed in seeds[:n_seeds]:
            m = models.fit_model(factories_fn(seed)[name][best_i](), Xtr, ytr, Xva, yva)
            sv, st = models.score(m, Xva, classify), models.score(m, Xte, classify)
            if classify:
                met = classification_metrics(yte, st, best_f1_threshold(yva, sv))
                met["validation_ap"] = average_precision_score(yva, sv)
            else:
                met = regression_metrics(yte, st)
                met["validation_mae"] = mean_absolute_error(yva, sv)
            per_seed.append(met)
            if seed == seeds[0]:
                val_preds[name], test_preds[name] = sv, st
        frame = pd.DataFrame(per_seed)
        rows[name] = {**frame.mean().to_dict(),
                      **{f"{k}_sd": v for k, v in frame.std(ddof=0).to_dict().items()},
                      "n_seeds": n_seeds}
    return pd.DataFrame(rows).T, val_preds, test_preds


def residual_tolerance(y_val, p_val, y_test, p_test, level: float = 0.9) -> dict:
    """Empirical error band; measure later coverage rather than guarantee it."""
    width = float(np.quantile(np.abs(y_val - p_val), level, method="higher"))
    return {"target_coverage": level, "half_width_m": width,
            "test_coverage": float(np.mean(np.abs(y_test - p_test) <= width))}


def paired_bootstrap_mae(y, p_base, p_model, n=1000, seed=0) -> dict:
    """95% CI of MAE(base) - MAE(model) over test rows (positive = model better)."""
    rng = np.random.default_rng(seed)
    err_b, err_m = np.abs(y - p_base), np.abs(y - p_model)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    diff = err_b[idx].mean(1) - err_m[idx].mean(1)
    return {"mean": float(err_b.mean() - err_m.mean()),
            "ci_low": float(np.quantile(diff, 0.025)), "ci_high": float(np.quantile(diff, 0.975))}


def paired_bootstrap_prauc(y, s_base, s_model, n=500, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        diffs.append(average_precision_score(y[i], s_model[i]) - average_precision_score(y[i], s_base[i]))
    return {"mean": float(average_precision_score(y, s_model) - average_precision_score(y, s_base)),
            "ci_low": float(np.quantile(diffs, 0.025)), "ci_high": float(np.quantile(diffs, 0.975))}


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
