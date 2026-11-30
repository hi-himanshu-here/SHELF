"""Retrieval anomaly detection (Task B).

IMPORTANT FRAMING: the dataset has NO recorded picking-error label (no
mismatch, rescan, correction or return-to-shelf field). So we cannot train or
evaluate a supervised "error detector". Instead we flag *anomalous* picks -
retrievals that look unusual compared with similar picks. An anomaly is a
candidate worth inspecting, NOT proof of an error.

Two approaches, so we can compare (rubric wants >=2 alternatives):

  1. Statistical tolerance baseline (transparent):
     For each (product, size) group, flag picks whose quantity or location
     usage sits beyond a robust z-score threshold (median +/- k * MAD).

  2. Isolation Forest (unsupervised ML):
     Learns a multivariate notion of "normal" pick behaviour and scores each
     pick by how easily it is isolated. Good for catching combinations that no
     single-column rule would notice.

We report how many picks each method flags, their agreement, and show example
flagged rows. We do NOT report precision/recall/accuracy, because there is no
ground truth to measure them against.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config


def _robust_z(values: pd.Series) -> pd.Series:
    """Robust z-score using median and MAD (resistant to outliers)."""
    med = values.median()
    mad = (values - med).abs().median()
    if mad == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return 0.6745 * (values - med) / mad  # 0.6745 makes MAD ~ std for normal data


def statistical_tolerance_flags(picks: pd.DataFrame, k: float = 3.5) -> pd.Series:
    """Baseline: flag picks that are extreme within their product group.

    We combine two robust-z signals, because quantity alone is uninformative
    here (almost every pick is a single unit, so its within-product spread is
    zero). The more telling oddity is an out-of-range SIZE for a given product
    (e.g. a size value of 285 for a shoe), plus unusually large quantities.

    Parameters
    ----------
    picks : pick-line table with columns reference, quantity_to_pick, size_us.
    k     : robust z-score threshold; larger k = fewer, more extreme flags.

    Returns a boolean Series aligned to `picks`.
    """
    z_qty = picks.groupby("reference")["quantity_to_pick"].transform(_robust_z)
    z_size = picks.groupby("reference")["size_us"].transform(_robust_z)
    # Also catch globally implausible sizes (a shoe size should be well under ~50).
    implausible_size = picks["size_us"] > 50
    return (z_qty.abs() > k) | (z_size.abs() > k) | implausible_size


def build_pick_features(picks: pd.DataFrame) -> pd.DataFrame:
    """Numeric features describing each pick, for the Isolation Forest.

    Uses only fields available at/along the pick: quantity, size, and how busy
    the wave and location are. No post-hoc error information is used.
    """
    df = picks.copy()
    wave_size = df.groupby("wave_number")["reference"].transform("size")
    loc_freq = df.groupby("location")["reference"].transform("size")
    out = pd.DataFrame({
        "quantity_to_pick": df["quantity_to_pick"].fillna(0.0),
        "size_us": df["size_us"].fillna(df["size_us"].median()),
        "wave_num_picks": wave_size.astype(float),
        "location_frequency": loc_freq.astype(float),
    })
    return out


def isolation_forest_scores(picks: pd.DataFrame, contamination: float = 0.02):
    """Fit an Isolation Forest and return (anomaly_score, is_flagged).

    contamination = expected fraction of anomalies (we assume ~2%). The score is
    the model's anomaly score (higher = more anomalous).
    """
    feats = build_pick_features(picks)
    scaler = StandardScaler()
    X = scaler.fit_transform(feats.values)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X)
    # decision_function: lower = more anomalous. Flip so higher = more anomalous.
    score = -model.decision_function(X)
    flagged = model.predict(X) == -1
    return pd.Series(score, index=picks.index), pd.Series(flagged, index=picks.index)
