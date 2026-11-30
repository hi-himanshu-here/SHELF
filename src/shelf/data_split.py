"""Chronological train / validation / test split.

Why chronological (not random): the deployment use case is estimating effort
for *future* orders at release time. A random split would place orders from the
same wave/day on both sides, leaking information and inflating scores.

We sort by creation_date and cut:
    oldest ------------------- newest
    [       train        ][ val ][ test ]

The test set is the most recent slice and is never used for tuning.
"""
from __future__ import annotations

import pandas as pd

from . import config


def chronological_split(table: pd.DataFrame):
    """Return (train_df, val_df, test_df) sorted by time.

    Fractions come from config: TEST_FRACTION of all time is the test set, and
    VALIDATION_FRACTION of the remaining (training) span is the validation set.
    """
    table = table.sort_values("creation_date").reset_index(drop=True)
    n = len(table)

    test_start = int(n * (1 - config.TEST_FRACTION))
    train_val = table.iloc[:test_start]
    test = table.iloc[test_start:]

    val_start = int(len(train_val) * (1 - config.VALIDATION_FRACTION))
    train = train_val.iloc[:val_start]
    val = train_val.iloc[val_start:]

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
