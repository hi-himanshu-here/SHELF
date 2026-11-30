"""Lightweight tests for the leakage-sensitive and correctness-critical logic.

Run:  .venv\\Scripts\\python.exe -m pytest tests -q
These are fast checks, not exhaustive - they guard the parts most likely to
silently corrupt results (the geometry, the split boundaries, the target).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from shelf import geometry, data_split
import pandas as pd


def test_pair_distance_same_aisle_is_x_only():
    # Two points on the same Y (same aisle run) -> straight-line X distance.
    assert geometry.pair_distance((100, 50), (140, 50)) == 40


def test_pair_distance_different_aisle_uses_corridor():
    # Different Y -> out to corridor, along Y, back in.
    a, b = (100, 0), (200, 90)
    expected = abs(100 - geometry.CORRIDOR_X) + 90 + abs(200 - geometry.CORRIDOR_X)
    assert geometry.pair_distance(a, b) == expected


def test_route_distance_empty_is_zero():
    assert geometry.route_distance([], {}) == 0.0


def test_nearest_neighbour_never_longer_than_naive():
    # On a small fixed layout, optimised route distance should not exceed the
    # as-recorded order (the heuristic can only help or tie).
    lookup = {"A": (100, 0), "B": (500, 0), "C": (300, 0), "D": (200, 0)}
    seq = ["A", "B", "C", "D"]
    naive = geometry.route_distance(seq, lookup, order_stops=False)
    opt = geometry.route_distance(seq, lookup, order_stops=True)
    assert opt <= naive + 1e-9


def test_chronological_split_preserves_time_order():
    # The max date of train <= min date of val <= min date of test (no leakage).
    dates = pd.date_range("2023-01-01", periods=1000, freq="h")
    table = pd.DataFrame({"creation_date": dates, "route_distance_m": range(1000)})
    train, val, test = data_split.chronological_split(table)
    assert train["creation_date"].max() <= val["creation_date"].min()
    assert val["creation_date"].max() <= test["creation_date"].min()
    assert len(train) + len(val) + len(test) == len(table)


def test_batching_never_worse_than_single_order():
    # Picking several orders in one trip should never walk MORE than one trip
    # per order, because one shared depot round-trip replaces several.
    lookup = {"A": (100, 0), "B": (140, 0), "C": (300, 90)}
    depot = (geometry.CORRIDOR_X, 0)
    # Two "orders": [A] and [B, C].
    single = (geometry.route_distance(["A"], lookup, depot)
              + geometry.route_distance(["B", "C"], lookup, depot))
    batched = geometry.route_distance(["A", "B", "C"], lookup, depot)
    assert batched <= single + 1e-9
