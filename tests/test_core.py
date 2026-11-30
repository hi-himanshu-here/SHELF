"""Structural checks only; no metric values are hard-coded."""
import numpy as np
import pandas as pd

from shelf import config, evaluate as ev, geometry
from shelf.data_io import normalise_size
from shelf.simulate import lpt, pack_locations
from shelf.tables import _add_history


def test_size_normalisation():
    assert list(normalise_size(pd.Series([85, 9.5, 105]))) == [8.5, 9.5, 10.5]


def test_split_is_chronological_and_disjoint():
    t = pd.date_range("2023-01-01", periods=500, freq="h")
    df = pd.DataFrame({"t": np.repeat(t, 2)})
    tr, va, te = ev.chronological_split(df, "t")
    assert tr.t.max() < va.t.min() <= va.t.max() < te.t.min()
    assert tr.t.max().date() < va.t.min().date() < te.t.min().date()
    assert len(tr) + len(va) + len(te) == len(df)


def test_two_opt_never_worse_than_nn():
    rng = np.random.default_rng(0)
    pts = rng.random((12, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    assert geometry.route(d, "nn2opt") <= geometry.route(d, "nn") + 1e-9


def test_lpt_balances():
    costs = np.array([9, 8, 7, 6, 5, 4.0])
    loads = np.bincount(lpt(costs, 2), weights=costs, minlength=2)
    assert loads.max() - loads.min() <= costs.max()


def test_tolerance_is_fit_on_validation_and_checked_on_test():
    result = ev.residual_tolerance(np.array([1, 3]), np.array([0, 0]),
                                   np.array([3, 10]), np.array([0, 0]))
    assert result["half_width_m"] == 3
    assert result["test_coverage"] == 0.5


def test_shortage_history_ignores_same_day_and_future_outcomes():
    rows = pd.DataFrame({"day": pd.date_range("2023-01-01", periods=3).repeat(2),
                         "reference": ["a", "b"] * 3, "size_us": 8, "ordered": 1,
                         "is_short": [0, 1, 1, 1, 1, 1]})
    before = _add_history(rows)
    rows.loc[rows.day >= rows.day[2], "is_short"] = 0
    after = _add_history(rows)
    pd.testing.assert_frame_equal(before.iloc[:4].filter(like="hist_"), after.iloc[:4].filter(like="hist_"))
    assert before.loc[2, "hist_ref_rate"] < before.loc[3, "hist_ref_rate"]


def test_batching_conserves_units_when_one_location_exceeds_capacity():
    cap = config.BATCH_CAPACITY_UNITS
    carts = list(pack_locations([1, 2], {1: cap + 2, 2: 3}))
    assert carts == [([1], cap), ([1, 2], 5)]
