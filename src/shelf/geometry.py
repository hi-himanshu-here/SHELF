"""Warehouse geometry and route-distance calculation.

The layout (verified from Storage_Location.csv):
  * Aisles run along the X axis and are stacked along the Y axis.
  * A main travel corridor runs along X = 66 (the column of navigation
    support points LC-01..), which is where a picker enters/leaves an aisle.
  * The central depot (start/end of a pick tour) sits on that corridor.

So a realistic picker does NOT walk in a straight Euclidean line through
racks. They travel along the corridor in Y, turn into an aisle, and walk in X.
We therefore use an **aisle-aware Manhattan distance**:

    distance(a, b) = |xa - CORRIDOR_X| + |ya - yb| + |xb - CORRIDOR_X|   if a and b
                     are in different aisles (must return to the corridor)

    distance(a, b) = |xa - xb| + |ya - yb|                              if same aisle

This is a standard single-block warehouse routing approximation and is far more
defensible than Euclidean distance for walking through racks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data_io

# X coordinate of the main travel corridor (from the support-point column).
CORRIDOR_X = 66.0


def build_location_lookup() -> dict[str, tuple[float, float]]:
    """Map each storage-location code -> (x, y) in metres.

    Returns a plain dict for fast lookups during routing. Locations missing
    coordinates (a few special expedition/receiving zones) are simply absent;
    callers skip them.
    """
    loc = data_io.load_storage_locations()
    return {row.location: (row.x, row.y) for row in loc.itertuples(index=False)}


def depot_xy(lookup: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """A reasonable depot: on the corridor, at the lowest Y (warehouse entrance)."""
    min_y = min(y for _, y in lookup.values())
    return (CORRIDOR_X, min_y)


def _aisle_of(x: float) -> float:
    """Group a location into an aisle 'row' by its Y band is not needed here;
    we approximate same-aisle by matching Y (a shelf run shares one Y line)."""
    # Kept as a hook; same-aisle logic in pair_distance uses Y directly.
    return x


def pair_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Aisle-aware Manhattan distance between two (x, y) points.

    If the two points share (nearly) the same Y, they are in the same aisle run
    and we can walk directly in X. Otherwise the picker returns to the corridor,
    travels in Y, and enters the other aisle.
    """
    ax, ay = a
    bx, by = b
    same_aisle = abs(ay - by) < 1e-6
    if same_aisle:
        return abs(ax - bx)
    # Different aisle: out to corridor, along Y, back in.
    return abs(ax - CORRIDOR_X) + abs(ay - by) + abs(bx - CORRIDOR_X)


def route_distance(
    locations: list[str],
    lookup: dict[str, tuple[float, float]],
    depot: tuple[float, float] | None = None,
    order_stops: bool = False,
) -> float:
    """Total walking distance for a pick tour visiting `locations`.

    Parameters
    ----------
    locations : the storage-location codes to visit (in given order).
    lookup    : location -> (x, y) map from build_location_lookup().
    depot     : start/end point; defaults to the warehouse entrance.
    order_stops : if True, greedily reorder stops nearest-neighbour from the
                  depot (a simple routing heuristic). If False, visit in the
                  given sequence (models the 'as-recorded' order).

    Locations without coordinates are skipped (a small number of special zones).
    The tour starts and ends at the depot.
    """
    pts = [lookup[loc] for loc in locations if loc in lookup]
    if not pts:
        return 0.0
    if depot is None:
        depot = depot_xy(lookup)

    if order_stops:
        pts = _nearest_neighbour_order(pts, depot)

    total = 0.0
    current = depot
    for p in pts:
        total += pair_distance(current, p)
        current = p
    total += pair_distance(current, depot)  # return to depot
    return total


def _nearest_neighbour_order(
    pts: list[tuple[float, float]], start: tuple[float, float]
) -> list[tuple[float, float]]:
    """Greedy nearest-neighbour ordering of stops (a classic routing heuristic)."""
    remaining = pts.copy()
    ordered: list[tuple[float, float]] = []
    current = start
    while remaining:
        nxt = min(remaining, key=lambda p: pair_distance(current, p))
        ordered.append(nxt)
        remaining.remove(nxt)
        current = nxt
    return ordered


def spatial_spread(locations: list[str], lookup: dict[str, tuple[float, float]]) -> float:
    """Spread of pick locations: mean distance of stops from their centroid.

    A compact order (all picks near each other) has low spread; an order whose
    items are scattered across the warehouse has high spread. Useful as a
    feature and known at order-release time.
    """
    pts = np.array([lookup[loc] for loc in locations if loc in lookup], dtype=float)
    if len(pts) < 2:
        return 0.0
    centroid = pts.mean(axis=0)
    return float(np.mean(np.sqrt(((pts - centroid) ** 2).sum(axis=1))))
