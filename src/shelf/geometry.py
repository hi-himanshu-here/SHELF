"""Warehouse geometry: walking distances and pick-tour routing.

Layout facts taken from the data:
  * Storage racks sit on horizontal rack rows (constant y). Each row is
    accessed from the cross-aisle whose y is the nearest navigation support
    point (within ACCESS_TOL = 60 m; rack rows sit 29-58 m either side of a cross-aisle).
  * Three vertical corridors (x = 66, 403, 686) connect the rows. The right
    corridor only exists for y >= 631.
  * The depot is the first support point, (66, -29).

Distance between two slots is the shortest walk on a corridor graph: leave the
row through the nearest corridor on either side, travel the graph, enter the
other row. Two slots on the same row segment (no corridor between them) are
simply |dx| apart. Vertical (z) travel is ignored.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path

from . import data_io

ACCESS_TOL = 60.0


class Warehouse:
    def __init__(self):
        sp = data_io.load_support_points()
        self.nodes = [(float(r.x), float(r.y)) for r in sp.itertuples()]
        self.node_id = {n: i for i, n in enumerate(self.nodes)}
        n = len(self.nodes)
        w = np.zeros((n, n))
        for (x1, y1), i in self.node_id.items():
            for (x2, y2), j in self.node_id.items():
                if i >= j:
                    continue
                vertical = x1 == x2 and not any(
                    x == x1 and min(y1, y2) < y < max(y1, y2) for x, y in self.nodes)
                horizontal = y1 == y2 and not any(
                    y == y1 and min(x1, x2) < x < max(x1, x2) for x, y in self.nodes)
                if vertical or horizontal:
                    w[i, j] = w[j, i] = abs(x1 - x2) + abs(y1 - y2)
        self.graph_dist = shortest_path(w, directed=False)
        if np.isinf(self.graph_dist).any():
            raise ValueError("corridor graph is not connected")
        self.depot = self.node_id[(66.0, -29.0)]

        loc = data_io.load_storage_locations().dropna(subset=["x", "y"])
        support_y = np.array(sorted({y for _, y in self.nodes}))
        self.slots: dict[str, int] = {}
        self._rows = []
        for r in loc.itertuples():
            ay = support_y[np.abs(support_y - r.y).argmin()]
            if abs(ay - r.y) > ACCESS_TOL:
                continue
            corr_x = sorted({x for x, y in self.nodes if y == ay})
            left = max((c for c in corr_x if c <= r.x), default=None)
            right = min((c for c in corr_x if c >= r.x), default=None)
            exits = [(c, abs(r.x - c)) for c in (left, right) if c is not None]
            self.slots[r.location] = len(self._rows)
            self._rows.append((r.x, float(ay), left, right, exits))

    def has(self, location: str) -> bool:
        return location in self.slots

    def xy(self, location: str) -> tuple[float, float]:
        x, y, *_ = self._rows[self.slots[location]]
        return x, y

    def matrix(self, locations: list[str]) -> np.ndarray:
        """Pairwise walking distances between slots; index 0 is the depot."""
        idx = [self.slots[l] for l in locations]
        n = len(idx) + 1
        ids = np.zeros((n, 2), dtype=int)
        d = np.full((n, 2), np.inf)
        ids[0, 0], d[0, 0] = self.depot, 0.0
        for k, i in enumerate(idx, start=1):
            _, ay, _, _, exits = self._rows[i]
            for m, (c, dist) in enumerate(exits):
                ids[k, m] = self.node_id[(c, ay)]
                d[k, m] = dist
        best = np.full((n, n), np.inf)
        for a in range(2):
            for b in range(2):
                cost = (d[:, a][:, None] + d[:, b][None, :]
                        + self.graph_dist[np.ix_(ids[:, a], ids[:, b])])
                best = np.minimum(best, cost)
        # Same row and same corridor-to-corridor segment: walk straight along it.
        seg = np.array([(self._rows[i][1], self._rows[i][2], self._rows[i][3])
                        for i in idx], dtype=float)
        xs = np.array([self._rows[i][0] for i in idx], dtype=float)
        seg = np.nan_to_num(seg, nan=-1.0)
        same = (seg[:, None, :] == seg[None, :, :]).all(axis=2)
        direct = np.abs(xs[:, None] - xs[None, :])
        inner = best[1:, 1:]
        best[1:, 1:] = np.where(same, np.minimum(inner, direct), inner)
        np.fill_diagonal(best, 0.0)
        return best


def tour_length(dist: np.ndarray, order: list[int]) -> float:
    """Length of depot(0) -> order -> depot(0)."""
    path = [0, *order, 0]
    return float(sum(dist[a, b] for a, b in zip(path[:-1], path[1:])))


def nearest_neighbour(dist: np.ndarray) -> list[int]:
    remaining = set(range(1, len(dist)))
    order, cur = [], 0
    while remaining:
        nxt = min(remaining, key=lambda j: dist[cur, j])
        order.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    return order


def two_opt(dist: np.ndarray, order: list[int], max_passes: int = 20) -> list[int]:
    """Improve a tour with 2-opt swaps (depot fixed at both ends)."""
    path = [0, *order, 0]
    for _ in range(max_passes):
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                delta = (dist[path[i - 1], path[j]] + dist[path[i], path[j + 1]]
                         - dist[path[i - 1], path[i]] - dist[path[j], path[j + 1]])
                if delta < -1e-9:
                    path[i:j + 1] = path[i:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return path[1:-1]


def route(dist: np.ndarray, method: str) -> float:
    """Tour length under a routing policy: 'recorded' | 'nn' | 'nn2opt'."""
    if len(dist) == 1:
        return 0.0
    if method == "recorded":
        return tour_length(dist, list(range(1, len(dist))))
    order = nearest_neighbour(dist)
    if method == "nn2opt":
        order = two_opt(dist, order)
    return tour_length(dist, order)
