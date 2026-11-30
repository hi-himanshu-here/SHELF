"""Operational simulation (Task C): does a smarter pick route save walking?

We compare two routing policies on the SAME orders, under the SAME layout and
distance model, so the comparison is fair:

  Policy A - "as recorded": visit each order's pick locations in the sequence
             they appear in the data (a proxy for current practice).
  Policy B - "nearest-neighbour route": greedily reorder each order's stops to
             visit the closest next location (a classic routing heuristic).

Metric: total aisle-aware walking distance (metres), summed over orders. We also
report per-order savings and workload balance across operators.

A second experiment (further down) adds MULTI-ORDER BATCHING: grouping the
orders in a wave into one shared pick trip, which is where the larger real
savings come from.

HONEST SCOPE: this is a simulation under stated assumptions (single-block
aisle-aware distance, one picker per trip, start/end at the depot). It
estimates savings; it is not a measured real-warehouse outcome.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data_io, geometry


def _order_locations(orders: pd.DataFrame, waves: pd.DataFrame) -> pd.DataFrame:
    """Return, per order, the ordered list of pick locations (as recorded).

    orderToCollect encodes the recorded collection sequence, so we sort by it to
    reconstruct the 'as recorded' route.
    """
    loc_map = (
        waves.groupby(["wave_number", "reference"])["location"]
        .agg(lambda s: s.mode().iat[0])
        .rename("location")
    )
    merged = orders.merge(
        loc_map, how="left",
        left_on=["wave_number", "reference"], right_index=True,
    )
    merged["order_to_collect"] = pd.to_numeric(
        merged["orderToCollect"], errors="coerce"
    )
    merged = merged.sort_values(["order_number", "order_to_collect"])
    return merged.groupby("order_number")["location"].apply(
        lambda s: [x for x in s.tolist() if isinstance(x, str)]
    )


def run_route_simulation(sample_orders: int | None = 5000) -> pd.DataFrame:
    """Compare as-recorded vs nearest-neighbour routing across orders.

    Parameters
    ----------
    sample_orders : limit to the first N orders for a quick run; None = all.

    Returns a per-order DataFrame with both distances and the saving.
    """
    orders = data_io.load_customer_orders()
    waves = data_io.load_picking_waves()
    lookup = geometry.build_location_lookup()
    depot = geometry.depot_xy(lookup)

    order_locs = _order_locations(orders, waves)
    if sample_orders is not None:
        order_locs = order_locs.iloc[:sample_orders]

    # operator per order (for workload balance)
    op_per_order = orders.groupby("order_number")["operator"].first()

    rows = []
    for order_number, locs in order_locs.items():
        if not locs:
            continue
        d_recorded = geometry.route_distance(locs, lookup, depot, order_stops=False)
        d_optimised = geometry.route_distance(locs, lookup, depot, order_stops=True)
        rows.append({
            "order_number": order_number,
            "operator": op_per_order.get(order_number, "unknown"),
            "num_stops": len(locs),
            "distance_recorded_m": d_recorded,
            "distance_optimised_m": d_optimised,
            "saving_m": d_recorded - d_optimised,
        })
    return pd.DataFrame(rows)


def summarise_simulation(sim: pd.DataFrame) -> dict:
    """Headline numbers for the policy comparison."""
    total_rec = sim["distance_recorded_m"].sum()
    total_opt = sim["distance_optimised_m"].sum()
    pct = 100 * (total_rec - total_opt) / total_rec if total_rec else 0.0
    # Workload balance: coefficient of variation of distance across operators.
    by_op = sim.groupby("operator")["distance_optimised_m"].sum()
    cv = float(by_op.std() / by_op.mean()) if by_op.mean() else 0.0
    return {
        "orders_simulated": int(len(sim)),
        "total_distance_recorded_m": float(total_rec),
        "total_distance_optimised_m": float(total_opt),
        "estimated_distance_saving_pct": round(float(pct), 2),
        "mean_saving_per_order_m": round(float(sim["saving_m"].mean()), 1),
        "workload_cv_across_operators": round(cv, 3),
    }


# ===========================================================================
# MULTI-ORDER BATCHING (Task C, extended)
# ===========================================================================
# Routing one order at a time means one depot round-trip PER ORDER. Real
# warehouses save walking by BATCHING several orders into one pick trip. The
# dataset already groups orders into "waves" (median ~4 orders / ~13 picks per
# wave, almost always one operator), so a wave is a defensible, data-supported
# batch unit - we are not inventing batches.
#
# We compare three policies on the same orders and distance model:
#   1. single_order        - each order is its own depot round-trip (baseline).
#   2. batch_as_recorded   - all orders in a wave in ONE trip, recorded order.
#   3. batch_optimised     - all orders in a wave in ONE trip, nearest-neighbour.
#
# The gap between (1) and (2) is the saving from fewer depot trips (batching);
# the gap between (2) and (3) is the saving from smarter routing within a trip.


def _locations_per_order(orders: pd.DataFrame, waves: pd.DataFrame):
    """Map order_number -> ordered list of pick locations (shared helper)."""
    return _order_locations(orders, waves)


def run_batching_simulation(sample_waves: int | None = 3000) -> pd.DataFrame:
    """Compare single-order vs. wave-batched picking, per wave.

    Parameters
    ----------
    sample_waves : limit to the first N waves for a quick run; None = all.

    Returns a per-wave DataFrame with the three policy distances.
    """
    orders = data_io.load_customer_orders()
    waves = data_io.load_picking_waves()
    lookup = geometry.build_location_lookup()
    depot = geometry.depot_xy(lookup)

    order_locs = _locations_per_order(orders, waves)
    # Which orders belong to each wave, and who picked the wave.
    wave_of_order = orders.groupby("order_number")["wave_number"].first()
    op_of_wave = orders.groupby("wave_number")["operator"].first()

    # Group orders by wave.
    wave_to_orders: dict[int, list[int]] = {}
    for order_number, wave in wave_of_order.items():
        wave_to_orders.setdefault(int(wave), []).append(order_number)

    wave_ids = list(wave_to_orders.keys())
    if sample_waves is not None:
        wave_ids = wave_ids[:sample_waves]

    rows = []
    for wave in wave_ids:
        order_ids = wave_to_orders[wave]

        # Policy 1: each order its own depot round-trip.
        single = sum(
            geometry.route_distance(order_locs.get(o, []), lookup, depot,
                                    order_stops=False)
            for o in order_ids
        )

        # Policies 2 & 3: one trip visiting ALL locations in the wave.
        all_locs = []
        for o in order_ids:
            all_locs.extend(order_locs.get(o, []))
        if not all_locs:
            continue
        batch_recorded = geometry.route_distance(all_locs, lookup, depot,
                                                 order_stops=False)
        batch_optimised = geometry.route_distance(all_locs, lookup, depot,
                                                  order_stops=True)

        rows.append({
            "wave_number": wave,
            "operator": op_of_wave.get(wave, "unknown"),
            "num_orders": len(order_ids),
            "num_stops": len(all_locs),
            "dist_single_order_m": single,
            "dist_batch_recorded_m": batch_recorded,
            "dist_batch_optimised_m": batch_optimised,
        })
    return pd.DataFrame(rows)


def summarise_batching(sim: pd.DataFrame) -> dict:
    """Headline numbers comparing the three batching policies."""
    tot_single = sim["dist_single_order_m"].sum()
    tot_batch = sim["dist_batch_recorded_m"].sum()
    tot_opt = sim["dist_batch_optimised_m"].sum()

    def pct(a, b):
        return round(100 * (a - b) / a, 2) if a else 0.0

    # Workload balance (CV of per-operator distance) under the best policy.
    by_op = sim.groupby("operator")["dist_batch_optimised_m"].sum()
    cv = float(by_op.std() / by_op.mean()) if by_op.mean() else 0.0

    return {
        "waves_simulated": int(len(sim)),
        "mean_orders_per_wave": round(float(sim["num_orders"].mean()), 2),
        "total_single_order_km": round(float(tot_single / 1000), 1),
        "total_batch_recorded_km": round(float(tot_batch / 1000), 1),
        "total_batch_optimised_km": round(float(tot_opt / 1000), 1),
        "saving_from_batching_pct": pct(tot_single, tot_batch),
        "saving_from_routing_pct": pct(tot_batch, tot_opt),
        "saving_total_pct": pct(tot_single, tot_opt),
        "workload_cv_across_operators": round(cv, 3),
    }
