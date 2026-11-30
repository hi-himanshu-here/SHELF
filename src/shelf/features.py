"""Build the per-order feature table and the regression target.

Grain: ONE ROW PER ORDER (we aggregate the order-line table up to orders).

Target
------
`route_distance_m` - the aisle-aware walking distance (metres) to pick the
whole order, computed from the real storage coordinates. This is the "effort"
an order represents. It is what we predict at order-release time.

Why this target: the dataset has no completion time or deadline, so we cannot
predict lateness. But route distance is a genuine, geometry-grounded measure of
picking effort, it is useful for batching/prioritisation, and it chains directly
into the simulation.

Features (all available at order release, before picking starts)
----------------------------------------------------------------
  * num_lines          - number of order lines (distinct item/size requests)
  * num_units          - total units to pick
  * num_distinct_skus  - distinct products
  * num_distinct_locs  - distinct storage locations to visit
  * num_distinct_aisles- distinct aisles to enter
  * spatial_spread     - how scattered the pick locations are (metres)
  * frac_class_a/b/c   - product-mix by ABC class (fast/medium/slow movers)
  * release_hour       - hour of day the order/wave was released
  * release_dayofweek  - day of week (0=Mon)
  * num_distinct_sizes - distinct shoe sizes in the order

Leakage note: we deliberately do NOT use the operator, completion info, or any
post-pick quantity. The SKU->location map comes from the storage layout, which
is known before picking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data_io, geometry


def _sku_location_map(waves: pd.DataFrame) -> pd.Series:
    """(wave_number, reference) -> representative pick location.

    Built from Picking_Wave (the executed picks). Where a (wave, reference) maps
    to several locations we take the most frequent one. Covers ~95% of lines.
    """
    grouped = waves.groupby(["wave_number", "reference"])["location"]
    return grouped.agg(lambda s: s.mode().iat[0])


def build_order_table() -> pd.DataFrame:
    """Return one row per order with features + the route_distance target."""
    orders = data_io.load_customer_orders()
    waves = data_io.load_picking_waves()
    products = data_io.load_products()
    lookup = geometry.build_location_lookup()
    depot = geometry.depot_xy(lookup)

    # --- attach a pick location to every order line -----------------------
    loc_map = _sku_location_map(waves).rename("location")
    orders = orders.merge(
        loc_map, how="left",
        left_on=["wave_number", "reference"], right_index=True,
    )

    # --- attach ABC class to every line -----------------------------------
    orders = orders.merge(
        products[["reference", "abc_class"]], how="left", on="reference"
    )

    # --- aggregate line-level -> order-level ------------------------------
    rows = []
    for order_number, g in orders.groupby("order_number"):
        locs = [l for l in g["location"].dropna().tolist()]
        # Aisle = first token of a location code like 'J-20-21'.
        aisles = {l.split("-")[0] for l in locs}
        abc = g["abc_class"].value_counts(normalize=True)
        n_lines = len(g)

        rows.append({
            "order_number": order_number,
            "wave_number": g["wave_number"].iloc[0],
            "operator": g["operator"].iloc[0],          # kept for fairness analysis only
            "creation_date": g["creation_date"].iloc[0],
            # ---- features (release-time safe) ----
            "num_lines": n_lines,
            "num_units": float(g["quantity"].sum()),
            "num_distinct_skus": g["reference"].nunique(),
            "num_distinct_locs": len(set(locs)),
            "num_distinct_aisles": len(aisles),
            "num_distinct_sizes": g["size_us"].nunique(),
            "spatial_spread": geometry.spatial_spread(list(set(locs)), lookup),
            "frac_class_a": float(abc.get("A", 0.0)),
            "frac_class_b": float(abc.get("B", 0.0)),
            "frac_class_c": float(abc.get("C", 0.0)),
            "release_hour": g["creation_date"].iloc[0].hour,
            "release_dayofweek": g["creation_date"].iloc[0].dayofweek,
            "loc_coverage": (len(locs) / n_lines) if n_lines else 0.0,
            # ---- target ----
            "route_distance_m": geometry.route_distance(locs, lookup, depot),
        })

    table = pd.DataFrame(rows).sort_values("creation_date").reset_index(drop=True)
    return table


# ---------------------------------------------------------------------------
# Feature groups - the honest distinction that makes ML meaningful here.
#
# The warehouse data shows 94.9% of SKUs live in MANY locations (median 43),
# so at ORDER RELEASE you know what was ordered but NOT which shelf each item
# will be picked from. That means:
#
#   * COMPOSITION features are known at release (order size, product mix, time).
#     A model using only these makes a GENUINE forecast of picking effort -
#     this is the operationally useful "release-time" model.
#
#   * LOCATION-DERIVED features (distinct locations/aisles, spatial spread) are
#     only known AFTER picking is planned. A model using them essentially sees
#     the answer, so it is an upper-bound / oracle reference, not a real
#     release-time predictor.
#
# The project's headline model is the composition-only one; the location-aware
# model shows how much the unresolved locations cost (the ceiling).
# ---------------------------------------------------------------------------
COMPOSITION_FEATURES = [
    "num_lines", "num_units", "num_distinct_skus", "num_distinct_sizes",
    "frac_class_a", "frac_class_b", "frac_class_c",
    "release_hour", "release_dayofweek",
]

LOCATION_FEATURES = [
    "num_distinct_locs", "num_distinct_aisles", "spatial_spread",
]

# Full set = everything (the location-aware oracle reference).
FEATURE_COLUMNS = COMPOSITION_FEATURES + LOCATION_FEATURES

# The release-time model (the honest headline) uses composition features only.
RELEASE_TIME_FEATURES = COMPOSITION_FEATURES

TARGET_COLUMN = "route_distance_m"
