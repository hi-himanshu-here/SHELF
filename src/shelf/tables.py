"""Build the analysis tables from the raw files.

Unit of work = the picking WAVE. A wave is released at one timestamp, assigned
to one operator, and modeled as one tour; Picking_Wave gives its planned
locations. Orders are the demand that waves serve (about 12% of orders are
split across waves, so an order has no single tour of its own).

Tables
------
waves : one row per wave that has a recorded pick plan. Release-time features,
        the walking-distance target and routing alternatives.
keys  : one row per (wave, reference, size). Reconciles ordered vs planned
        units, giving a plan-discrepancy label, plus release-time risk features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data_io, geometry


def _release_frame() -> pd.DataFrame:
    orders = data_io.load_customer_orders()
    prods = data_io.load_products()[["reference", "abc_class", "sector"]]
    orders = orders.merge(prods, how="left", on="reference")
    orders["wave_number"] = orders["wave_number"].astype(int)
    return orders


def build_waves(wh: geometry.Warehouse | None = None) -> pd.DataFrame:
    wh = wh or geometry.Warehouse()
    orders = _release_frame()
    picks = data_io.load_picking_waves()
    picks["wave_number"] = picks["wave_number"].astype(int)

    g = orders.groupby("wave_number")
    waves = pd.DataFrame({
        "release_time": g["creation_date"].first(),
        "operator": g["operator"].first(),
        "n_orders": g["order_number"].nunique(),
        "n_lines": g.size(),
        "units_ordered": g["quantity"].sum(),
        "n_skus": g["reference"].nunique(),
        "n_sizes": g["size_us"].nunique(),
        "n_customers": g["customer"].nunique(),
        "frac_a": g["abc_class"].apply(lambda s: (s == "A").mean()),
        "frac_b": g["abc_class"].apply(lambda s: (s == "B").mean()),
        "frac_c": g["abc_class"].apply(lambda s: (s == "C").mean()),
    })
    waves["release_hour"] = waves["release_time"].dt.hour
    waves["release_dow"] = waves["release_time"].dt.dayofweek
    batch = waves.groupby("release_time")
    waves["batch_waves"] = batch["n_lines"].transform("size")
    waves["batch_units"] = batch["units_ordered"].transform("sum")

    waves = waves.join(_expected_route_features(waves, orders, picks, wh))

    rows = []
    for wave, pg in picks.groupby("wave_number", sort=False):
        located = pg[pg["location"].map(wh.has)]
        locs = list(dict.fromkeys(located["location"]))
        rec = {"wave_number": wave, "units_picked": len(pg),
               "located_share": len(located) / len(pg), "n_locs": len(locs)}
        if locs:
            d = wh.matrix(locs)
            xy = np.array([wh.xy(l) for l in locs])
            rec.update(
                n_aisles=len({l.split("-")[0] for l in locs}),
                spread=float(np.sqrt(((xy - xy.mean(0)) ** 2).sum(1)).mean()),
                dist_recorded=geometry.route(d, "recorded"),
                dist_nn=geometry.route(d, "nn"),
                dist_opt=geometry.route(d, "nn2opt"),
            )
        rows.append(rec)
    waves = waves.join(pd.DataFrame(rows).set_index("wave_number"), how="inner")
    waves = waves.dropna(subset=["dist_recorded"])
    waves["est_minutes"] = estimated_minutes(waves["dist_recorded"], waves["units_picked"])
    return waves.reset_index().sort_values(["release_time", "wave_number"]).reset_index(drop=True)


def _expected_route_features(waves, orders, picks, wh) -> pd.DataFrame:
    """Release-time spatial features from PAST picking history only.

    Each SKU lives in many slots, so the pick location is not known at release.
    We take, for every SKU, the slot it was most often picked from on earlier
    days and estimate the wave's tour through those slots. A wave only sees
    history from strictly earlier calendar days.
    """
    from collections import Counter, defaultdict

    day = waves["release_time"].dt.normalize()
    pick_day = picks["wave_number"].map(day)
    pk = picks[picks["location"].map(wh.has)].assign(day=pick_day)
    pk_by_day = {d: g for d, g in pk.dropna(subset=["day"]).groupby("day")}
    skus = orders.groupby("wave_number")["reference"].agg(lambda s: sorted(set(s)))
    counts: dict[str, Counter] = defaultdict(Counter)
    rows = []
    for d in sorted(day.unique()):
        for wave in day.index[day == d]:
            refs = skus.get(wave, [])
            modal = {r: counts[r].most_common(1)[0][0] for r in refs if counts[r]}
            locs = list(dict.fromkeys(modal.values()))
            rec = {"wave_number": wave,
                   "est_sku_coverage": len(modal) / len(refs) if refs else 0.0}
            if locs:
                dm = wh.matrix(locs)
                xy = np.array([wh.xy(l) for l in locs])
                rec.update(est_n_locs=len(locs),
                           est_n_aisles=len({l.split("-")[0] for l in locs}),
                           est_spread=float(np.sqrt(((xy - xy.mean(0)) ** 2).sum(1)).mean()),
                           est_dist=geometry.route(dm, "nn2opt"))
            rows.append(rec)
        g = pk_by_day.get(d)
        if g is not None:
            for r, l in zip(g["reference"], g["location"]):
                counts[r][l] += 1
    return pd.DataFrame(rows).set_index("wave_number")


def estimated_minutes(dist_m, units) -> pd.Series | np.ndarray:
    """Task time under the stated walking-speed and handling-time assumptions."""
    return (dist_m / config.WALK_SPEED_MPS + units * config.HANDLING_S_PER_UNIT) / 60.0


def build_keys() -> pd.DataFrame:
    """Ordered-vs-planned reconciliation at (wave, reference, size) level."""
    orders = _release_frame()
    picks = data_io.load_picking_waves()
    picks["wave_number"] = picks["wave_number"].astype(int)
    key = ["wave_number", "reference", "size_us"]

    o = orders.groupby(key).agg(
        ordered=("quantity", "sum"), n_orders=("order_number", "nunique"),
        release_time=("creation_date", "first"), abc_class=("abc_class", "first"),
        sector=("sector", "first"))
    p = picks.groupby(key).agg(picked=("quantity_to_pick", "sum"),
                               n_pick_locs=("location", "nunique"))
    k = o.join(p, how="outer")
    wave_time = orders.groupby("wave_number")["creation_date"].first()
    k = k.reset_index()
    k["release_time"] = k["release_time"].fillna(k["wave_number"].map(wave_time))
    k["ordered"] = k["ordered"].fillna(0.0)
    k["picked"] = k["picked"].fillna(0.0)
    k["n_pick_locs"] = k["n_pick_locs"].fillna(0.0)
    # Waves with no recorded picks at all cannot be reconciled.
    has_picks = k.groupby("wave_number")["picked"].transform("sum") > 0
    k = k[has_picks].copy()
    k["short_units"] = (k["ordered"] - k["picked"]).clip(lower=0)
    k["excess_units"] = (k["picked"] - k["ordered"]).clip(lower=0)
    k["is_short"] = (k["short_units"] > 0).astype(int)
    k["is_excess"] = (k["excess_units"] > 0).astype(int)

    demand = orders.groupby("wave_number")
    k["wave_lines"] = k["wave_number"].map(demand.size())
    k["wave_units"] = k["wave_number"].map(demand["quantity"].sum())
    k["wave_skus"] = k["wave_number"].map(demand["reference"].nunique())
    k["hour"] = k["release_time"].dt.hour
    k["dow"] = k["release_time"].dt.dayofweek
    k["day"] = k["release_time"].dt.normalize()
    k = k.sort_values(["release_time", "wave_number"]).reset_index(drop=True)
    return _add_history(k)


def _add_history(k: pd.DataFrame) -> pd.DataFrame:
    """Leak-free history: outcomes from strictly EARLIER calendar days only.

    For a key released on day D we use shortage counts of the same SKU (and of
    the same SKU+size) from days before D, so the label of waves that may still
    be in progress at release time never leaks into their own features.
    """
    ordered = k[k["ordered"] > 0]
    daily_global = ordered.groupby("day")["is_short"].agg(["sum", "count"])
    earlier = daily_global.cumsum() - daily_global
    prior = k["day"].map(earlier["sum"] / earlier["count"].replace(0, np.nan)).fillna(0.5)
    for name, cols in (("ref", ["reference"]), ("refsize", ["reference", "size_us"])):
        daily = (ordered.groupby(cols + ["day"])
                 .agg(n=("is_short", "size"), s=("is_short", "sum")).reset_index())
        daily = daily.sort_values(cols + ["day"])
        daily["cum_n"] = daily.groupby(cols)["n"].cumsum() - daily["n"]
        daily["cum_s"] = daily.groupby(cols)["s"].cumsum() - daily["s"]
        k = k.merge(daily[cols + ["day", "cum_n", "cum_s"]], how="left", on=cols + ["day"])
        k[f"hist_{name}_n"] = k["cum_n"].fillna(0.0)
        k[f"hist_{name}_rate"] = ((k["cum_s"].fillna(0.0) + 5 * prior)
                                  / (k["hist_" + name + "_n"] + 5))
        k = k.drop(columns=["cum_n", "cum_s"])
    return k


def load_or_build(name: str, builder, rebuild: bool = False) -> pd.DataFrame:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PROCESSED_DIR / f"{name}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    df = builder()
    df.to_parquet(path, index=False)
    return df
