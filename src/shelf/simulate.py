"""Test-period simulation of batching, routing and workload-balancing policies.

Walking time = distance / WALK_SPEED_MPS; handling = HANDLING_S_PER_UNIT per unit.
No congestion, no travel between waves, one trip per cart, depot-to-depot tours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, geometry
from .tables import estimated_minutes as minutes


def lpt(costs, k, key=None):
    """Greedy longest-processing-time assignment; returns operator index per job."""
    key = np.asarray(costs if key is None else key)
    load, out = np.zeros(k), np.zeros(len(costs), dtype=int)
    for j in np.argsort(-key):
        m = load.argmin()
        out[j] = m
        load[m] += key[j]
    return out


def route_cost(D, idx, method):
    if len(idx) == 0:
        return 0.0
    sub = D[np.ix_([0, *idx], [0, *idx])]
    return geometry.route(sub, method)


def pack_locations(sequence, counts):
    """Split even a single high-volume location across carts when necessary."""
    cart, used = [], 0
    for location in sequence:
        remaining = counts[location]
        while remaining:
            if used == config.BATCH_CAPACITY_UNITS or len(cart) == config.BATCH_MAX_STOPS:
                yield cart, used
                cart, used = [], 0
            take = min(remaining, config.BATCH_CAPACITY_UNITS - used)
            cart.append(location)
            used += take
            remaining -= take
    if cart:
        yield cart, used


def simulate(test: pd.DataFrame, predictions, picks: pd.DataFrame, wh) -> pd.DataFrame:
    test = test.assign(pred_dist=predictions)
    test["day"] = test["release_time"].dt.normalize()

    pk = picks[picks.wave_number.isin(test.wave_number) & picks.location.map(wh.has)]
    locs = sorted(pk.location.unique())
    lid = {l: i + 1 for i, l in enumerate(locs)}
    D = wh.matrix(locs)
    pk = pk.assign(lid=pk.location.map(lid))
    by_wave = {k: g.lid.to_numpy() for k, g in pk.groupby("wave_number")}

    rows = []
    for day, dw in test.groupby("day"):
        ops = dw.operator.unique()
        k = len(ops)
        opi = dw.operator.map({o: i for i, o in enumerate(ops)}).to_numpy()
        waves = [by_wave.get(x, np.array([], int)) for x in dw.wave_number]
        units = np.array([len(x) for x in waves])
        dist_rec = np.array([route_cost(D, list(dict.fromkeys(x)), "recorded") for x in waves])
        dist_opt = np.array([route_cost(D, list(dict.fromkeys(x)), "nn2opt") for x in waves])
        t_rec, t_opt = minutes(dist_rec, units), minutes(dist_opt, units)
        picked_units = units.sum()

        def record(policy, dist, tmin, assign, kk):
            load = np.bincount(assign, weights=tmin, minlength=kk)
            rows.append({"day": day, "policy": policy, "operators": kk, "picked_units": picked_units,
                         "distance_m": dist.sum(), "makespan_min": load.max(),
                         "load_cv": load.std() / load.mean() if load.mean() > 0 else 0.0,
                         "max_over_mean": load.max() / load.mean() if load.mean() > 0 else 1.0,
                         "picked_units_per_hour": picked_units / (load.max() / 60)})

        record("A. Recorded", dist_rec, t_rec, opi, k)
        record("B. + NN/2-opt routing", dist_opt, t_opt, opi, k)
        pred_t = minutes(dw.pred_dist.clip(lower=0).to_numpy(), dw.units_ordered.to_numpy())
        record("C. + ML-balanced assignment", dist_opt, t_opt, lpt(t_opt, k, pred_t), k)
        record("C'. + hindsight-balanced", dist_opt, t_opt, lpt(t_opt, k), k)

        # D: re-batch all picks of each simultaneous release group into fresh carts.
        carts_d, carts_t = [], []
        for _, g in dw.groupby("release_time"):
            ids = [by_wave.get(x, np.array([], int)) for x in g.wave_number]
            all_units = np.concatenate(ids) if ids else np.array([], int)
            if len(all_units) == 0:
                continue
            uniq = list(dict.fromkeys(all_units))
            sub = D[np.ix_([0, *uniq], [0, *uniq])]
            order = geometry.nearest_neighbour(sub)
            seq = [uniq[i - 1] for i in order]
            cnt = pd.Series(all_units).value_counts()
            for cart, n in pack_locations(seq, cnt):
                d = route_cost(D, cart, "nn2opt")
                carts_d.append(d)
                carts_t.append(minutes(d, n))
        carts_d, carts_t = np.array(carts_d), np.array(carts_t)
        record("D. Re-batched carts + routing + balance", carts_d, carts_t, lpt(carts_t, k), k)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per-policy totals with a day-level bootstrap CI of the % change vs policy A."""
    rng = np.random.default_rng(seed)
    days = sorted(df.day.unique())
    piv = {m: df.pivot(index="day", columns="policy", values=m) for m in
           ["distance_m", "makespan_min", "load_cv", "picked_units"]}
    base = "A. Recorded"
    out = []
    for p in piv["distance_m"].columns:
        row = {"policy": p, "days": len(days),
               "total_distance_km": piv["distance_m"][p].sum() / 1000,
               "mean_makespan_min": piv["makespan_min"][p].mean(),
               "mean_load_cv": piv["load_cv"][p].mean(),
               "throughput_units_per_h": piv["picked_units"][p].sum() / (piv["makespan_min"][p].sum() / 60)}
        for m, name in [("distance_m", "distance"), ("makespan_min", "makespan")]:
            a, b = piv[m][base].to_numpy(), piv[m][p].to_numpy()
            idx = rng.integers(0, len(a), (n_boot, len(a)))
            ch = 100 * (b[idx].sum(1) / a[idx].sum(1) - 1)
            row[f"{name}_change_pct"] = 100 * (b.sum() / a.sum() - 1)
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = np.quantile(ch, [0.025, 0.975])
        out.append(row)
    return pd.DataFrame(out)
