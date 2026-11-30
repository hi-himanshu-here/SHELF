"""Run the modelling tasks and write every metric to results/metrics/."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, evaluate as ev, models, tables

COMPOSITION = ["n_orders", "n_lines", "units_ordered", "n_skus", "n_sizes", "n_customers",
               "frac_a", "frac_b", "frac_c", "release_hour", "release_dow", "batch_waves",
               "batch_units"]
HISTORY = ["est_sku_coverage", "est_n_locs", "est_n_aisles", "est_spread", "est_dist"]
FEATURE_SETS = {"A: composition": COMPOSITION, "B: composition + history route": COMPOSITION + HISTORY}
COUNT_RULE = "Count rule (n_lines)"
A, B = FEATURE_SETS


def load_waves() -> pd.DataFrame:
    w = tables.load_or_build("waves", tables.build_waves, False)
    return w[w.located_share >= config.MIN_LOCATED_SHARE].sort_values("release_time").reset_index(drop=True)


def run_regression(w, split):
    out, validation, preds = [], {}, {}
    y = w["dist_recorded"].to_numpy()
    for fs, cols in FEATURE_SETS.items():
        X = w[cols].to_numpy(float)
        res, v, p = ev.run_comparison(X, y, split, lambda s, c=cols: models.regressors(s, c.index("n_lines")), False)
        res.insert(0, "feature_set", fs)
        out.append(res.rename_axis("model").reset_index())
        validation[fs], preds[fs] = v, p
    table = pd.concat(out, ignore_index=True)
    te = split[2]
    eligible = table[~table.model.isin(["Mean baseline", COUNT_RULE])]
    best = eligible.loc[eligible.validation_mae.idxmin()]
    best_fs, best_model = best["feature_set"], best["model"]
    table["selected"] = (table.feature_set == best_fs) & (table.model == best_model)
    boot = []
    for name, p in preds[best_fs].items():
        if name in ("Mean baseline", "Count rule (n_lines)"):
            continue
        for base in ("Mean baseline", "Count rule (n_lines)"):
            b = ev.paired_bootstrap_mae(y[te], preds[best_fs][base], p)
            boot.append({"model": name, "vs": base, **b})
    labels = [COUNT_RULE, best_model]
    tolerances = [{"model": name, **ev.residual_tolerance(y[split[1]], validation[best_fs][name],
                                                          y[te], preds[best_fs][name])} for name in labels]
    examples = w.iloc[te][["wave_number", "release_time", "n_lines", "n_skus", "est_n_locs"]].copy()
    examples = examples.assign(
        reference_m=y[te],
        count_m=preds[A][COUNT_RULE],
        linear_m=preds[A]["Linear Regression"],
        history_m=preds[B]["Linear Regression"],
        selected_m=preds[best_fs][best_model],
        forest_m=preds[B]["Random Forest"],
        neural_m=preds[B]["Neural Net (MLP)"],
    )
    return table, pd.DataFrame(boot), pd.DataFrame(tolerances), examples


def run_delay(w, split):
    tr, _, te = split
    est = w["est_minutes"].to_numpy()
    thr = np.quantile(est[tr], config.DELAY_QUANTILE)
    y = (est > thr).astype(int)
    cols = FEATURE_SETS["B: composition + history route"]
    X = w[cols].to_numpy(float)
    res, _, _ = ev.run_comparison(X, y, split, lambda s: models.classifiers(s, cols.index("n_lines")), True)
    meta = {"threshold_minutes": float(thr), "test_prevalence": float(y[te].mean()),
            "train_prevalence": float(y[tr].mean())}
    return res.rename_axis("model").reset_index(), meta


KEY_FEATURES = ["hist_ref_rate", "hist_ref_n", "hist_refsize_rate", "hist_refsize_n", "ordered",
                "wave_lines", "wave_units", "wave_skus", "hour", "dow"]


def run_short_pick(out):
    keys = tables.load_or_build("keys_release_only", tables.build_keys, False)
    k = keys[keys.ordered > 0].sort_values("release_time").reset_index(drop=True)
    split_df = ev.chronological_split(k, "release_time")
    split = tuple(k.index.get_indexer(d.index) for d in split_df)
    X, y = k[KEY_FEATURES].to_numpy(float), k["is_short"].to_numpy()
    res, _, _ = ev.run_comparison(X, y, split, lambda s: models.classifiers(s, KEY_FEATURES.index("hist_refsize_rate")), True)
    te = split[2]
    ev.save_json({"rows": len(k), "train_prev": float(y[split[0]].mean()),
                  "test_prev": float(y[te].mean()),
                  "short_keys": int(k.is_short.sum()), "excess_keys": int(keys.is_excess.sum()),
                  "test_excess_keys": int(keys.loc[keys.release_time >= split_df[2].release_time.min(),
                                                   "is_excess"].sum())}, out / "short_pick_meta.json")
    res.rename_axis("model").reset_index().to_csv(out / "short_pick.csv", index=False)
    return res


def fairness(w, split, preds, out):
    from scipy.stats import kruskal
    te = w.iloc[split[2]].copy()
    te["pred"] = preds
    te["abs_err"] = (te.dist_recorded - te.pred).abs()
    te["resid"] = te.dist_recorded - te.pred
    te["efficiency"] = te.dist_recorded / te.dist_opt
    g = te.groupby("operator").agg(waves=("wave_number", "size"), est_minutes=("est_minutes", "sum"),
                                   mae=("abs_err", "mean"), bias=("resid", "mean"),
                                   route_efficiency=("efficiency", "mean"))
    g.to_csv(out / "operator_fairness.csv")
    x = np.sort(g.est_minutes.to_numpy())
    gini = float((2 * np.arange(1, len(x) + 1) - len(x) - 1).dot(x) / (len(x) * x.sum()))
    big = [grp.resid.to_numpy() for _, grp in te.groupby("operator") if len(grp) >= 30]
    h, pv = kruskal(*big) if len(big) > 1 else (np.nan, np.nan)
    ev.save_json({"operators": len(g), "workload_gini": gini, "workload_cv": float(x.std() / x.mean()),
                  "operators_ge30_waves": len(big), "kruskal_H": float(h), "kruskal_p": float(pv)},
                 out / "fairness.json")


def main():
    from . import data_io, economics, geometry, simulate
    config.ensure_output_dirs()
    out = config.RESULTS_DIR / "metrics"
    w = load_waves()
    split_df = ev.chronological_split(w, "release_time")
    split = tuple(w.index.get_indexer(d.index) for d in split_df)
    ev.save_json({"n_waves": len(w), "train": len(split[0]), "val": len(split[1]), "test": len(split[2]),
                  "test_start": str(w.release_time.iloc[split[2][0]])}, out / "split.json")
    reg, boot, tolerance, examples = run_regression(w, split)
    reg.to_csv(out / "regression.csv", index=False)
    boot.to_csv(out / "regression_bootstrap.csv", index=False)
    tolerance.to_csv(out / "distance_tolerance.csv", index=False)
    examples.to_csv(out / "distance_examples.csv", index=False)
    preds = examples["selected_m"].to_numpy()
    dl, meta = run_delay(w, split)
    dl.to_csv(out / "delay_classification.csv", index=False)
    ev.save_json(meta, out / "delay_meta.json")
    fairness(w, split, preds, out)
    run_short_pick(out)
    wh = geometry.Warehouse()
    test = w.iloc[split[2]]
    picks = data_io.load_picking_waves()
    runs = simulate.simulate(test, preds, picks, wh)
    runs.to_csv(out / "simulation_daily.csv", index=False)
    simulate.summarise(runs).to_csv(out / "simulation_summary.csv", index=False)
    economics.write_labor_replay(test, examples, picks, wh, reg.loc[reg.selected, "model"].item(), out)
    print("done")


if __name__ == "__main__":
    main()
