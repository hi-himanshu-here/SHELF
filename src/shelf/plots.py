"""Figures generated from results/metrics/*.csv."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config


def main():
    m, f = config.METRICS_DIR, config.FIGURES_DIR
    f.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(m / "regression.csv")
    p = reg.pivot(index="model", columns="feature_set", values="mae")
    p.plot.barh(figsize=(8, 4), xlabel="", title="Wave distance MAE (m), test period")
    plt.tight_layout(); plt.savefig(f / "regression_mae.png", dpi=150); plt.close()

    s = pd.read_csv(m / "simulation_summary.csv").set_index("policy")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    s["distance_change_pct"].plot.barh(ax=ax[0], title="Distance vs recorded (%)")
    s["makespan_change_pct"].plot.barh(ax=ax[1], title="Makespan vs recorded (%)", yticks=[])
    plt.tight_layout(); plt.savefig(f / "simulation.png", dpi=150); plt.close()

    o = pd.read_csv(m / "operator_fairness.csv").set_index("operator")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    o["est_minutes"].sort_values().plot.barh(ax=ax[0], title="Workload (est. minutes)")
    o["mae"].loc[o["est_minutes"].sort_values().index].plot.barh(ax=ax[1], title="Model MAE (m)", yticks=[])
    plt.tight_layout(); plt.savefig(f / "fairness.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
