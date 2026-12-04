"""Figures generated from results/metrics/*.csv."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config


def distance_parity(examples: pd.DataFrame, regression: pd.DataFrame):
    a = "A: composition"
    b = "B: composition + history route"
    mae = regression.set_index(["feature_set", "model"])["mae"]
    selected = regression.loc[regression["selected"]].iloc[0]
    panels = [
        ("count_m", "Count rule", mae.at[(a, "Count rule (n_lines)")]),
        ("linear_m", "Linear (A)", mae.at[(a, "Linear Regression")]),
        ("history_m", "Linear (B)", mae.at[(b, "Linear Regression")]),
        ("selected_m", selected["model"], selected["mae"]),
        ("forest_m", "Random forest (B)", mae.at[(b, "Random Forest")]),
        ("neural_m", "MLP (B)", mae.at[(b, "Neural Net (MLP)")]),
    ]
    reference = examples["reference_m"] / 1000
    distances = examples[["reference_m", *(column for column, _, _ in panels)]] / 1000
    limits = (min(0, distances.min().min()), distances.max().max() * 1.03)
    fig, axes = plt.subplots(3, 2, figsize=(3.5, 4.25), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (column, label, error) in zip(axes.flat, panels):
        ax.plot(limits, limits, "--", color="0.35", linewidth=0.7)
        ax.scatter(reference, distances[column], s=3, alpha=0.35, linewidths=0, color="#087f75")
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_title(f"{label} | MAE {error:,.0f} m", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.supxlabel("Reconstructed distance (km)", fontsize=8)
    fig.supylabel("Predicted distance (km)", fontsize=8)
    return fig


def main():
    m, f = config.METRICS_DIR, config.FIGURES_DIR
    f.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(m / "regression.csv")
    p = reg.pivot(index="model", columns="feature_set", values="mae")
    p.plot.barh(figsize=(8, 4), xlabel="", title="Wave distance MAE (m), test period")
    plt.tight_layout(); plt.savefig(f / "regression_mae.png", dpi=150); plt.close()

    parity = distance_parity(pd.read_csv(m / "distance_examples.csv"), reg)
    parity.savefig(f / "distance_parity.pdf")
    plt.close(parity)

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
