"""Figure generation following information-visualisation best practice.

Principles we follow:
  * One clear message per figure, with an informative title and axis labels.
  * Honest axes (no truncated baselines that exaggerate differences).
  * Colour used to encode meaning, not decoration.
  * Units stated everywhere (route distance is in metres).

All figures are saved to results/figures/ at print resolution.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script/CI use
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _save(fig, name: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_target_distribution(table: pd.DataFrame) -> Path:
    """Histogram of the route-distance target (log x to show the long tail)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    data = table["route_distance_m"].clip(lower=1)
    ax.hist(data, bins=60)
    ax.set_xscale("log")
    ax.set_xlabel("Order route distance (metres, log scale)")
    ax.set_ylabel("Number of orders")
    ax.set_title("Most orders are short; a long tail of large orders dominates effort")
    return _save(fig, "target_distribution.png")


def plot_model_comparison(comparison: pd.DataFrame) -> Path:
    """Bar chart of MAE by model, ordered worst->best, baseline highlighted."""
    comp = comparison.sort_values("mae", ascending=False)
    colors = ["#bbbbbb" if "Baseline" in i else "#2c7fb8" for i in comp.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(comp.index, comp["mae"], color=colors)
    for y, v in enumerate(comp["mae"]):
        ax.text(v, y, f" {v:.0f}", va="center", fontsize=9)
    ax.set_xlabel("Mean absolute error (metres) - lower is better")
    ax.set_title("Model improvement: from naive baseline to tuned ML")
    return _save(fig, "model_comparison_mae.png")


def plot_pred_vs_actual(y_true, y_pred, model_name: str) -> Path:
    """Predicted vs actual scatter with the ideal y=x line."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.2)
    lim = [0, np.percentile(y_true, 99)]
    ax.plot(lim, lim, "r--", linewidth=1, label="perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual route distance (m)")
    ax.set_ylabel("Predicted route distance (m)")
    ax.set_title(f"{model_name}: predicted vs actual")
    ax.legend()
    return _save(fig, "pred_vs_actual.png")


def plot_simulation_savings(sim: pd.DataFrame) -> Path:
    """Total distance recorded vs optimised, plus per-order saving distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    totals = [sim["distance_recorded_m"].sum() / 1000,
              sim["distance_optimised_m"].sum() / 1000]
    ax1.bar(["As recorded", "Nearest-neighbour"], totals,
            color=["#bbbbbb", "#2c7fb8"])
    ax1.set_ylabel("Total walking distance (km)")
    ax1.set_title("Estimated total walking distance by policy")
    for x, v in enumerate(totals):
        ax1.text(x, v, f"{v:,.0f}", ha="center", va="bottom")

    ax2.hist(sim["saving_m"], bins=40, color="#41b6c4")
    ax2.set_xlabel("Per-order distance saved (m)")
    ax2.set_ylabel("Number of orders")
    ax2.set_title("Per-order savings from route optimisation")
    return _save(fig, "simulation_savings.png")


def plot_workload_balance(sim: pd.DataFrame) -> Path:
    """Distance handled per operator - the fairness/workload view."""
    by_op = (sim.groupby("operator")["distance_optimised_m"].sum() / 1000)
    by_op = by_op.sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(by_op.index, by_op.values, color="#7fcdbb")
    ax.set_xlabel("Total optimised walking distance (km)")
    ax.set_title("Workload distribution across operators (pseudonymous IDs)")
    return _save(fig, "workload_balance.png")


def plot_batching_comparison(batch_summary: dict) -> Path:
    """Three-policy bar chart: single-order vs batched vs batched+routed."""
    labels = ["Single-order\n(one trip each)", "Wave batched\n(as recorded)",
              "Wave batched\n+ routing"]
    values = [batch_summary["total_single_order_km"],
              batch_summary["total_batch_recorded_km"],
              batch_summary["total_batch_optimised_km"]]
    colors = ["#bbbbbb", "#7fcdbb", "#2c7fb8"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(labels, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Total estimated walking distance (km)")
    ax.set_title("Batching saves more than routing alone "
                 f"(total −{batch_summary['saving_total_pct']:.0f}%)")
    return _save(fig, "batching_comparison.png")
