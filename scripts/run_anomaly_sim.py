"""Run anomaly detection and the route simulation; print + save results."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

import json
import pandas as pd

from shelf import anomaly, config, data_io, evaluate, simulate

config.ensure_output_dirs()

# ---------------- Anomaly detection ----------------
print("=== Retrieval anomaly detection ===")
picks = data_io.load_picking_waves()
stat_flags = anomaly.statistical_tolerance_flags(picks, k=3.5)
iso_scores, iso_flags = anomaly.isolation_forest_scores(picks, contamination=0.02)

both = stat_flags & iso_flags
print(f"total picks: {len(picks):,}")
print(f"statistical-tolerance flags: {int(stat_flags.sum()):,} "
      f"({100*stat_flags.mean():.2f}%)")
print(f"isolation-forest flags:     {int(iso_flags.sum()):,} "
      f"({100*iso_flags.mean():.2f}%)")
print(f"flagged by BOTH methods:    {int(both.sum()):,}")

anomaly_summary = {
    "total_picks": int(len(picks)),
    "statistical_flags": int(stat_flags.sum()),
    "isolation_forest_flags": int(iso_flags.sum()),
    "flagged_by_both": int(both.sum()),
}
evaluate.save_metrics(anomaly_summary, config.METRICS_DIR / "anomaly_summary.json")

# top anomalies for illustration
top = picks.assign(anomaly_score=iso_scores).nlargest(10, "anomaly_score")
print("\nTop-10 most anomalous picks (for inspection, NOT confirmed errors):")
print(top[["wave_number", "reference", "size_us", "quantity_to_pick",
           "location", "operator", "anomaly_score"]].to_string(index=False))

# ---------------- Route simulation ----------------
print("\n=== Route simulation (as-recorded vs nearest-neighbour) ===")
sim = simulate.run_route_simulation(sample_orders=5000)
summary = simulate.summarise_simulation(sim)
print(json.dumps(summary, indent=2))
evaluate.save_metrics(summary, config.METRICS_DIR / "simulation_summary.json")
sim.to_csv(config.METRICS_DIR / "simulation_per_order.csv", index=False)
print(f"\nSaved simulation detail -> {config.METRICS_DIR / 'simulation_per_order.csv'}")
