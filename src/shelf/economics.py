"""Replay labor time under the same shelf routes for every scheduling model."""
import numpy as np
import pandas as pd

from . import data_io
from .simulate import lpt
from .tables import estimated_minutes

MODEL_COLUMNS = {
    "Count rule": "count_m",
    "Linear regression": "linear_m",
    "Linear + shelf history": "history_m",
    "Random forest": "forest_m",
    "Neural network": "neural_m",
}


def labor_replay(test: pd.DataFrame, examples: pd.DataFrame, orders: pd.DataFrame,
                 picks: pd.DataFrame, warehouse, selected_name: str) -> pd.DataFrame:
    columns = {**MODEL_COLUMNS, f"{selected_name} (selected)": "selected_m"}
    waves = test.merge(examples[["wave_number", *columns.values()]], on="wave_number",
                       how="left", validate="one_to_one")
    if waves[list(columns.values())].isna().any().any():
        raise ValueError("Missing held-out predictions for the labor replay")
    order_count = orders.loc[orders.wave_number.isin(waves.wave_number), "order_number"].nunique()
    if not order_count:
        raise ValueError("The labor replay requires customer orders linked to the test waves")
    mapped = picks.loc[picks.wave_number.isin(waves.wave_number) & picks.location.map(warehouse.has)]
    wave_units = mapped.groupby("wave_number").size()
    waves["mapped_units"] = waves.wave_number.map(wave_units)
    if waves["mapped_units"].isna().any():
        raise ValueError("Every labor replay wave must have mapped planned picks")

    rows = []
    for _, day in waves.groupby(waves.release_time.dt.normalize()):
        assignments, workers = pd.factorize(day.operator)
        k = len(workers)
        original = estimated_minutes(day.dist_recorded, day.mapped_units).to_numpy()
        routed = estimated_minutes(day.dist_opt, day.mapped_units).to_numpy()

        def record(plan, durations, assigned):
            finish = np.bincount(assigned, weights=durations, minlength=k).max()
            rows.append((plan, durations.sum() / 60, finish * k / 60))

        record("Original plan", original, assignments)
        record("Shorter routes only", routed, assignments)
        for name, column in columns.items():
            predicted = estimated_minutes(day[column].clip(lower=0), day.units_ordered).to_numpy()
            record(name, routed, lpt(routed, k, predicted))

    totals = (pd.DataFrame(rows, columns=["plan", "active_hours", "reserved_hours"])
              .groupby("plan", sort=False).sum().reset_index())
    return totals.assign(test_orders=order_count)


def write_labor_replay(test, examples, picks, warehouse, selected_name, out):
    results = labor_replay(test, examples, data_io.load_customer_orders(), picks, warehouse, selected_name)
    results.to_csv(out / "labor_replay.csv", index=False)
