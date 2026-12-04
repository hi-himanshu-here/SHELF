"""A plain-language walkthrough of SHELF and its saved research results."""
import json
from itertools import groupby, permutations
from pathlib import Path
from time import monotonic

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

RESULTS = Path(__file__).resolve().parents[1] / "results" / "metrics"
Point = tuple[int, int]
DESK: Point = (1, 0)
PICKS: dict[str, tuple[Point, ...]] = {
    "Close together": ((1, 2), (1, 6), (1, 4), (1, 8)),
    "Spread across aisles": ((9, 8), (1, 2), (9, 2), (1, 8)),
}
POLICIES = {
    "Keep the original plan": ("A. Recorded", "Keep the original groups of picks, worker assignments, and order of shelf visits inferred from the logs."),
    "Change the walking route": ("B. + NN/2-opt routing", "Keep the same carts and workers, but change the order of shelf visits."),
    "Shorter routes + share the work": ("C. + ML-balanced assignment", "Use the selected distance model and the requested item count to estimate the work before picking, then assign longer-looking jobs to workers with less work. The walking routes stay the same as in the previous option."),
    "Group nearby picks + share the work": ("D. Re-batched carts + routing + balance", "Make new carts from nearby picks released together. This what-if scenario uses shelf locations and route times estimated after the fact, not information the model had before picking."),
}
DEMO_STOPS = (*PICKS["Spread across aisles"], (9, 7), (1, 3), (9, 3), (1, 7), (1, 4), (1, 5))


def model_walkthrough(examples: pd.DataFrame, selected_name: str) -> None:
    st.markdown("#### Compare estimates on the same picking wave")
    st.caption("A wave is a group of items picked together. The reference distance comes from the "
               "warehouse map and pick plan, not a measured walk.")
    misses = examples[["history_m", "selected_m"]].sub(examples.reference_m, axis=0).abs()
    linear_wins = int((misses.history_m < misses.selected_m).sum())
    selected_wins = int((misses.selected_m < misses.history_m).sum())
    st.write(f"The model we chose was closer on **{selected_wins:,} of {len(examples):,}** test waves. "
             f"Linear regression with shelf history was closer on **{linear_wins:,}** "
             f"({len(examples) - selected_wins - linear_wins:,} tied).")
    examples = examples.set_index("wave_number")
    wave = st.selectbox("Choose a test wave (group of picks)", examples.index.tolist(), key="model_wave")
    row = examples.loc[wave]
    likely_stops = "unavailable" if pd.isna(row.est_n_locs) else f"{row.est_n_locs:.0f}"
    st.write(f"**{row.n_lines:.0f} order lines · {row.n_skus:.0f} distinct products · {likely_stops} shelf stops inferred from history**")
    stages = {
        "1 · Count rule": ("count_m", "Use only the number of order lines."),
        "2 · Linear regression": ("linear_m", "Also use the mix of products, order sizes and release timing."),
        "3 · Linear + shelf history": ("history_m", "Keep the same model and add clues about where products are usually stored."),
        f"4 · {selected_name} (selected)": ("selected_m", "Try a nonlinear model that can learn how the clues work together."),
    }
    stage = st.radio("Step through the model improvements", list(stages), horizontal=True, key="model_stage")
    column, explanation = stages[stage]
    st.write(explanation)
    i = list(stages).index(stage)
    error = abs(row[column] - row.reference_m)
    prior_error = abs(row[list(stages.values())[i - 1][0]] - row.reference_m) if i else None
    for cell, label, value, delta in zip(
        st.columns(3), ("Reconstructed route", "This step's estimate", "Miss on this wave"),
        (row.reference_m, row[column], error),
        (None, None, f"{error - prior_error:+,.0f} m vs previous step" if prior_error is not None else None),
    ):
        cell.metric(label, f"{value:,.0f} m", delta=delta, delta_color="inverse")
    estimates = {label: row[key] for label, (key, _) in list(stages.items())[:i + 1]}
    st.bar_chart(pd.DataFrame({"Distance (m)": {"Reference route": row.reference_m, **estimates}}),
                 horizontal=True, sort=False, color="#087f75")
    with st.expander("Compare all four models using shelf history on this wave"):
        alternate = pd.DataFrame({"Estimate (m)": {
            "Linear regression + shelf history": row.history_m,
            f"{selected_name} (selected)": row.selected_m,
            "Random forest + shelf history": row.forest_m,
            "Neural network + shelf history": row.neural_m,
        }})
        alternate["Absolute miss (m)"] = (alternate["Estimate (m)"] - row.reference_m).abs()
        st.dataframe(alternate.round(0).sort_values("Absolute miss (m)"))
    linear_miss, selected_miss = abs(row.history_m - row.reference_m), abs(row.selected_m - row.reference_m)
    if linear_miss < selected_miss:
        st.info(f"On this wave, linear regression was closer by **{selected_miss - linear_miss:,.0f} m**. "
                "A simpler model can work well when the effects of its inputs mostly add up. Boosting can also "
                "learn where those effects change, which can help on other waves. This example shows which was "
                "closer, not which input caused the difference.")
    elif selected_miss < linear_miss:
        st.info(f"On this wave, {selected_name} was closer by **{linear_miss - selected_miss:,.0f} m**. "
                "The model was chosen for its average performance before the final test, not for winning every wave.")
    else:
        st.info("Both models were equally close on this wave.")


def walk(start: Point, end: Point) -> tuple[Point, ...]:
    """Stay in the same aisle, or switch aisles at either end of the shelves."""
    x, y = start
    a, b = end
    if x == a:
        return start, end
    cross = 0 if y + b <= 20 - y - b else 10
    return start, (x, cross), (a, cross), end


def distance(stops: tuple[Point, ...]) -> int:
    total = 0
    for start, end in zip(stops, stops[1:]):
        path = walk(start, end)
        total += sum(abs(x - a) + abs(y - b) for (x, y), (a, b) in zip(path, path[1:]))
    return total


def warehouse_map(picks: tuple[Point, ...], route: tuple[Point, ...], step: int) -> Figure:
    fig = Figure(figsize=(4.8, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#f8fafc")
    ax.set(xlim=(-0.6, 10.6), ylim=(-1.5, 10.7), aspect="equal")
    ax.axis("off")
    for x in (2, 6):
        ax.add_patch(Rectangle((x, 1), 2, 8, facecolor="#e2e8f0", edgecolor="#cbd5e1"))
        ax.text(x + 1, 5, "Shelves", ha="center", va="center", color="#475569", rotation=90)

    for leg, (start, end) in enumerate(zip(route, route[1:]), start=1):
        if leg > step:
            break
        x, y = zip(*walk(start, end))
        ax.plot(x, y, color="#516986" if leg < step else "#087f75",
                linewidth=2 if leg < step else 3.5, alpha=0.65 if leg < step else 1)

    for number, (x, y) in enumerate(picks, start=1):
        ax.scatter(x, y, s=205, c="#1e3a8a", edgecolors="white", zorder=3)
        ax.text(x, y, str(number), ha="center", va="center", color="white", fontsize=9, zorder=4)
    ax.scatter(*DESK, marker="s", s=95, c="#172554", zorder=3)
    ax.text(DESK[0], -0.5, "Packing desk", ha="left", va="top", fontsize=9, color="#172554")
    ax.scatter(*route[step], s=330, facecolors="none", edgecolors="#087f75", linewidth=2, zorder=5)
    return fig


def demo() -> None:
    st.header("Walk the warehouse")
    st.write("A picker pushes a cart, collects the requested items, and brings them back to the packing desk. "
             "Two lists can ask for the same number of items and still take very different walks.")
    st.caption("Interactive example • made-up warehouse, with four items in either layout. Distances are in map units.")
    location = st.radio("Where are the four items?", list(PICKS), index=1, horizontal=True)
    picks = PICKS[location]
    interval = 1.0
    state = st.session_state
    state.setdefault("demo_playing", True)
    state.setdefault("demo_step", 0)
    state.setdefault("demo_next_step", monotonic() + interval)

    def toggle_playback() -> None:
        state.demo_playing = not state.demo_playing
        state.demo_next_step = monotonic() + interval

    def restart_playback() -> None:
        state.demo_step = 0
        state.demo_playing = True
        state.demo_next_step = monotonic() + interval

    play, replay = st.columns(2)
    play.button("Pause" if state.demo_playing else "Play", key="demo_toggle", on_click=toggle_playback)
    replay.button("Replay from start", key="demo_restart", on_click=restart_playback)
    if state.demo_playing:
        st.caption("The trips play on a loop. Pause to move the slider yourself.")

    @st.fragment(run_every=interval if state.demo_playing else None)
    def show_trip() -> None:
        last_step = len(picks) + 1
        now = monotonic()
        if state.demo_playing and now >= state.demo_next_step:
            state.demo_step = (state.demo_step + 1) % (last_step + 1)
            state.demo_next_step = now + interval
        step = st.slider("Walk through the trip: 0 = start, 1–4 = collect items, 5 = return",
                        0, last_step, key="demo_step", disabled=state.demo_playing)
        show_routes(picks, step)

    show_trip()


def show_routes(picks: tuple[Point, ...], step: int) -> None:
    original = (DESK, *picks, DESK)
    shorter = min(((DESK, *order, DESK) for order in permutations(picks)), key=distance)

    left, right = st.columns(2)
    for column, title, route in ((left, "Follow the list", original), (right, "Plan the walking order", shorter)):
        with column:
            st.metric(title, f"{distance(route)} map units", help="Distance for the complete round trip.")
            st.pyplot(warehouse_map(picks, route, step))
            order = " → ".join(str(picks.index(stop) + 1) for stop in route[1:-1])
            st.caption(f"Pickup order: {order} · Walked so far: {distance(route[:step + 1])} units")
    st.caption("The green ring marks the current stop. The bright line is the latest leg; previous legs are muted.")
    saved = distance(original) - distance(shorter)
    st.info(f"Same four items, {saved} fewer map units of walking with a different pickup order.")


def cart_walk(cart: tuple[int, ...]) -> int:
    return distance((DESK, *(DEMO_STOPS[item - 1] for item in cart), DESK))


def rebalance(carts: list[tuple[int, ...]]) -> list[int]:
    loads = [0, 0]
    workers = [0] * len(carts)
    for index in sorted(range(len(carts)), key=lambda i: cart_walk(carts[i]), reverse=True):
        worker = min(range(len(loads)), key=loads.__getitem__)
        workers[index] = worker
        loads[worker] += cart_walk(carts[index])
    return workers


def cart_states() -> list[tuple[list[tuple[int, ...]], list[int]]]:
    original = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10)]
    routes = [min(permutations(cart), key=cart_walk) for cart in original]
    nearby = sorted(range(1, len(DEMO_STOPS) + 1), key=lambda item: DEMO_STOPS[item - 1])
    batches = []
    for _, group in groupby(nearby, key=lambda item: DEMO_STOPS[item - 1][0]):
        items = list(group)
        batches.extend(min(permutations(items[i:i + 4]), key=cart_walk) for i in range(0, len(items), 4))
    return [(original, [0, 0, 1]), (routes, [0, 0, 1]),
            (routes, rebalance(routes)), (batches, rebalance(batches))]


def cart_demo(stage: int) -> None:
    states = cart_states()
    before, after = states[max(0, stage - 1)], states[stage]
    st.markdown("#### See what changes for two pickers")
    st.caption("Made-up example: same ten shelf stops, two pickers, up to four items per cart. "
               "Colored letters in the chart identify carts; each bar shows one picker's walking work. "
               "The toy scheduler uses route lengths to illustrate balancing, not the trained model.")
    chart = Figure(figsize=(8, 2.5), layout="constrained")
    axes = chart.subplots(1, 2, sharex=True)
    colors = ("#1e3a8a", "#087f75", "#8c4d28")
    loads_by_plan = []
    for axis, title, (carts, workers) in zip(axes, ("Before this change", "With this change"), (before, after)):
        loads = [0, 0]
        for i, (cart, worker) in enumerate(zip(carts, workers)):
            units = cart_walk(cart)
            axis.barh(worker, units, left=loads[worker], color=colors[i], height=0.5)
            axis.text(loads[worker] + units / 2, worker, chr(65 + i), color="white", ha="center", va="center")
            loads[worker] += units
        axis.set(title=title, xlabel="Walking work (map units)", yticks=[0, 1], yticklabels=["Picker 1", "Picker 2"])
        loads_by_plan.append(loads)
    st.pyplot(chart)
    if stage:
        old, new = loads_by_plan
        st.caption(f"Toy example: total walking **{sum(old)} → {sum(new)}** map units. "
                   f"The busier picker walks **{max(old)} → {max(new)}** map units.")
    with st.expander("See which items and aisle visits go in each cart"):
        for title, (carts, workers) in zip(("Before", "After"), (before, after)):
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame([
                {"Cart": chr(65 + i), "Picker": worker + 1,
                 "Pickup order": " → ".join(map(str, cart)),
                 "Aisles visited": ", ".join(sorted({"Near" if DEMO_STOPS[item - 1][0] == 1 else "Far" for item in cart})),
                 "Walking (map units)": cart_walk(cart)}
                for i, (cart, worker) in enumerate(zip(carts, workers))
            ]), hide_index=True)


def distance_results() -> None:
    st.header("Which model estimates walking best?")
    regression = pd.read_csv(RESULTS / "regression.csv")
    examples = pd.read_csv(RESULTS / "distance_examples.csv")
    tolerance = pd.read_csv(RESULTS / "distance_tolerance.csv").set_index("model")
    history = regression[regression["feature_set"] == "B: composition + history route"].set_index("model")
    selected_model = regression.loc[regression["selected"]].iloc[0]
    linear = regression.loc[regression.model == "Linear Regression"].set_index("feature_set")
    comparison = pd.DataFrame({"Average miss (metres)": {
        "Count the order lines": history.at["Count rule (n_lines)", "mae"],
        "Start with a straight-line model": linear.at["A: composition", "mae"],
        "Add past shelf visits to that model": linear.at["B: composition + history route", "mae"],
        "Use the model chosen before the final test": selected_model["mae"],
    }})
    count, learned = comparison["Average miss (metres)"].iloc[[0, -1]]
    st.write(f"The final model was off by **{learned:,.0f} m on average** on later records, "
             f"versus **{count:,.0f} m** for the counting rule. Smaller is better.")
    st.bar_chart(comparison, horizontal=True, sort=False, color="#087f75")
    st.subheader("Two alternatives, compared on the same inputs")
    names = ["Linear Regression", "Random Forest", "Neural Net (MLP)", selected_model["model"]]
    alternatives = history.loc[list(dict.fromkeys(names)), ["validation_mae", "mae"]].rename(
        columns={"validation_mae": "Earlier check (m)", "mae": "Final test (m)"})
    st.dataframe(alternatives.round(0), width="stretch")
    st.caption("These models all use the same order details and shelf history. A random forest averages many "
               "decision trees. A neural network learns combinations of clues. Gradient boosting builds trees "
               "in sequence, each trying to correct earlier misses.")
    error_band = tolerance.loc[selected_model["model"]]
    st.write(f"We chose **{selected_model['model']}** because it had the smallest average miss on an earlier "
             "check period, before opening the final test.")
    with st.expander("How much extra room should a plan allow?"):
        st.write(f"A margin of **±{error_band['half_width_m']:,.0f} m** around the estimate covered "
                 f"**{error_band['test_coverage']:.0%}** of the reconstructed distances in the final test. "
                 "This margin is a guide, not a guarantee.")
    model_walkthrough(examples, str(selected_model["model"]))


def delay_results() -> None:
    st.header("Lateness forecast: what we can predict")
    st.warning("We cannot predict actual lateness from these records: they contain neither promised deadlines "
               "nor job finish times. We can flag groups of picks that are likely to take longer than usual.")
    delay = pd.read_csv(RESULTS / "delay_classification.csv").set_index("model")
    meta = json.loads((RESULTS / "delay_meta.json").read_text())
    rule, model = delay.loc["Single-feature rule"], delay.loc["Logistic Regression"]
    st.write(f"**How the warning works:** Before picking starts, the model uses order details and earlier shelf "
             f"plans to flag groups likely to exceed **{meta['threshold_minutes']:.1f} estimated minutes**. "
             "That cutoff marks the longest quarter of the training work by estimated duration; "
             "it is not a shipping deadline.")
    st.caption("Estimated duration combines a reconstructed walking route and assumed time to handle each planned item.")
    st.subheader("How useful were the warnings on later records?")
    comparison = delay.loc[["Single-feature rule", "Logistic Regression"], ["precision", "recall"]].copy()
    comparison.index = ["Count the order lines", "Use the warning model"]
    comparison.columns = ["Of 100 warnings, how many were long?", "Of 100 long groups, how many were flagged?"]
    st.bar_chart(comparison.mul(100), horizontal=True, sort=False, stack=False)
    st.write(f"For every 100 warnings, about **{model.precision:.0%}** were for groups classed as long, "
             f"versus **{rule.precision:.0%}** for the count rule. The rule caught more long groups at its tested "
             f"setting (**{rule.recall:.0%}** vs **{model.recall:.0%}**), but with more false alarms.")
    st.write(f"Across different warning settings, the model ranked long groups better: **{model.pr_auc:.2f}** "
             f"versus **{rule.pr_auc:.2f}** for the count rule. This is a ranking score, not percent accuracy.")
    with st.expander("Separate check: could the pick plan list too few items?"):
        short = pd.read_csv(RESULTS / "short_pick.csv").set_index("model")
        rule, model = short.loc["Single-feature rule"], short.loc["Random Forest"]
        st.write(f"We compared a model with a rule based on earlier differences between orders and pick plans "
                 f"(ranking scores **{model['pr_auc']:.2f}** and **{rule['pr_auc']:.2f}**, respectively). "
                 f"At the tested alert settings, the rule flagged **{rule['recall']:.0%}** of cases where the plan listed too few units "
                 f"versus **{model['recall']:.0%}** for the model. About one in three alerts was correct for either.")
        st.caption("The dataset records what was planned, not what workers actually retrieved. "
                   "If you already have both files, compare quantities directly.")


def replay_results() -> None:
    st.header("What if we planned the carts differently?")
    simulation = pd.read_csv(RESULTS / "simulation_summary.csv").set_index("policy")
    daily = pd.read_csv(RESULTS / "simulation_daily.csv")
    fairness = json.loads((RESULTS / "fairness.json").read_text())
    base = simulation.loc[POLICIES["Keep the original plan"][0]]
    st.write(f"Explore a replay of **{int(base['days'])} test days**. Each option uses the same planned picks "
             "with mapped shelf locations and the same number of available workers per day.")
    choice = st.radio("Try a plan", list(POLICIES), index=1, key="replay_plan")
    policy, explanation = POLICIES[choice]
    stage = list(POLICIES).index(choice)
    if stage:
        previous_choice = list(POLICIES)[stage - 1]
        st.caption(f"Step {stage} of 3 · Compared with: {previous_choice}")
    st.write(explanation)
    cart_demo(stage)
    st.markdown("#### Compare the saved replay numbers")
    period = st.selectbox("Replay period", ["All test days", *sorted(daily.day.unique())], key="replay_period")
    results = simulation
    if period != "All test days":
        results = daily.loc[daily.day == period].set_index("policy").assign(
            total_distance_km=lambda frame: frame.distance_m / 1000,
            mean_makespan_min=lambda frame: frame.makespan_min,
            mean_load_cv=lambda frame: frame.load_cv,
            throughput_units_per_h=lambda frame: frame.picked_units_per_hour,
        )
    previous_policy = list(POLICIES.values())[max(0, stage - 1)][0]
    previous, selected = results.loc[previous_policy], results.loc[policy]
    measures = (
        ("Total walking", "total_distance_km", "km"),
        ("Time until the last worker finishes", "mean_makespan_min", "min"),
        ("How uneven the work is", "mean_load_cv", ""),
        ("Simulated picking pace", "throughput_units_per_h", "planned items/hr"),
    )
    for column, (label, key, unit) in zip(st.columns(len(measures)), measures):
        value = float(selected[key])
        delta = (value / float(previous[key]) - 1) if stage and previous[key] else None
        number = f"{value:,.1f} {unit}" if unit else f"{value:.2f}"
        column.metric(label, number, f"{delta:+.1%} vs previous step" if delta is not None else None,
                      delta_color="normal" if key == "throughput_units_per_h" else "inverse")
    measure = st.selectbox("Compare all four plans by", [label for label, _, _ in measures])
    axis_key, axis_unit = next((key, unit) for label, key, unit in measures if label == measure)
    axis_label = f"{measure} ({axis_unit})" if axis_unit else f"{measure} (lower is better)"
    st.bar_chart(pd.DataFrame({axis_label: {label: results.at[key, axis_key]
                                           for label, (key, _) in POLICIES.items()}}),
                 horizontal=True, sort=False, color="#087f75")
    st.caption(("Walking is summed over the test days; finish time and workload unevenness are daily averages. "
                if period == "All test days" else f"All replay numbers shown here are for {period}. ") +
               "Picking pace is planned items per simulated hour, not items actually retrieved or orders shipped. "
               "Unevenness is zero when everyone "
               "has the same amount of work. It does not measure fairness by itself.")
    st.warning("These are simulated changes, not savings measured on the warehouse floor. "
               "The replay balances the full day's work across the workers observed that day, not as waves arrive. "
               "Finish time is the largest assigned workload and ignores release times and idle gaps. "
               "The replay also assumes a fixed walking speed and no aisle congestion.")
    st.markdown("**Does sharing the work make it fair?**")
    st.write(f"We checked how much estimated work was assigned across {fairness['operators']} workers in "
             "the test period and whether the model's estimates missed by more or less for individual workers. "
             "Worker identity was not a model input. The logs do not show hours worked, so these checks "
             "cannot rank productivity or prove that assignments were fair.")
    with st.expander("Replay source table"):
        st.dataframe(results.round(3), width="stretch")


def overview() -> None:
    st.header("Same shopping list. Less walking.")
    st.write("Before a package can ship, someone has to find every item on its list. "
             "A long walk or a missing pair of shoes can hold up the shipment. "
             "This project uses past picking records from a footwear warehouse to see what could be planned better.")
    st.subheader("How SHELF helps")
    for column, title, text in zip(
        st.columns(3),
        ("Learn from past trips", "Flag where to look first", "Plan the walk and share the work"),
        ("Use earlier records to see where products tend to be picked, rather than relying only on how many items are on a cart.",
         "Before work starts, flag carts that may take longer and items whose plans have often listed fewer units than customers ordered.",
         "Try a better order for visiting shelves, put nearby picks on the same cart, and share the estimated work across workers."),
    ):
        column.subheader(title)
        column.write(text)
    st.caption("A quantity mismatch in the plan does not tell us what workers retrieved or why the numbers differ.")


def main() -> None:
    st.set_page_config(page_title="SHELF | A smarter warehouse walk", layout="wide")
    st.title("SHELF")
    sections = {
        "Overview": overview,
        "Warehouse demo": demo,
        "Model comparison": distance_results,
        "Lateness forecast": delay_results,
        "Planning simulation": replay_results,
    }
    active = st.radio("Choose a section", list(sections), horizontal=True, key="section")
    st.divider()
    try:
        sections[active]()
    except FileNotFoundError as exc:
        st.error(f"Missing research output: {exc.filename}. Run the results pipeline to unlock this section.")


if __name__ == "__main__":
    main()
