from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_presentation_updates_routes_and_replay():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=45).run()
    assert not app.exception
    assert not app.error
    assert not app.metric
    assert app.radio(key="section").options == [
        "Overview", "Warehouse demo", "Model comparison", "Lateness forecast", "Planning simulation",
    ]
    app.radio(key="section").set_value("Warehouse demo").run()
    assert len(app.get("image")) == 2
    app.button(key="demo_toggle").click().run()
    original, shorter = (int(metric.value.split()[0]) for metric in app.metric[:2])
    assert shorter < original

    app.slider[0].set_value(0).run()
    assert not app.exception
    assert sum("Walked so far: 0 units" in caption.value for caption in app.caption) == 2

    app.slider[0].set_value(5)
    app.radio[1].set_value("Close together").run()
    assert int(app.metric[0].value.split()[0]) < original

    app.radio(key="section").set_value("Planning simulation").run()
    app.radio(key="replay_plan").set_value("Group nearby picks + share the work")
    app.run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Simulated picking pace").endswith("planned items/hr")
    assert any("uses shelf locations and route times estimated after the fact" in text.value for text in app.markdown)

    scores = pd.read_csv(ROOT / "results" / "metrics" / "simulation_summary.csv").set_index("policy")
    distance = scores.at["D. Re-batched carts + routing + balance", "total_distance_km"]
    assert next(m.value for m in app.metric if m.label == "Total walking") == f"{distance:,.1f} km"


def test_walkthrough_uses_held_out_estimates_and_day_specific_deltas():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=45).run()
    metrics = ROOT / "results" / "metrics"
    waves = pd.read_csv(metrics / "distance_examples.csv")
    linear_wins = (waves.history_m - waves.reference_m).abs() < (waves.selected_m - waves.reference_m).abs()
    example = waves[linear_wins].iloc[-1]
    daily = pd.read_csv(metrics / "simulation_daily.csv")
    day = daily.day.min()
    app.radio(key="section").set_value("Model comparison").run()
    assert {"Random Forest", "Neural Net (MLP)", "Gradient Boosting"} <= set(app.dataframe[0].value.index)
    app.selectbox(key="model_wave").set_value(int(example.wave_number))
    app.radio(key="model_stage").set_value("3 · Linear + shelf history")
    app.run()
    assert not app.exception
    results = {m.label: m for m in app.metric}
    assert results["This step's estimate"].value == f"{example.history_m:,.0f} m"
    assert results["Miss on this wave"].value == f"{abs(example.history_m - example.reference_m):,.0f} m"
    assert any("linear regression was closer by" in info.value for info in app.info)

    app.radio(key="section").set_value("Planning simulation").run()
    app.radio(key="replay_plan").set_value("Shorter routes + share the work")
    app.selectbox(key="replay_period").set_value(day)
    app.run()
    assert not app.exception
    results = {m.label: m for m in app.metric}
    assert results["Total walking"].delta == "+0.0% vs previous step"
    replay = daily.loc[(daily.day == day) & daily.policy.str.startswith("C.")].iloc[0]
    assert results["Time until the last worker finishes"].value == f"{replay.makespan_min:,.1f} min"
    assert any("ignores release times and idle gaps" in warning.value for warning in app.warning)


def test_lateness_section_shows_proxy_and_warning_trade_off():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=45).run()
    app.radio(key="section").set_value("Lateness forecast").run()
    assert not app.exception
    assert any("neither promised deadlines nor job finish times" in warning.value for warning in app.warning)
    assert any("how the warning works" in text.value.lower() and "estimated minutes" in text.value
               for text in app.markdown)
    assert any("what was planned, not what workers actually retrieved" in caption.value for caption in app.caption)


def test_warehouse_demo_autoplays_loops_and_supports_manual_replay():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=45).run()
    app.radio(key="section").set_value("Warehouse demo").run()
    assert app.slider[0].value == 0
    assert app.slider[0].disabled

    for next_stop in (1, 2, 3, 4, 5, 0):
        app.session_state["demo_next_step"] = 0
        app.run()
        assert not app.exception
        assert app.slider[0].value == next_stop

    app.button(key="demo_toggle").click().run()
    assert not app.slider[0].disabled
    app.slider[0].set_value(3).run()
    app.session_state["demo_next_step"] = 0
    app.run()
    assert app.slider[0].value == 3

    app.button(key="demo_toggle").click().run()
    assert app.slider[0].disabled
    assert app.slider[0].value == 3
    app.button(key="demo_restart").click().run()
    assert not app.exception
    assert app.slider[0].value == 0
    assert app.slider[0].disabled
