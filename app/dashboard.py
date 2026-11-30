"""SHELF dashboard - an optional demonstration layer over the trained pipeline.

Run from the project root:
    $env:PYTHONPATH='src'
    .venv\\Scripts\\streamlit run app\\dashboard.py

Four views:
  1. Order effort estimate - predict route distance for an order you describe.
  2. Model comparison       - the baseline-to-ML improvement table + chart.
  3. Anomaly inspection     - most anomalous picks (candidates, not errors).
  4. Policy simulation      - single-order vs. wave batching savings.

The dashboard only READS artifacts produced by the pipeline; it does not train
models or claim results the pipeline did not measure.
"""
import sys
from pathlib import Path

# Make the reusable package importable whether or not PYTHONPATH is set.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from shelf import config, features

st.set_page_config(page_title="SHELF Warehouse ML", page_icon="📦", layout="wide")

st.title("📦 SHELF — Warehouse Order-Picking ML")
st.caption(
    "Estimate order picking-effort, inspect anomalous picks, and simulate "
    "batching/routing savings. All results come from the reproducible pipeline."
)


@st.cache_resource
def load_models():
    """Prefer the multi-model bundle; fall back to the proven single model.

    Returns a dict with a uniform shape regardless of which file is found, so
    the UI code does not need to branch. The fallback keeps the proven flow
    working even if the new multi-model bundle has not been generated.
    """
    # Prefer the RELEASE-TIME bundle (composition-only) - the honest headline
    # that forecasts effort before pick locations are known. Fall back to the
    # location-aware ceiling, then the original single model.
    release = config.MODELS_DIR / "route_distance_models_release.joblib"
    multi = config.MODELS_DIR / "route_distance_models.joblib"
    single = config.MODELS_DIR / "route_distance_hgb.joblib"
    for path, framing in [(release, "release"), (multi, "ceiling")]:
        if path.exists():
            b = joblib.load(path)
            return {
                "models": b["models"],
                "metrics": b.get("metrics", {}),
                "features": b["features"],
                "selected": b.get("selected", "HistGradientBoosting"),
                "low_effort_m": b.get("low_effort_m"),
                "high_effort_m": b.get("high_effort_m"),
                "framing": framing,
            }
    if single.exists():
        b = joblib.load(single)
        name = "HistGradientBoosting"
        return {
            "models": {name: b["model"]},
            "metrics": {},
            "features": b["features"],
            "selected": name,
            "low_effort_m": None,
            "high_effort_m": None,
            "framing": "ceiling",
        }
    return None


@st.cache_data
def load_json(name):
    path = config.METRICS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_csv(name):
    path = config.METRICS_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def load_warehouse():
    """Load the location->(x,y) map and depot once, for the path visualisation."""
    from shelf import geometry
    lookup = geometry.build_location_lookup()
    depot = geometry.depot_xy(lookup)
    return lookup, depot


def build_path_figure(all_xy, given_order, optimised_order, depot,
                       progress, title):
    """Draw the warehouse, the pick stops, and the animated route up to `progress`.

    `progress` in [0, 1] controls how much of the optimised route is drawn, so
    repeated reruns with increasing progress create an animation. We overlay the
    as-recorded route (faint) so the distance saved by routing is visible.
    """
    import matplotlib.pyplot as plt
    from shelf import pathviz

    lookup, _ = load_warehouse()
    fig, ax = plt.subplots(figsize=(7, 6))

    # Faint backdrop: all storage slots, so the order sits in context.
    xs = [p[0] for p in lookup.values()]
    ys = [p[1] for p in lookup.values()]
    ax.scatter(xs, ys, s=2, c="#e0e0e0", zorder=1)

    # As-recorded route (what you'd walk without optimisation) - faint dashed.
    rec_path = pathviz.corridor_polyline(given_order, depot)
    rx = [p[0] for p in rec_path]; ry = [p[1] for p in rec_path]
    ax.plot(rx, ry, "--", color="#f0a0a0", linewidth=1.2, zorder=2,
            label="As-recorded route")

    # Optimised route, drawn up to the animation progress.
    opt_path = pathviz.corridor_polyline(optimised_order, depot)
    n = max(2, int(len(opt_path) * progress))
    ox = [p[0] for p in opt_path[:n]]; oy = [p[1] for p in opt_path[:n]]
    ax.plot(ox, oy, "-", color="#2c7fb8", linewidth=2.5, zorder=3,
            label="Optimised route")

    # Stops and depot markers.
    sx = [p[0] for p in optimised_order]; sy = [p[1] for p in optimised_order]
    ax.scatter(sx, sy, s=90, c="#2c7fb8", edgecolors="white", zorder=4)
    for i, (px, py) in enumerate(optimised_order, start=1):
        ax.annotate(str(i), (px, py), color="white", fontsize=8,
                    ha="center", va="center", zorder=5)
    ax.scatter([depot[0]], [depot[1]], s=160, marker="s", c="#d7301f",
               edgecolors="white", zorder=6, label="Depot (start/end)")

    ax.set_title(title)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


tab1, tab2, tab3, tab4 = st.tabs(
    ["🎯 Order effort", "📊 Model comparison", "🔎 Anomalies", "🚚 Simulation"]
)

# --------------------------------------------------------------------------
# Tab 1: live order-effort prediction
# --------------------------------------------------------------------------
with tab1:
    st.subheader("Estimate route distance for an order (at release time)")
    st.caption(
        "Describe an order the way you'd see it the moment it arrives, before "
        "anyone starts picking. The model estimates how far the picker will walk "
        "to collect it. Hover the ? on any field for a plain-English explanation, "
        "and see the full legend with examples at the bottom of this tab."
    )
    bundle = load_models()
    if bundle is None:
        st.warning("No saved model found. Run `python scripts/save_model.py` first.")
    else:
        models = bundle["models"]
        if bundle.get("framing") == "release":
            st.success(
                "**This is where ML earns its keep.** The model predicts effort "
                "from **order composition only** (what was ordered), *before the "
                "pick locations are known*. In this warehouse 95% of SKUs live "
                "in many locations, so the real walking distance genuinely "
                "**cannot be computed at order release** — it must be forecast. "
                "That forecast is what lets the warehouse decide which orders to "
                "batch and prioritise.", icon="🎯")
        else:
            st.info(
                "Showing the **location-aware** model (it already sees the "
                "resolved pick locations). Run `python scripts/save_model.py` to "
                "generate the honest **release-time** model that forecasts "
                "effort before locations are known.", icon="ℹ️")
        # ---- GROUP A: known at order release — these DRIVE the prediction ----
        st.markdown("##### 🟢 Known at order release — these drive the forecast")
        col1, col2, col3 = st.columns(3)
        with col1:
            num_lines = st.number_input(
                "Order lines", 1, 400, 4,
                help="How many separate item requests are on the order. "
                     "A customer asking for 3 different items = 3 lines.")
            num_units = st.number_input(
                "Total units", 1, 2000, 6,
                help="Total pieces to pick across all lines. Two pairs of the "
                     "same shoe plus one of another = 3 units.")
        with col2:
            num_skus = st.number_input(
                "Distinct SKUs", 1, 40, 3,
                help="How many different products (ignoring size). 'SKU' = one "
                     "product code, e.g. a specific sneaker model.")
            num_sizes = st.number_input(
                "Distinct sizes", 0, 21, 3,
                help="How many different shoe sizes are requested. Many sizes of "
                     "one model can still mean several shelf spots.")
        with col3:
            hour = st.slider(
                "Release hour", 6, 20, 10,
                help="Clock hour (24h) the order is released to the floor. "
                     "7 = 7am, 14 = 2pm. Captures time-of-day patterns.")
            dow = st.slider(
                "Day of week (0=Mon)", 0, 6, 2,
                help="0 = Monday … 6 = Sunday. Captures weekly rhythm "
                     "(e.g. busier Mondays).")

        st.write("**Product mix** — what share of the order is fast / medium / "
                 "slow-selling stock (fractions should roughly add up to 1):")
        mc1, mc2, mc3 = st.columns(3)
        frac_a = mc1.slider(
            "Fast movers (A)", 0.0, 1.0, 0.4,
            help="Share of best-selling items. These sit in easy-to-reach "
                 "spots, so a high share usually means shorter walks.")
        frac_b = mc2.slider(
            "Medium (B)", 0.0, 1.0, 0.3,
            help="Share of average-selling items, stored in mid-range spots.")
        frac_c = mc3.slider(
            "Slow (C)", 0.0, 1.0, 0.3,
            help="Share of rarely-sold items. Often tucked in far corners, so "
                 "a high share can mean longer walks.")

        # ---- GROUP B: known only AFTER picking is planned ----
        # These describe where the items turned out to be. At order release they
        # are UNKNOWN, so the release-time model does NOT use them — changing
        # them will not move the forecast. They shape the route drawing and the
        # routing race below.
        st.markdown("##### 🔵 Resolved after pick-planning — shape the *route*, "
                    "not the release forecast")
        gb1, gb2, gb3 = st.columns(3)
        with gb1:
            num_locs = st.number_input(
                "Distinct locations", 0, 240, 4,
                help="Different shelf spots the picker visits. Unknown at "
                     "release (95% of SKUs sit in many spots), so it does NOT "
                     "affect the release-time forecast — it drives the route.")
        with gb2:
            num_aisles = st.number_input(
                "Distinct aisles", 0, 18, 3,
                help="Different aisles the order spans. Routing input, not a "
                     "release-time feature.")
        with gb3:
            spread = st.slider(
                "Spatial spread (m)", 0.0, 460.0, 80.0,
                help="How scattered the shelf spots are. Routing input, not a "
                     "release-time feature.")

        # Assemble the feature row in the exact training order.
        row = {
            "num_lines": num_lines, "num_units": num_units,
            "num_distinct_skus": num_skus, "num_distinct_locs": num_locs,
            "num_distinct_aisles": num_aisles, "num_distinct_sizes": num_sizes,
            "spatial_spread": spread, "frac_class_a": frac_a,
            "frac_class_b": frac_b, "frac_class_c": frac_c,
            "release_hour": hour, "release_dayofweek": dow,
        }
        # Build the feature vector in the ORDER THE LOADED MODEL EXPECTS. The
        # release-time bundle uses composition-only features, so we must read
        # the bundle's own feature list, not the global full set.
        bundle_feats = bundle["features"]
        X = np.array([[row[f] for f in bundle_feats]], dtype=float)

        metrics = bundle["metrics"]
        selected = bundle["selected"]
        low = bundle["low_effort_m"]
        high = bundle["high_effort_m"]

        # ==================================================================
        # SECTION 2 — OUTPUT VISUALISATION (model tabs, sorted best->worst)
        # ==================================================================
        from shelf import geometry, pathviz

        st.divider()
        st.markdown("## 🗺️ Picking-path visualisation")
        st.caption(
            "Below is a **representative order** placed on the real warehouse map "
            "to match your inputs (number of locations, aisles and spread). Each "
            "tab is a model — ordered best→worst by accuracy — showing that "
            "model's estimated effort and the route the picker would walk."
        )

        # Build ONE representative order from the slider shape (shared by all
        # model tabs, so only the predicted numbers differ between tabs).
        lookup, depot = load_warehouse()
        stop_codes = pathviz.sample_representative_locations(
            lookup, num_locations=int(num_locs or 1),
            num_aisles=int(num_aisles or 1), target_spread=float(spread),
            seed=int(num_locs * 7 + num_aisles * 3 + int(spread)))
        stops_xy = [lookup[c] for c in stop_codes if c in lookup]

        if not stops_xy:
            st.warning("Set *Distinct locations* to 1 or more to draw a route.")
        else:
            # Baseline ("as recorded"): a NAIVE, non-spatial order — stops sorted
            # by location code, i.e. what a picker might do without planning.
            # This is the fair thing for optimisation to improve on. Pairing the
            # codes with their coords keeps the two in sync.
            naive_pairs = sorted(zip(stop_codes, stops_xy), key=lambda p: p[0])
            given = [xy for _, xy in naive_pairs]
            opt = pathviz.ordered_stops(stops_xy, depot, optimise=True)

            # Distances for the SAME stop set under each visiting order.
            dist_recorded = geometry.route_distance(
                [c for c, _ in naive_pairs], lookup, depot, order_stops=False)
            dist_optimised = geometry.route_distance(
                stop_codes, lookup, depot, order_stops=True)
            dist_saved = max(0.0, dist_recorded - dist_optimised)
            time_saved_s = pathviz.walking_time_seconds(dist_saved)
            optimisation_helped = dist_saved > 1.0

            # Ranking is METRIC-DEPENDENT and the metrics genuinely disagree
            # here (trees win on MAE; the linear model wins on RMSE/R2 because
            # it is steadier on the rare huge orders). Let the user pick the
            # metric so the ranking is honest rather than arbitrary.
            rank_metric = st.radio(
                "Rank models by",
                ["MAE (typical error)", "RMSE (penalises big misses)",
                 "R² (variance explained)"],
                horizontal=True,
                help="Different metrics reward different things, so the 'best' "
                     "model changes. MAE/MedAE favour steady typical accuracy; "
                     "RMSE/R² punish large errors on big, unusual orders.")
            metric_key = {"MAE (typical error)": "mae",
                          "RMSE (penalises big misses)": "rmse",
                          "R² (variance explained)": "r2"}[rank_metric]
            higher_better = metric_key == "r2"

            def _score(name):
                v = metrics.get(name, {}).get(metric_key)
                if v is None:
                    return float("-inf") if higher_better else float("inf")
                return -v if higher_better else v
            ranked = sorted(models.keys(), key=_score)
            tab_labels = [f"#{i+1} {n}" for i, n in enumerate(ranked)]

            opt_ctrl1, opt_ctrl2 = st.columns([2, 3])
            with opt_ctrl1:
                anim_speed = st.select_slider(
                    "Animation speed", options=["Slow", "Normal", "Fast"],
                    value="Slow",
                    help="How quickly the picker walks the route in the "
                         "animation. Purely visual.")
            with opt_ctrl2:
                replay = st.button("🔁 Replay animation",
                                   help="Restart the walk-through.")
            # Slower, readable defaults (seconds for the full walk).
            duration_s = {"Slow": 22.0, "Normal": 14.0, "Fast": 8.0}[anim_speed]
            # Changing the replay click / speed changes the SVG key so the
            # browser restarts the animation cleanly.
            anim_nonce = f"{anim_speed}-{int(replay)}-{num_locs}-{num_aisles}-{int(spread)}"

            # The TRUE distance for this order (from geometry) is the yardstick
            # every model is trying to predict. It is NOT model-dependent.
            true_distance = dist_optimised

            # Surface the honest fact that the winner changes with the metric.
            best_mae = min(models, key=lambda n: metrics.get(n, {}).get("mae", 9e9))
            best_rmse = min(models, key=lambda n: metrics.get(n, {}).get("rmse", 9e9))
            if best_mae != best_rmse:
                st.info(
                    f"🔎 **The 'best' model depends on the metric.** "
                    f"On **MAE** (typical error) **{best_mae}** wins, but on "
                    f"**RMSE** (which punishes large misses) the simpler "
                    f"**{best_rmse}** wins — because the tree models overfit the "
                    f"few very large orders. Switch the ranking above to see it.")

            model_tabs = st.tabs(tab_labels)
            for tab, name in zip(model_tabs, ranked):
                with tab:
                    # PER-MODEL output: the model's predicted effort for THIS
                    # order, and how far that prediction is from the true route
                    # distance. These two update with the selected model/tab.
                    # Clamp at 0: a linear model can extrapolate negative, but a
                    # walking distance can never be below zero.
                    pred = max(0.0, float(models[name].predict(X)[0]))
                    mae = metrics.get(name, {}).get("mae")
                    err_here = abs(pred - true_distance)

                    score_val = metrics.get(name, {}).get(metric_key)
                    score_str = (f"{score_val:.3f}" if metric_key == "r2"
                                 else f"{score_val:,.0f} m") if score_val is not None else "—"
                    st.markdown(
                        f"**{name}** — {'⭐ best by ' + rank_metric.split()[0] if name == ranked[0] else rank_metric.split()[0]}: "
                        f"**{score_str}**")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("🤖 This model predicts", f"{pred:,.0f} m",
                              help="This model's estimate of the order's walking "
                                   "distance. Differs between models/tabs.")
                    m2.metric("📏 True route distance", f"{true_distance:,.0f} m",
                              help="Actual aisle-aware distance for this order "
                                   "from the warehouse geometry — the target the "
                                   "models try to hit. Same across all models.")
                    m3.metric("❌ Error on this order", f"{err_here:,.0f} m",
                              delta=f"avg MAE ±{mae:,.0f} m" if mae else None,
                              delta_color="off",
                              help="How far THIS model's prediction is from the "
                                   "true distance for this specific order. The "
                                   "delta shows its average error across all "
                                   "test orders (MAE).")

                    # Smooth, browser-native animated SVG: the route draws on,
                    # a picker dot travels it, stops pop in, and a progress bar
                    # fills. Far smoother than redrawing matplotlib frames, and
                    # it does not re-run when other widgets change.
                    try:
                        svg = pathviz.animated_route_svg(
                            all_shelf_xy=list(lookup.values()),
                            naive_polyline=pathviz.corridor_polyline(given, depot),
                            optimised_polyline=pathviz.corridor_polyline(opt, depot),
                            stops_xy=opt, depot=depot,
                            distance_m=dist_optimised, duration_s=duration_s)
                        # Render via components.html (an iframe) so Streamlit's
                        # markdown sanitiser does NOT strip the <animate> tags.
                        # The nonce in a comment changes the HTML when speed /
                        # replay / inputs change, forcing a clean restart.
                        import streamlit.components.v1 as components
                        components.html(
                            f'<!--{name}-{anim_nonce}-->'
                            f'<div style="display:flex;justify-content:center">'
                            f'{svg}</div>',
                            height=720, scrolling=False)
                    except Exception:
                        # Fallback to the proven static matplotlib picture.
                        title = (f"{name}: optimised route "
                                 f"({len(stops_xy)} stops, "
                                 f"{dist_optimised:,.0f} m)")
                        fig = build_path_figure(stops_xy, given, opt, depot,
                                                1.0, title)
                        st.pyplot(fig)
                        import matplotlib.pyplot as plt
                        plt.close(fig)
                    st.caption(
                        "Red dot = picker walking the floor, leaving a blue "
                        "trail · faint dashed blue = the planned full route · "
                        "dashed pink = the unplanned order · numbered circles "
                        "light up as the picker arrives.")

            # ---- Routing benefit: model-INDEPENDENT (same for every tab) ----
            st.markdown("#### 🚶 Routing benefit for this order "
                        "(independent of the prediction model)")
            rb1, rb2, rb3 = st.columns(3)
            rb1.metric("Unplanned walk", f"{dist_recorded:,.0f} m")
            rb2.metric("Optimised walk", f"{dist_optimised:,.0f} m")
            rb3.metric("Distance saved by routing", f"{dist_saved:,.0f} m",
                       delta=(f"≈ {time_saved_s:,.0f} s faster"
                              if optimisation_helped else "no gain"),
                       delta_color="normal")
            st.caption(
                "This saving comes from **re-ordering the stops** (nearest-"
                "neighbour vs. walking them unplanned). It depends on the "
                "warehouse geometry, not on which ML model estimated the effort "
                "— which is why it is the same on every model tab.")

            # Decision line tied to the SELECTED model (the one we chose).
            sel_pred = max(0.0, float(models[selected].predict(X)[0]))
            if low is not None and high is not None:
                if sel_pred < low:
                    tier, color, advice = ("LOW effort", "🟢",
                        "Quick order — good candidate to **batch** with other "
                        "small nearby orders into one trip.")
                elif sel_pred < high:
                    tier, color, advice = ("MEDIUM effort", "🟡",
                        "Typical order — schedule normally; batch if nearby "
                        "orders share aisles.")
                else:
                    tier, color, advice = ("HIGH effort", "🔴",
                        "Long walk expected — **give it more time / a dedicated "
                        "picker** and avoid adding other work to the trip.")
                st.markdown(f"### {color} Decision (selected model: {selected}): "
                            f"{tier}")
                st.markdown(advice)

        # ==================================================================
        # SECTION 2b — THE ROUTING RACE (4 policies, side by side)
        # ==================================================================
        st.divider()
        st.markdown("## 🏁 Routing-policy race (not a model comparison)")
        st.markdown("##### Which *way of walking* the same order wins?")
        st.warning(
            "**These four panels are ROUTING POLICIES, not ML models.** "
            "The ML models (HistGradientBoosting, Ridge, …) only *predict the "
            "distance* of an order — they don't choose the path, so no model "
            "'leads to' a particular traversal. The **path** is decided by a "
            "routing policy (how you order the stops). This race compares those "
            "policies. The model comparison lives in the accuracy tabs above.",
            icon="ℹ️")
        st.caption(
            "Four pickers leave the depot at the same time, each following a "
            "different **routing rule** for the **same stops**. They walk at the "
            "same real speed, so the **shortest route finishes first** — watch "
            "the 🥇 picker reach ✓ done while the others are still walking. "
            "Pick a scenario below to see where routing matters most."
        )

        # Preset scenarios chosen to maximise (or honestly minimise) the
        # contrast between policies - verified empirically.
        # Verified to give FOUR distinct policy distances (so all four panels
        # differ visibly), except the last which honestly shows a near-tie.
        SCENARIOS = {
            "Big order, 2 aisles (clearest 4-way split)":
                dict(loc=16, aisles=2, spread=120),
            "Large scattered order (3 aisles)":
                dict(loc=18, aisles=3, spread=200),
            "Dense order, tight spread":
                dict(loc=18, aisles=2, spread=60),
            "Compact order (routing barely helps — honest case)":
                dict(loc=3, aisles=1, spread=40),
        }
        sc_name = st.selectbox("Scenario", list(SCENARIOS), index=0)
        sc = SCENARIOS[sc_name]
        race_speed = st.select_slider(
            "Race speed", ["Slow", "Normal", "Fast"], value="Normal",
            help="Shared animation window. Purely visual; the ranking is real.")
        window_s = {"Slow": 20.0, "Normal": 13.0, "Fast": 7.0}[race_speed]

        sc_codes = pathviz.sample_representative_locations(
            lookup, sc["loc"], sc["aisles"], sc["spread"],
            seed=sc["loc"] * 13 + sc["aisles"] * 7 + sc["spread"])
        sc_xy = [lookup[c] for c in sc_codes if c in lookup]

        if len(sc_xy) < 2:
            st.warning("This scenario produced too few stops to race.")
        else:
            ranked_policies = pathviz.evaluate_policies(sc_xy, depot)
            best_p, worst_p = ranked_policies[0], ranked_policies[-1]
            race_saved = worst_p["distance_m"] - best_p["distance_m"]
            race_pct = (100 * race_saved / worst_p["distance_m"]
                        if worst_p["distance_m"] else 0)

            hs1, hs2, hs3 = st.columns(3)
            hs1.metric("🥇 Best policy", best_p["name"].split(" (")[0],
                       help=f"{best_p['distance_m']:,.0f} m")
            hs2.metric("Shortest walk", f"{best_p['distance_m']:,.0f} m")
            hs3.metric("Saved vs. worst", f"{race_saved:,.0f} m",
                       delta=f"{race_pct:.0f}% less walking"
                       if race_pct > 0.5 else "all policies tie here",
                       delta_color="normal")

            import streamlit.components.v1 as components
            race_nonce = f"{sc_name}-{race_speed}"
            html = pathviz.comparison_panels_html(
                list(lookup.values()), ranked_policies, depot, window_s=window_s)
            components.html(f"<!--{race_nonce}-->{html}", height=640,
                            scrolling=False)
            st.caption(
                "Each panel: 🥇🥈🥉 rank by distance · coloured dot = picker · "
                "trail = where it has walked · dark square = depot (start/end) · "
                "✓ done when it returns. Same stops everywhere — only the "
                "**order of visiting** them changes.")
            st.markdown(
                "**How the ML model fits in →** the model predicts each order's "
                "*effort* (distance) at release. The warehouse uses that "
                "prediction to **decide which orders to batch/prioritise**; the "
                "picker then walks each trip using a routing policy — ideally "
                f"the **{best_p['name'].split(' (')[0]}** winner above. So the "
                "model informs *what to pick together*, and the policy decides "
                "*how to walk it*. Two linked steps, not one.")
            if race_pct < 1:
                st.info(
                    "👉 Notice: with a **compact** order, every policy walks "
                    "almost the same distance. Routing optimisation pays off "
                    "when stops are **scattered**, not when they're clustered — "
                    "an honest limit worth showing.")

        # ==================================================================
        # SECTION 3 — RETRACTABLE DROPDOWNS (below the visualisation)
        # ==================================================================
        st.divider()

        with st.expander("🤖 How each model answers this order", expanded=False):
            rows = []
            for name, mdl in models.items():
                pred = max(0.0, float(mdl.predict(X)[0]))
                mae = metrics.get(name, {}).get("mae")
                rows.append({
                    "Model": name,
                    "Prediction (m)": round(pred),
                    "Typical error ± (m)": round(mae) if mae is not None else None,
                    "Selected": "✅" if name == selected else "",
                })
            pred_df = (pd.DataFrame(rows)
                       .sort_values("Typical error ± (m)", na_position="last")
                       .reset_index(drop=True))
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            preds_all = [r["Prediction (m)"] for r in rows]
            st.info(
                f"📏 The models' answers span "
                f"**{max(preds_all) - min(preds_all):,.0f} m** for this order. "
                "When they agree the estimate is robust; when they diverge "
                "(usually on large, unusual orders), trust the selected model and "
                "its error band over any single number.")

        with st.expander("📖 What each input means (with examples)",
                         expanded=False):
            leg_left, leg_right = st.columns(2)
            with leg_left:
                st.markdown(
                    "**Order lines** — number of separate item requests.\n"
                    "> *Example:* a running shoe, a sandal and socks = **3 lines**.\n\n"
                    "**Total units** — total pieces to grab.\n"
                    "> *Example:* 2 sandals + 1 shoe + 1 socks = **4 units**.\n\n"
                    "**Distinct SKUs** — different products (size ignored).\n"
                    "> *Example:* sizes 8, 9, 10 of the *same* sneaker = **1 SKU**.\n\n"
                    "**Distinct locations** — different shelf spots to visit.\n"
                    "> *Example:* 3 sizes on 3 shelves = **3 locations**. The "
                    "strongest driver of walking distance.\n\n"
                    "**Distinct aisles** — how many aisles the order spans.\n"
                    "> *Example:* aisles J, K, P = **3 aisles**; each new aisle "
                    "means a trip back to the main corridor."
                )
            with leg_right:
                st.markdown(
                    "**Distinct sizes** — different shoe sizes requested.\n"
                    "> *Example:* sizes 8, 9, 10 = **3 sizes**.\n\n"
                    "**Spatial spread (m)** — how scattered the shelf spots are.\n"
                    "> *Example:* one corner ≈ **0 m**; opposite ends ≈ **300+ m**. "
                    "Like the radius of the area the picker must cover.\n\n"
                    "**Release hour** — clock hour the order hits the floor.\n"
                    "> *Example:* **7** = 7 am, **14** = 2 pm.\n\n"
                    "**Day of week** — 0 = Monday … 6 = Sunday.\n\n"
                    "**Product mix (A / B / C)** — share of fast / medium / slow "
                    "sellers.\n"
                    "> *Example:* **A** = top sellers near the entrance (short "
                    "walks); **C** = rare items in far corners (longer walks)."
                )
            st.info(
                "💡 Walking distance grows most with the **number of distinct "
                "locations and aisles** and how **spread out** they are — not "
                "simply the item count. Raise *Distinct locations* vs. *Total "
                "units* and watch which moves the estimate more.")

# --------------------------------------------------------------------------
# Tab 2: model comparison
# --------------------------------------------------------------------------
with tab2:
    st.subheader("Model improvement: baseline → tuned ML")
    comp = load_csv("model_comparison.csv")
    if comp is None:
        st.warning("Run the pipeline to generate model_comparison.csv.")
    else:
        comp = comp.rename(columns={comp.columns[0]: "model"}).set_index("model")
        st.dataframe(comp, use_container_width=True)
        st.bar_chart(comp["mae"].sort_values(ascending=True))
        st.caption("MAE in metres (lower is better). Gradient boosting wins; the "
                   "neural net is competitive after tuning.")
        fig = config.FIGURES_DIR / "model_comparison_mae.png"
        if fig.exists():
            st.image(str(fig))

# --------------------------------------------------------------------------
# Tab 3: anomaly inspection
# --------------------------------------------------------------------------
with tab3:
    st.subheader("Retrieval anomaly inspection")
    st.info("These are **anomalous** picks worth inspecting — the dataset has no "
            "error labels, so an anomaly is NOT a confirmed picking error.")
    summ = load_json("anomaly_summary.json")
    if summ:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total picks", f"{summ['total_picks']:,}")
        c2.metric("Statistical flags", f"{summ['statistical_flags']:,}")
        c3.metric("Isolation-Forest flags", f"{summ['isolation_forest_flags']:,}")
        st.metric("Flagged by both methods", f"{summ['flagged_by_both']:,}")
    else:
        st.warning("Run the pipeline to generate anomaly_summary.json.")

# --------------------------------------------------------------------------
# Tab 4: simulation
# --------------------------------------------------------------------------
with tab4:
    st.subheader("Policy simulation (estimates, not measured outcomes)")
    single = load_json("simulation_summary.json")
    batch = load_json("batching_summary.json")
    if batch:
        c1, c2, c3 = st.columns(3)
        c1.metric("Saving from batching", f"{batch['saving_from_batching_pct']:.0f}%")
        c2.metric("Saving from routing", f"{batch['saving_from_routing_pct']:.0f}%")
        c3.metric("Total saving", f"{batch['saving_total_pct']:.0f}%")
        fig = config.FIGURES_DIR / "batching_comparison.png"
        if fig.exists():
            st.image(str(fig))
    if single:
        st.caption(f"Single-order routing alone saves "
                   f"{single['estimated_distance_saving_pct']:.1f}%.")
    if not batch and not single:
        st.warning("Run the pipeline to generate the simulation summaries.")
