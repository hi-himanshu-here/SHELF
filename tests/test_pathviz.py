"""Tests for the path-visualisation helpers (new dashboard feature)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelf import geometry, pathviz

# A tiny synthetic layout: two aisles (different Y), a few shelves each.
LOOKUP = {
    "A-01-01": (100, 0), "A-01-02": (200, 0), "A-01-03": (300, 0),
    "B-01-01": (100, 90), "B-01-02": (200, 90), "B-01-03": (300, 90),
}
DEPOT = (geometry.CORRIDOR_X, 0)


def test_sample_returns_requested_count():
    stops = pathviz.sample_representative_locations(
        LOOKUP, num_locations=4, num_aisles=2, target_spread=50, seed=1)
    assert len(stops) == 4
    assert all(code in LOOKUP for code in stops)


def test_sample_empty_for_zero_locations():
    assert pathviz.sample_representative_locations(
        LOOKUP, 0, 1, 0.0) == []


def test_polyline_starts_and_ends_at_depot():
    stops_xy = [LOOKUP["A-01-02"], LOOKUP["B-01-03"]]
    path = pathviz.corridor_polyline(stops_xy, DEPOT)
    assert path[0] == DEPOT
    assert path[-1] == DEPOT


def test_polyline_length_matches_distance_model():
    # The drawn path length must equal the reported aisle-aware distance,
    # otherwise the visualisation would mislead.
    stops = ["A-01-02", "B-01-03"]
    stops_xy = [LOOKUP[s] for s in stops]
    path = pathviz.corridor_polyline(stops_xy, DEPOT)
    drawn = sum(
        abs(path[i][0] - path[i + 1][0]) + abs(path[i][1] - path[i + 1][1])
        for i in range(len(path) - 1)
    )
    reported = geometry.route_distance(stops, LOOKUP, DEPOT, order_stops=False)
    assert abs(drawn - reported) < 1e-6


def test_optimised_order_not_longer_than_given():
    stops_xy = [LOOKUP["A-01-03"], LOOKUP["A-01-01"], LOOKUP["B-01-02"]]
    given = pathviz.ordered_stops(stops_xy, DEPOT, optimise=False)
    opt = pathviz.ordered_stops(stops_xy, DEPOT, optimise=True)

    def tour_len(seq):
        pts = [DEPOT] + seq + [DEPOT]
        return sum(geometry.pair_distance(pts[i], pts[i + 1])
                   for i in range(len(pts) - 1))

    assert tour_len(opt) <= tour_len(given) + 1e-9


def test_walking_time_positive():
    assert pathviz.walking_time_seconds(1200, speed_mps=1.2) == 1000.0


def test_animated_svg_is_wellformed_and_has_elements():
    import xml.dom.minidom as minidom

    all_xy = list(LOOKUP.values())
    stops = ["A-01-02", "B-01-03"]
    stops_xy = [LOOKUP[s] for s in stops]
    naive = pathviz.corridor_polyline(stops_xy, DEPOT)
    opt = pathviz.corridor_polyline(
        pathviz.ordered_stops(stops_xy, DEPOT, optimise=True), DEPOT)

    svg = pathviz.animated_route_svg(
        all_xy, naive, opt, stops_xy, DEPOT, distance_m=1234, duration_s=4.0)

    # Must be parseable XML (well-formed SVG).
    minidom.parseString(svg)
    # Must contain the animated route, the moving picker, and stop markers.
    assert "<svg" in svg and "</svg>" in svg
    assert "animateMotion" in svg          # picker travels the path
    assert "stroke-dashoffset" in svg      # route draws on
    assert "1234" in svg                   # distance shown


def test_animated_svg_handles_single_stop():
    import xml.dom.minidom as minidom
    stops_xy = [LOOKUP["A-01-01"]]
    naive = pathviz.corridor_polyline(stops_xy, DEPOT)
    opt = pathviz.corridor_polyline(stops_xy, DEPOT)
    svg = pathviz.animated_route_svg(
        list(LOOKUP.values()), naive, opt, stops_xy, DEPOT, distance_m=500)
    minidom.parseString(svg)  # should not raise


# --- routing-policy comparison (the 4-panel feature) ----------------------

def _grid_lookup():
    """A richer synthetic layout: 4 aisles x 5 shelves, for policy contrast."""
    lk = {}
    for ai, y in enumerate([0, 100, 200, 300]):
        for xi, x in enumerate([120, 220, 320, 420, 520]):
            lk[f"{chr(65+ai)}-{xi:02d}"] = (x, y)
    return lk


def test_all_policies_return_same_stops():
    lk = _grid_lookup()
    depot = (geometry.CORRIDOR_X, 0)
    stops = [lk["A-00"], lk["C-03"], lk["B-01"], lk["D-04"], lk["A-04"]]
    for name, fn in pathviz.ROUTING_POLICIES.items():
        order = fn(stops, depot)
        assert sorted(order) == sorted(stops), f"{name} dropped/added stops"


def test_optimised_beats_unplanned():
    # Nearest-neighbour is GREEDY, so it is not guaranteed globally optimal
    # (S-shape can occasionally win). Its honest guarantee is that it beats the
    # unplanned/as-received order. That is what we assert.
    lk = _grid_lookup()
    depot = (geometry.CORRIDOR_X, 0)
    stops = [lk["A-00"], lk["C-03"], lk["B-01"], lk["D-04"], lk["A-04"],
             lk["D-00"], lk["B-04"]]
    ranked = pathviz.evaluate_policies(stops, depot)
    by_name = {r["name"]: r["distance_m"] for r in ranked}
    opt = next(v for k, v in by_name.items() if k.startswith("Optimised"))
    unplanned = next(v for k, v in by_name.items() if k.startswith("Unplanned"))
    assert opt <= unplanned + 1e-6


def test_evaluate_policies_sorted_ascending():
    lk = _grid_lookup()
    depot = (geometry.CORRIDOR_X, 0)
    stops = [lk["A-00"], lk["C-03"], lk["D-04"], lk["B-01"]]
    ranked = pathviz.evaluate_policies(stops, depot)
    dists = [r["distance_m"] for r in ranked]
    assert dists == sorted(dists)


def test_comparison_panels_html_wellformed():
    import xml.dom.minidom as md
    lk = _grid_lookup()
    depot = (geometry.CORRIDOR_X, 0)
    stops = [lk["A-00"], lk["C-03"], lk["D-04"], lk["B-01"], lk["A-04"]]
    ranked = pathviz.evaluate_policies(stops, depot)
    html = pathviz.comparison_panels_html(list(lk.values()), ranked, depot)
    # Each of the 4 panels must be a well-formed SVG. Count real SVG roots by
    # their xmlns (avoids matching the word 'svg' inside the driver script).
    assert html.count("<svg xmlns") == 4
    for chunk in html.split("<svg xmlns")[1:]:
        md.parseString("<svg xmlns" + chunk.split("</svg>")[0] + "</svg>")
    # The live-odometer driver and its data hooks must be present.
    assert "requestAnimationFrame" in html
    assert 'class="odo"' in html
