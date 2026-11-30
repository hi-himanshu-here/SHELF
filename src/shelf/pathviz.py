"""Helpers for visualising a pick route on the warehouse map.

The dashboard's sliders describe an order abstractly (how many locations, how
many aisles, how spread out). To DRAW a path we need concrete shelf positions,
so we sample a representative set of real storage locations that match those
slider values, then build the corridor-aware walking polyline.

Everything here is pure/reusable (no Streamlit, no plotting) so it can be unit
tested and reused. The dashboard only renders what these functions return.
"""
from __future__ import annotations

import numpy as np

from . import geometry


def sample_representative_locations(
    lookup: dict[str, tuple[float, float]],
    num_locations: int,
    num_aisles: int,
    target_spread: float,
    seed: int = 0,
) -> list[str]:
    """Pick real storage locations that roughly match the requested shape.

    We choose `num_aisles` aisles, distribute `num_locations` stops across them,
    and then nudge the selection toward the requested spatial spread by biasing
    aisle choice to be close together (low spread) or far apart (high spread).

    This is a *representative* order for visualisation - clearly labelled as such
    in the UI - not a real historical order.
    """
    rng = np.random.default_rng(seed)
    if num_locations <= 0:
        return []

    # Group locations by aisle letter (first token of the code, e.g. 'J-20-21').
    by_aisle: dict[str, list[str]] = {}
    for code in lookup:
        aisle = code.split("-")[0]
        by_aisle.setdefault(aisle, []).append(code)

    # Order aisles by their mean Y so "close" aisles are adjacent in the list.
    aisle_order = sorted(
        by_aisle,
        key=lambda a: np.mean([lookup[c][1] for c in by_aisle[a]]),
    )
    n_aisles = max(1, min(num_aisles, len(aisle_order)))

    # Spread control: a high target spread picks aisles spaced far apart; a low
    # one picks a contiguous block of aisles.
    max_spread = 460.0  # matches the slider's max
    if target_spread >= 0.5 * max_spread and n_aisles > 1:
        idx = np.linspace(0, len(aisle_order) - 1, n_aisles).round().astype(int)
        chosen_aisles = [aisle_order[i] for i in idx]
    else:
        start = rng.integers(0, max(1, len(aisle_order) - n_aisles + 1))
        chosen_aisles = aisle_order[start:start + n_aisles]

    # Distribute the stops across the chosen aisles as evenly as possible.
    stops: list[str] = []
    per = max(1, num_locations // len(chosen_aisles))
    for aisle in chosen_aisles:
        candidates = by_aisle[aisle]
        k = min(per, len(candidates))
        stops.extend(rng.choice(candidates, size=k, replace=False).tolist())
    # Top up / trim to the exact count.
    while len(stops) < num_locations:
        aisle = chosen_aisles[rng.integers(0, len(chosen_aisles))]
        stops.append(by_aisle[aisle][rng.integers(0, len(by_aisle[aisle]))])
    return stops[:num_locations]


def corridor_polyline(
    stops_xy: list[tuple[float, float]],
    depot: tuple[float, float],
) -> list[tuple[float, float]]:
    """Build the actual walked path (list of (x, y) vertices) for a tour.

    The walk follows the same rule as the distance model: to move between two
    points in different aisles, go out to the main corridor (x = CORRIDOR_X),
    travel along Y, then into the target aisle. This makes the drawn path match
    the distance that is reported, instead of misleading straight lines.
    """
    cx = geometry.CORRIDOR_X
    path = [depot]
    current = depot
    for nxt in list(stops_xy) + [depot]:
        ax, ay = current
        bx, by = nxt
        if abs(ay - by) < 1e-6:
            # Same aisle run: walk straight in X.
            path.append((bx, by))
        else:
            # Out to corridor, along Y, into the next aisle.
            path.append((cx, ay))
            path.append((cx, by))
            path.append((bx, by))
        current = nxt
    return path


def walking_time_seconds(distance_m: float, speed_mps: float = 1.2) -> float:
    """Convert a walking distance to an estimated time.

    1.2 m/s is a common assumed picker walking speed. This is an ESTIMATE for
    illustration - the dataset has no measured walking time - so the UI labels
    it as such.
    """
    return distance_m / speed_mps if speed_mps > 0 else 0.0


def ordered_stops(
    stops_xy: list[tuple[float, float]],
    depot: tuple[float, float],
    optimise: bool,
) -> list[tuple[float, float]]:
    """Return stops in visiting order: as-given, or nearest-neighbour optimised."""
    if optimise:
        return geometry._nearest_neighbour_order(list(stops_xy), depot)
    return list(stops_xy)


# ===========================================================================
# ANIMATED SVG RENDERER
# ===========================================================================
# We build a self-contained, self-animating SVG. The browser animates it
# natively (SMIL + CSS), so it is smooth, needs no extra Python dependency, and
# does NOT re-run when a Streamlit widget changes. This is purely a string
# builder - no plotting libraries, fully unit-testable.


def _fit_box(points, max_width, max_height, pad):
    """Compute an aspect-correct SVG box and a world->pixel mapping.

    The warehouse is tall and narrow (y spans ~1440 m, x ~580 m). To avoid the
    content being squashed into a corner, we SIZE THE SVG to the data's aspect
    ratio (within the given max box) instead of forcing a fixed landscape frame.
    Returns (width, height, to_px).
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    span_x = (maxx - minx) or 1.0
    span_y = (maxy - miny) or 1.0
    aspect = span_x / span_y  # width / height of the real warehouse

    # Fit the largest aspect-correct box inside (max_width, max_height).
    inner_w = max_width - 2 * pad
    inner_h = max_height - 2 * pad
    if inner_w / inner_h > aspect:
        # Height-limited: use full height, shrink width to match aspect.
        draw_h = inner_h
        draw_w = draw_h * aspect
    else:
        draw_w = inner_w
        draw_h = draw_w / aspect
    width = draw_w + 2 * pad
    height = draw_h + 2 * pad
    sx = draw_w / span_x
    sy = draw_h / span_y

    def to_px(pt):
        px = pad + (pt[0] - minx) * sx
        py = height - pad - (pt[1] - miny) * sy  # flip Y (warehouse Y grows up)
        return px, py

    return width, height, to_px


def _polyline_length(pts):
    """Manhattan-free: straight pixel length of a polyline (for dash timing)."""
    total = 0.0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        total += ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    return total


def animated_route_svg(
    all_shelf_xy,
    naive_polyline,
    optimised_polyline,
    stops_xy,
    depot,
    distance_m,
    duration_s=12.0,
    max_width=560,
    max_height=680,
    pad=30,
    accent="#2c7fb8",
) -> str:
    """Return a complete animated SVG (string) of the pick route.

    Elements, all animated natively by the browser (SMIL):
      * faint shelf dots for warehouse context (aspect-correct, fills the frame),
      * the naive route (static dashed, for comparison),
      * a PICKER that walks the actual floor path and leaves a growing TRAIL,
      * numbered stop markers that light up as the picker reaches them,
      * a progress bar that fills over the walk.

    The trail is the key realism cue: a highlighted copy of the route that is
    revealed in lock-step with the moving dot (same stroke-dash timing), so you
    literally see where the agent has already walked.

    Coordinates are in world metres; we size and scale internally.
    """
    # Size the canvas to the data's aspect ratio so the whole warehouse shows.
    frame_pts = list(all_shelf_xy) + list(optimised_polyline) + [depot]
    width, height, to_px = _fit_box(frame_pts, max_width, max_height, pad)

    opt_px = [to_px(p) for p in optimised_polyline]
    naive_px = [to_px(p) for p in naive_polyline]
    stops_px = [to_px(p) for p in stops_xy]
    depot_px = to_px(depot)

    # Shelf backdrop: dedupe to unique (x, y) footprints (z-levels stack on the
    # same x,y, which would otherwise emit tens of thousands of dots).
    unique_xy = sorted({(round(p[0]), round(p[1])) for p in all_shelf_xy})
    shelf_dots = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="#dde3ec"/>'
        for px, py in (to_px(p) for p in unique_xy)
    )

    opt_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for (x, y) in opt_px)
    opt_len = _polyline_length(opt_px) or 1.0
    naive_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for (x, y) in naive_px)

    # Stop markers light up as the picker reaches them (timed by cumulative len).
    marker_svg = []
    for i, (x, y) in enumerate(stops_px, start=1):
        # Cumulative pixel length of the route up to this stop -> begin time.
        upto = _polyline_length(opt_px[:min(i + 1, len(opt_px))])
        begin = min(0.99, upto / opt_len) * duration_s
        marker_svg.append(
            f'<g>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="#cfd8e6" '
            f'stroke="white" stroke-width="2">'
            f'<animate attributeName="fill" to="{accent}" dur="0.25s" '
            f'begin="{begin:.2f}s" fill="freeze"/></circle>'
            f'<text x="{x:.1f}" y="{y+4:.1f}" font-size="11" fill="#33475b" '
            f'text-anchor="middle" font-family="sans-serif" '
            f'font-weight="bold">{i}'
            f'<animate attributeName="fill" to="white" dur="0.25s" '
            f'begin="{begin:.2f}s" fill="freeze"/></text>'
            f'</g>'
        )
    markers = "".join(marker_svg)

    # The TRAIL: a copy of the route revealed in lock-step with the dot. We use
    # stroke-dash so the visible portion grows from the depot outward, exactly
    # tracing where the agent has walked.
    trail = (
        f'<path d="{opt_d}" fill="none" stroke="{accent}" stroke-width="4" '
        f'stroke-linecap="round" stroke-linejoin="round" opacity="0.9" '
        f'stroke-dasharray="{opt_len:.1f}" stroke-dashoffset="{opt_len:.1f}">'
        f'<animate attributeName="stroke-dashoffset" from="{opt_len:.1f}" '
        f'to="0" dur="{duration_s}s" fill="freeze" '
        f'repeatCount="indefinite"/></path>'
    )
    # A soft "ghost" of the full route underneath, so the goal is visible.
    ghost = (
        f'<path d="{opt_d}" fill="none" stroke="{accent}" stroke-width="2" '
        f'stroke-dasharray="2,6" opacity="0.25"/>'
    )

    # Picker dot walks the real floor path (animateMotion on the same path),
    # with a subtle pulsing halo so the eye tracks it easily.
    picker = (
        f'<g>'
        f'<circle r="11" fill="{accent}" opacity="0.25">'
        f'<animateMotion dur="{duration_s}s" fill="freeze" '
        f'repeatCount="indefinite" path="{opt_d}" rotate="auto"/>'
        f'<animate attributeName="r" values="9;14;9" dur="1s" '
        f'repeatCount="indefinite"/></circle>'
        f'<circle r="7" fill="#d7301f" stroke="white" stroke-width="2.5">'
        f'<animateMotion dur="{duration_s}s" fill="freeze" '
        f'repeatCount="indefinite" path="{opt_d}"/></circle>'
        f'</g>'
    )

    depot_marker = (
        f'<g>'
        f'<rect x="{depot_px[0]-10:.1f}" y="{depot_px[1]-10:.1f}" width="20" '
        f'height="20" rx="4" fill="#d7301f" stroke="white" stroke-width="2.5"/>'
        f'<text x="{depot_px[0]:.1f}" y="{depot_px[1]-16:.1f}" font-size="11" '
        f'fill="#555" text-anchor="middle" font-family="sans-serif" '
        f'font-weight="bold">START / END</text>'
        f'</g>'
    )

    progress_bar = (
        f'<rect x="{pad}" y="{height-16}" width="{width-2*pad}" height="7" '
        f'rx="3.5" fill="none" stroke="#cfd6e0" stroke-width="1"/>'
        f'<rect x="{pad}" y="{height-16}" width="0" height="7" rx="3.5" '
        f'fill="{accent}"><animate attributeName="width" from="0" '
        f'to="{width-2*pad}" dur="{duration_s}s" fill="freeze" '
        f'repeatCount="indefinite"/></rect>'
    )

    legend = (
        f'<g font-family="sans-serif" font-size="11">'
        f'<line x1="{pad}" y1="20" x2="{pad+22}" y2="20" stroke="#f0a0a0" '
        f'stroke-width="2" stroke-dasharray="5,4"/>'
        f'<text x="{pad+28}" y="24" fill="#888">unplanned order</text>'
        f'<line x1="{pad+150}" y1="20" x2="{pad+172}" y2="20" stroke="{accent}" '
        f'stroke-width="4"/>'
        f'<text x="{pad+178}" y="24" fill="#33475b" font-weight="bold">'
        f'optimised {int(distance_m)} m</text>'
        f'</g>'
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" \
height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" role="img">
  <rect width="{width:.0f}" height="{height:.0f}" fill="#fbfcfe" rx="10"/>
  {shelf_dots}
  <path d="{naive_d}" fill="none" stroke="#f0a0a0" stroke-width="1.6" \
stroke-dasharray="5,4" opacity="0.7"/>
  {ghost}
  {trail}
  {depot_marker}
  {markers}
  {picker}
  {legend}
  {progress_bar}
</svg>'''
    return svg


# ===========================================================================
# ROUTING POLICIES (for the 4-panel comparison)
# ===========================================================================
# These are DIFFERENT WAYS TO ORDER THE SAME STOPS - i.e. different routing
# heuristics. They produce genuinely different walking paths and distances, so
# comparing them is honest (unlike comparing ML models, which only differ in
# the effort NUMBER they predict, not the route). Each returns the stops in
# visiting order; the picker always starts and ends at the depot.


def policy_optimised(stops_xy, depot):
    """Nearest-neighbour: always walk to the closest unvisited stop. The smart
    policy - usually the shortest of the four."""
    return geometry._nearest_neighbour_order(list(stops_xy), depot)


def policy_s_shape(stops_xy, depot):
    """S-shape / serpentine: a classic warehouse heuristic. Sort stops by aisle
    (y band), then snake through them - up one aisle, down the next. Simple for
    workers to follow, moderately efficient."""
    # Group by aisle (shared Y), order aisles by Y, alternate X direction.
    from collections import defaultdict
    aisles = defaultdict(list)
    for p in stops_xy:
        aisles[round(p[1])].append(p)
    ordered = []
    for i, y in enumerate(sorted(aisles)):
        run = sorted(aisles[y], key=lambda p: p[0], reverse=(i % 2 == 1))
        ordered.extend(run)
    return ordered


def policy_return_to_depot(stops_xy, depot):
    """Return-to-depot ordering: visit stops sorted by distance from the depot
    (closest first). Models a picker who keeps coming back toward the start -
    tidy but causes repeated long legs."""
    return sorted(stops_xy, key=lambda p: geometry.pair_distance(depot, p))


def policy_unplanned(stops_xy, depot):
    """Unplanned: stops in an arbitrary (as-received) order - here, by location
    code proxy via original sequence. The worst case, lots of backtracking."""
    return list(stops_xy)


ROUTING_POLICIES = {
    "Optimised (nearest-neighbour)": policy_optimised,
    "S-shape (serpentine)": policy_s_shape,
    "Return-to-depot": policy_return_to_depot,
    "Unplanned (as received)": policy_unplanned,
}


def evaluate_policies(stops_xy, depot, lookup_codes=None):
    """Run every routing policy on the same stops; return a ranked list.

    Each entry: dict(name, order(list of xy), distance_m, time_s). Sorted by
    distance ascending (best first), so the UI can lay panels out best->worst.
    """
    results = []
    for name, fn in ROUTING_POLICIES.items():
        order = fn(stops_xy, depot)
        dist = _tour_distance(order, depot)
        results.append({
            "name": name,
            "order": order,
            "distance_m": dist,
            "time_s": walking_time_seconds(dist),
        })
    results.sort(key=lambda r: r["distance_m"])
    return results


def _tour_distance(stops_xy, depot):
    """Aisle-aware tour distance: depot -> stops in order -> depot."""
    pts = [depot] + list(stops_xy) + [depot]
    return sum(geometry.pair_distance(pts[i], pts[i + 1])
               for i in range(len(pts) - 1))


# ===========================================================================
# SINGLE-PANEL RENDERER FOR THE POLICY COMPARISON
# ===========================================================================
# Each panel shows ONE routing policy on the warehouse. The crucial design
# choice for intuition: every panel shares the SAME wall-clock animation window
# (`window_s`), but each picker's speed is REAL - it covers its own route in a
# time proportional to that route's length. So the shortest route finishes
# first and its picker is already resting at the depot while longer routes are
# still walking. The audience SEES the best policy win a race, with no words.


def policy_panel_svg(
    all_shelf_xy,
    order_xy,
    depot,
    distance_m,
    max_distance_m,
    window_s,
    rank,
    policy_name,
    panel_w=300,
    panel_h=560,
    pad=24,
):
    """Return an animated SVG for one routing policy panel.

    Parameters
    ----------
    order_xy       : stops in this policy's visiting order.
    distance_m     : this policy's tour distance.
    max_distance_m : the worst policy's distance (sets the shared time scale).
    window_s       : total animation window shared by all panels (seconds).
    rank           : 1 = best (shortest). Drives the medal/colour.
    """
    frame_pts = list(all_shelf_xy) + [depot] + list(order_xy)
    width, height, to_px = _fit_box(frame_pts, panel_w, panel_h, pad)

    # Build the corridor-aware polyline the picker actually walks.
    poly = corridor_polyline(order_xy, depot)
    poly_px = [to_px(p) for p in poly]
    path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for (x, y) in poly_px)
    path_len = _polyline_length(poly_px) or 1.0

    # Shared-timeline trick: this picker's walk time is proportional to its REAL
    # distance, so the shortest route finishes earliest within the window.
    walk_s = window_s * (distance_m / max_distance_m) if max_distance_m else window_s
    walk_s = max(0.6, walk_s)

    # Shelf backdrop (deduped unique footprints).
    unique_xy = sorted({(round(p[0]), round(p[1])) for p in all_shelf_xy})
    shelf = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.5" fill="#e1e6ee"/>'
        for px, py in (to_px(p) for p in unique_xy)
    )

    accent = {1: "#1a9850", 2: "#4393c3", 3: "#f4a259", 4: "#d7301f"}.get(rank, "#4393c3")
    medal = {1: "🥇", 2: "🥈", 3: "🥉", 4: ""}.get(rank, "")

    # Ghost of the full route (so the goal is visible from the start).
    ghost = (f'<path d="{path_d}" fill="none" stroke="{accent}" '
             f'stroke-width="1.5" stroke-dasharray="2,6" opacity="0.25"/>')

    # Trail revealed in lock-step with the picker. Single-shot + freeze; the
    # whole group is restarted together by one JS clock (see panels_html), so
    # the panels stay in sync instead of each looping on its own period.
    trail = (
        f'<path d="{path_d}" fill="none" stroke="{accent}" stroke-width="3.5" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'stroke-dasharray="{path_len:.1f}" stroke-dashoffset="{path_len:.1f}">'
        f'<animate attributeName="stroke-dashoffset" from="{path_len:.1f}" '
        f'to="0" dur="{walk_s:.2f}s" fill="freeze"/>'
        f'</path>'
    )

    # Stop dots (small, uniform - enough to see traversal, not crowded).
    stop_dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{accent}" '
        f'stroke="white" stroke-width="1.5"/>'
        for (x, y) in (to_px(p) for p in order_xy)
    )

    picker = (
        f'<g>'
        f'<circle r="8" fill="{accent}" opacity="0.3">'
        f'<animateMotion dur="{walk_s:.2f}s" fill="freeze" '
        f'path="{path_d}"/></circle>'
        f'<circle r="5.5" fill="{accent}" stroke="white" stroke-width="2">'
        f'<animateMotion dur="{walk_s:.2f}s" fill="freeze" '
        f'path="{path_d}"/></circle>'
        f'</g>'
    )

    depot_px = to_px(depot)
    depot_marker = (
        f'<rect x="{depot_px[0]-7:.1f}" y="{depot_px[1]-7:.1f}" width="14" '
        f'height="14" rx="3" fill="#333" stroke="white" stroke-width="2"/>'
    )

    # "Finished" badge appears when this picker returns to depot.
    done = (
        f'<text x="{width/2:.0f}" y="{height/2:.0f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="15" font-weight="bold" '
        f'fill="{accent}" opacity="0">✓ done'
        f'<animate attributeName="opacity" from="0" to="1" dur="0.3s" '
        f'begin="{walk_s:.2f}s" fill="freeze"/></text>'
    )

    # Header: policy name + a LIVE ODOMETER that counts metres up as the picker
    # walks. The odometer text is driven by a tiny JS tick (added once in
    # comparison_panels_html); it reads data-dist (final metres) and data-dur
    # (walk seconds) and eases the displayed value from 0 to the final.
    total_s = int(walking_time_seconds(distance_m))
    header = (
        f'<text x="12" y="20" font-family="sans-serif" font-size="13" '
        f'font-weight="bold" fill="#222">{medal} {policy_name}</text>'
        f'<text class="odo" data-dist="{int(distance_m)}" '
        f'data-dur="{walk_s:.2f}" data-time="{total_s}" '
        f'x="12" y="39" font-family="sans-serif" font-size="13" '
        f'fill="{accent}" font-weight="bold">0 m · 0 s</text>'
    )

    border = (f'<rect x="1.5" y="1.5" width="{width-3:.0f}" height="{height-3:.0f}" '
              f'rx="10" fill="none" stroke="{accent}" stroke-width="'
              f'{3 if rank==1 else 1.2}" opacity="{0.9 if rank==1 else 0.4}"/>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" \
height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">
  <rect width="{width:.0f}" height="{height:.0f}" fill="#fcfdff" rx="10"/>
  {shelf}{ghost}{trail}{stop_dots}{depot_marker}{picker}{done}{header}{border}
</svg>'''


def comparison_panels_html(all_shelf_xy, policies, depot, window_s=14.0):
    """Assemble the 4 policy panels into one responsive flex row of SVGs.

    `policies` is the ranked list from evaluate_policies(). The worst distance
    sets the shared time scale so the best policy visibly finishes first.
    """
    max_d = max(p["distance_m"] for p in policies) or 1.0
    panels = []
    for rank, p in enumerate(policies, start=1):
        svg = policy_panel_svg(
            all_shelf_xy, p["order"], depot, p["distance_m"], max_d,
            window_s, rank, p["name"])
        panels.append(f'<div style="flex:1;min-width:230px;max-width:320px">'
                      f'{svg}</div>')

    # One shared JS clock drives everything so the panels stay in sync:
    #   * every CYCLE seconds it resets each SVG's SMIL timeline to 0 (so all
    #     pickers restart the race together), then
    #   * eases each .odo label's metres/seconds from 0 to its final value over
    #     that panel's own walk duration (shorter route -> counter stops sooner).
    # CYCLE = longest walk + a short pause so viewers can read the result.
    pause_s = 1.5
    cycle_s = window_s + pause_s
    driver_js = (
        "<script>(function(){"
        "var svgs=document.querySelectorAll('svg');"
        "var odos=document.querySelectorAll('.odo');"
        "var CYCLE=" + f"{cycle_s:.2f}" + ";"
        "function fmt(n){return Math.round(n).toLocaleString();}"
        "var t0=performance.now();var lastCycle=-1;"
        "function resetClocks(){for(var i=0;i<svgs.length;i++){"
        "try{svgs[i].setCurrentTime(0);}catch(e){}}}"
        "function frame(now){"
        "var tot=(now-t0)/1000;var cyc=Math.floor(tot/CYCLE);var e=tot%CYCLE;"
        "if(cyc!==lastCycle){lastCycle=cyc;resetClocks();}"
        "for(var i=0;i<odos.length;i++){var el=odos[i];"
        "var dist=+el.getAttribute('data-dist');"
        "var dur=+el.getAttribute('data-dur');"
        "var tt=+el.getAttribute('data-time');"
        "var f=Math.min(1,e/dur);"
        "el.textContent=fmt(dist*f)+' m \\u00b7 '+fmt(tt*f)+' s';}"
        "requestAnimationFrame(frame);}"
        "requestAnimationFrame(frame);})();</script>"
    )
    return (f'<div style="display:flex;gap:10px;justify-content:center;'
            f'flex-wrap:wrap;align-items:flex-start">{"".join(panels)}</div>'
            f'{driver_js}')
