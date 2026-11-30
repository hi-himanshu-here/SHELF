#!/usr/bin/env python3
"""Build the editable SHELF talk deck using only Python's standard library."""

from __future__ import annotations

import csv
import html
import json
import math
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "results" / "metrics"
OUTPUT = ROOT / "SHELF_Presentation.pptx"

W_IN = 13.333333
H_IN = 7.5
EMU_PER_IN = 914400
W_EMU = 12192000
H_EMU = 6858000

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

NAVY = "10243A"
INK = "15263A"
MUTED = "526276"
TEAL = "087F78"
TEAL_LIGHT = "DDF2EF"
BLUE = "3974A8"
BLUE_LIGHT = "E6EFF8"
AMBER = "D78B21"
AMBER_LIGHT = "FBF0D9"
RED = "B94A55"
RED_LIGHT = "F8E8E9"
WHITE = "FFFFFF"
BG = "F4F7FA"
PANEL = "FFFFFF"
GRID = "DCE4EC"
PALE = "EEF3F7"
GREEN = "2E8B66"


def inch(value: float) -> int:
    return round(value * EMU_PER_IN)


def esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def read_csv(name: str) -> list[dict[str, str]]:
    path = METRICS / name
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(name: str) -> dict[str, object]:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def group_tree() -> str:
    return (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/>'
        '<p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
        '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
        '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    )


class Slide:
    def __init__(self, number: int):
        self.number = number
        self.next_id = 2
        self.items: list[str] = []

    def _id_name(self, name: str) -> tuple[int, str]:
        shape_id = self.next_id
        self.next_id += 1
        clean_name = esc(f"{name} {shape_id}")
        return shape_id, clean_name

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = None,
        line: str | None = None,
        radius: bool = False,
        name: str = "Shape",
    ) -> None:
        shape_id, shape_name = self._id_name(name)
        geom = "roundRect" if radius else "rect"
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            if fill
            else "<a:noFill/>"
        )
        line_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/>'
            "</a:solidFill></a:ln>"
            if line
            else "<a:ln><a:noFill/></a:ln>"
        )
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{shape_name}"/>'
            '<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{inch(x)}" y="{inch(y)}"/>'
            f'<a:ext cx="{max(1, inch(w))}" cy="{max(1, inch(h))}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
            f"{fill_xml}{line_xml}</p:spPr></p:sp>"
        )

    def text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        value: str,
        size: float = 16,
        color: str = INK,
        bold: bool = False,
        align: str = "l",
        valign: str = "ctr",
        fill: str | None = None,
        line: str | None = None,
        radius: bool = False,
        margin: float = 0.06,
        italic: bool = False,
        name: str = "Text",
    ) -> None:
        shape_id, shape_name = self._id_name(name)
        geom = "roundRect" if radius else "rect"
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            if fill
            else "<a:noFill/>"
        )
        line_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/>'
            "</a:solidFill></a:ln>"
            if line
            else "<a:ln><a:noFill/></a:ln>"
        )
        weight = ' b="1"' if bold else ""
        ital = ' i="1"' if italic else ""
        font_size = round(size * 100)
        body_margin = inch(margin)
        paragraphs = []
        for line_text in value.split("\n"):
            paragraphs.append(
                f'<a:p><a:pPr algn="{align}"/>'
                f'<a:r><a:rPr lang="en-US" sz="{font_size}"{weight}{ital}>'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                '<a:latin typeface="Aptos"/></a:rPr>'
                f'<a:t xml:space="preserve">{esc(line_text)}</a:t></a:r>'
                f'<a:endParaRPr lang="en-US" sz="{font_size}"/></a:p>'
            )
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{shape_name}"/>'
            '<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{inch(x)}" y="{inch(y)}"/>'
            f'<a:ext cx="{max(1, inch(w))}" cy="{max(1, inch(h))}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
            f"{fill_xml}{line_xml}</p:spPr>"
            f'<p:txBody><a:bodyPr wrap="square" anchor="{valign}" '
            f'lIns="{body_margin}" rIns="{body_margin}" '
            f'tIns="{body_margin}" bIns="{body_margin}"/>'
            f"<a:lstStyle/>{''.join(paragraphs)}</p:txBody></p:sp>"
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = GRID,
        width: int = 12700,
        dash: str = "solid",
        name: str = "Line",
    ) -> None:
        shape_id, shape_name = self._id_name(name)
        left, top = min(x1, x2), min(y1, y2)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        flip_h = ' flipH="1"' if x2 < x1 else ""
        flip_v = ' flipV="1"' if y2 < y1 else ""
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{shape_name}"/>'
            '<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm{flip_h}{flip_v}><a:off x="{inch(left)}" y="{inch(top)}"/>'
            f'<a:ext cx="{max(1, inch(dx))}" cy="{max(1, inch(dy))}"/></a:xfrm>'
            '<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/>'
            f'</a:solidFill><a:prstDash val="{dash}"/></a:ln>'
            "</p:spPr></p:sp>"
        )

    def circle(
        self,
        cx: float,
        cy: float,
        diameter: float,
        fill: str,
        line: str | None = None,
        name: str = "Dot",
    ) -> None:
        shape_id, shape_name = self._id_name(name)
        line_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/>'
            "</a:solidFill></a:ln>"
            if line
            else "<a:ln><a:noFill/></a:ln>"
        )
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{shape_name}"/>'
            '<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{inch(cx - diameter / 2)}" '
            f'y="{inch(cy - diameter / 2)}"/><a:ext cx="{inch(diameter)}" '
            f'cy="{inch(diameter)}"/></a:xfrm>'
            '<a:prstGeom prst="ellipse"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f"{line_xml}</p:spPr></p:sp>"
        )

    def xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sld xmlns:a="{A_NS}" xmlns:r="{R_NS}" xmlns:p="{P_NS}">'
            '<p:cSld><p:bg><p:bgPr><a:solidFill>'
            f'<a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/>'
            "</p:bgPr></p:bg><p:spTree>"
            f"{group_tree()}{''.join(self.items)}"
            '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/>'
            "</p:clrMapOvr></p:sld>"
        )


def add_chrome(
    slide: Slide,
    title: str,
    tag: str,
    share: str,
    source: str = "",
) -> None:
    tag_colors = {
        "CORE": (TEAL, WHITE),
        "OPTIONAL": (AMBER, NAVY),
        "BACKUP": (BLUE, WHITE),
    }
    bg, fg = tag_colors[tag]
    slide.text(
        0.62, 0.29, 1.26, 0.33, f"[{tag}]", 11, fg, True, "ctr",
        fill=bg, radius=True, margin=0.02, name=f"{tag} tag"
    )
    slide.text(2.03, 0.29, 4.8, 0.33, share.upper(), 10, MUTED, True, margin=0.02)
    slide.text(0.62, 0.69, 12.0, 0.57, title, 28, NAVY, True, valign="ctr")
    slide.box(0.62, 1.36, 12.09, 0.015, GRID)
    slide.box(0.62, 7.13, 12.09, 0.012, GRID)
    if source:
        slide.text(0.64, 7.18, 11.55, 0.19, source, 8.5, MUTED, margin=0)
    slide.text(12.05, 7.15, 0.6, 0.25, f"{slide.number:02d}", 9, MUTED, align="r", margin=0)


def add_card(
    slide: Slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: str = TEAL,
    fill: str = PANEL,
    title_size: float = 17,
    body_size: float = 13,
) -> None:
    slide.box(x, y, w, h, fill, GRID, radius=True, name="Card")
    slide.box(x, y, 0.07, h, accent, radius=True, name="Accent")
    slide.text(x + 0.2, y + 0.12, w - 0.34, 0.4, title, title_size, NAVY, True, valign="ctr")
    slide.text(x + 0.2, y + 0.56, w - 0.34, h - 0.66, body, body_size, MUTED, valign="t")


def bar_row(
    slide: Slide,
    x: float,
    y: float,
    label: str,
    value: float,
    max_value: float,
    bar_w: float,
    color: str,
    label_w: float = 2.0,
    value_text: str | None = None,
    row_h: float = 0.49,
) -> None:
    slide.text(x, y, label_w, row_h, label, 11.5, INK, margin=0.02)
    start = x + label_w + 0.08
    slide.box(start, y + row_h * 0.27, bar_w, row_h * 0.42, PALE, radius=True)
    slide.box(start, y + row_h * 0.27, max(0.04, bar_w * value / max_value), row_h * 0.42,
              color, radius=True)
    label_value = value_text or f"{value:,.0f}"
    slide.text(start + bar_w + 0.08, y, 0.72, row_h, label_value, 10.5, NAVY, True, margin=0.01)


def make_slide_1() -> Slide:
    slide = Slide(1)
    add_chrome(slide, "Walking is the hidden cost behind an order", "CORE", "Situation")
    slide.text(0.68, 1.49, 11.8, 0.42,
               "Can SHELF estimate the trip before anyone starts?", 19, TEAL, True)
    terms = [
        ("PICK", "Collect an item.\nExample: one pair of shoes.", TEAL),
        ("SKU", "One exact product and size.\nExample: blue runner, size 8.", BLUE),
        ("WAVE", "Jobs released together.\nLike several errands in one trip.", AMBER),
        ("PICK-PATH", "The shelves visited on a trip.\nLike a route through a shop.", BLUE),
        ("BATCHING", "Group nearby jobs on one cart.\nLike errands in the same block.", TEAL),
        ("RELEASE TIME", "When work becomes available.\nNot when it is finished.", AMBER),
    ]
    positions = [(0.7 + col * 4.04, 2.12 + row * 1.82) for row in range(2) for col in range(3)]
    for (title, body, accent), (x, y) in zip(terms, positions):
        add_card(slide, x, y, 3.76, 1.55, title, body, accent, title_size=16.5, body_size=13)
    slide.text(0.75, 6.05, 11.7, 0.62,
               "The simple question: which trip will need more walking, even if both orders contain four items?",
               16, NAVY, True, align="ctr")
    return slide


def make_slide_2(split: dict[str, object]) -> Slide:
    slide = Slide(2)
    add_chrome(
        slide,
        "What the records can tell us",
        "CORE",
        "Hindrance",
        "Source: project dataset and processed wave table. A planned stop is not proof of a completed pick.",
    )
    cards = [
        ("32,634", "customer orders", TEAL),
        ("122,370", "order lines", BLUE),
        ("215,192", "planned-pick rows", AMBER),
        (f"{split['n_waves']:,}", "usable waves after location coverage filter", TEAL),
    ]
    for i, (metric, label, accent) in enumerate(cards):
        x = 0.68 + i * 3.08
        slide.box(x, 1.64, 2.8, 1.08, PANEL, GRID, radius=True)
        slide.text(x + 0.16, 1.76, 2.45, 0.43, metric, 23, accent, True, align="ctr")
        slide.text(x + 0.16, 2.22, 2.45, 0.3, label, 11.5, MUTED, align="ctr")
    slide.text(0.78, 3.02, 11.7, 0.32, "What we can reconstruct from each plan", 17, NAVY, True)
    flow = [
        ("1", "Order", "items and quantity"),
        ("2", "Planned stops", "where the plan says to go"),
        ("3", "Aisle map", "mapped shelf coordinates"),
        ("4", "Reference route", "estimated distance, not tracked walking"),
    ]
    for i, (num, title, body) in enumerate(flow):
        x = 0.72 + i * 3.1
        slide.box(x, 3.56, 2.62, 1.22, BLUE_LIGHT if i == 3 else PANEL, GRID, radius=True)
        slide.circle(x + 0.28, 3.86, 0.34, TEAL if i < 3 else AMBER)
        slide.text(x + 0.16, 3.7, 0.24, 0.32, num, 12, WHITE, True, align="ctr", margin=0)
        slide.text(x + 0.52, 3.64, 1.95, 0.32, title, 14, NAVY, True)
        slide.text(x + 0.18, 4.1, 2.25, 0.5, body, 11.5, MUTED, valign="t")
        if i < 3:
            slide.text(x + 2.68, 3.88, 0.4, 0.35, ">", 18, TEAL, True, align="ctr")
    slide.box(0.78, 5.17, 5.85, 1.17, RED_LIGHT, radius=True)
    slide.text(0.98, 5.3, 5.42, 0.31, "The missing stopwatch", 15, RED, True)
    slide.text(0.98, 5.68, 5.42, 0.51,
               "No actual finish times or promised deadlines: we cannot label true lateness.",
               12.5, INK, valign="t")
    slide.box(6.78, 5.17, 5.75, 1.17, AMBER_LIGHT, radius=True)
    slide.text(6.98, 5.3, 5.35, 0.31, "The missing scan confirmation", 15, AMBER, True)
    slide.text(6.98, 5.68, 5.35, 0.51,
               "The quantity is planned, not verified as picked. This is not a confirmed picking error.",
               12.5, INK, valign="t")
    slide.text(0.82, 6.56, 11.7, 0.3,
               "The target is a route rebuilt from planned shelf locations. It is not a worker's measured walk.",
               13, NAVY, True, align="ctr")
    return slide


def make_slide_3(regression: list[dict[str, str]]) -> Slide:
    slide = Slide(3)
    add_chrome(slide, "Teach, improve, choose", "CORE", "Actions")
    history = {row["model"]: row for row in regression if row["feature_set"].startswith("B:")}
    comp_linear = next(row for row in regression if row["model"] == "Linear Regression"
                       and row["feature_set"].startswith("A:"))
    count = next(row for row in regression if row["model"].startswith("Count rule"))
    steps = [
        ("1  Start simple", "Count rule\n737 m test MAE", float(count["mae"]), BLUE),
        ("2  Add order mix", "Linear regression\n631 m test MAE", float(comp_linear["mae"]), BLUE),
        ("3  Add earlier shelf history", "Same linear model\n554 m test MAE", float(history["Linear Regression"]["mae"]), TEAL),
        ("4  Compare nonlinear models", "RF 534 m  |  GB 527 m\nNeural net 557 m", float(history["Gradient Boosting"]["mae"]), AMBER),
    ]
    xs = [0.72, 3.84, 6.96, 10.08]
    for i, (title, body, value, accent) in enumerate(steps):
        x = xs[i]
        slide.box(x, 2.0, 2.52, 2.33, PANEL, GRID, radius=True)
        slide.text(x + 0.18, 2.2, 2.16, 0.55, title, 15, accent, True, valign="t")
        slide.text(x + 0.18, 2.9, 2.16, 0.72, body, 14, NAVY, True, valign="t")
        slide.box(x + 0.18, 3.82, 2.05, 0.12, PALE, radius=True)
        slide.box(x + 0.18, 3.82, 2.05 * (1 - value / 1400), 0.12, accent, radius=True)
        if i < 3:
            slide.text(x + 2.62, 2.86, 0.42, 0.4, ">", 20, TEAL, True, align="ctr")
    slide.box(0.75, 4.78, 7.45, 1.25, TEAL_LIGHT, radius=True)
    slide.text(0.98, 4.94, 6.98, 0.33, "One change at a time", 16, TEAL, True)
    slide.text(0.98, 5.34, 6.95, 0.48,
               "Adding past shelf patterns improved the same linear model by 77 m on the test set.",
               13, INK, valign="t")
    slide.box(8.55, 4.78, 3.98, 1.25, BLUE_LIGHT, radius=True)
    slide.text(8.78, 4.94, 3.5, 0.33, "Pick the winner fairly", 15.5, BLUE, True)
    slide.text(8.78, 5.34, 3.5, 0.5,
               "Gradient boosting was chosen on validation MAE: 523 m, not on test.",
               12.5, INK, valign="t")
    slide.text(0.8, 6.35, 11.8, 0.38,
               "The course baseline is linear regression; boosting is the beyond-course tree refinement.",
               13.2, NAVY, True, align="ctr")
    return slide


def make_slide_4(regression: list[dict[str, str]], examples: list[dict[str, str]]) -> Slide:
    slide = Slide(4)
    add_chrome(
        slide,
        "How close were the guesses?",
        "CORE",
        "Results",
        "Source: regression.csv and distance_examples.csv. Route references are reconstructed from plans, not tracked walks.",
    )
    slide.box(0.65, 1.62, 5.92, 5.28, PANEL, GRID, radius=True)
    slide.text(0.88, 1.8, 5.5, 0.35, "Test MAE (metres; lower is better)", 15, NAVY, True)
    rows_by_model = {r["model"]: r for r in regression if r["feature_set"].startswith("B:")}
    count_row = next(r for r in regression if r["model"].startswith("Count rule"))
    linear_a = next(r for r in regression if r["model"] == "Linear Regression"
                    and r["feature_set"].startswith("A:"))
    chart_rows = [
        ("Count rule", float(count_row["mae"]), BLUE),
        ("Linear: order mix", float(linear_a["mae"]), BLUE),
        ("Linear + history", float(rows_by_model["Linear Regression"]["mae"]), TEAL),
        ("Random forest", float(rows_by_model["Random Forest"]["mae"]), TEAL),
        ("Gradient boost", float(rows_by_model["Gradient Boosting"]["mae"]), AMBER),
        ("Neural net", float(rows_by_model["Neural Net (MLP)"]["mae"]), TEAL),
    ]
    for i, (label, value, color) in enumerate(chart_rows):
        bar_row(slide, 0.88, 2.35 + i * 0.56, label, value, 800, 2.37, color,
                label_w=1.65, value_text=f"{value:.0f}", row_h=0.48)
    slide.text(0.91, 5.92, 5.35, 0.7,
               "Boosting: 527 m average error, 29% below the 737 m count rule. It is only 7 m ahead of RF.",
               12, INK, True, valign="t")

    slide.box(6.78, 1.62, 5.9, 5.28, PANEL, GRID, radius=True)
    slide.text(7.02, 1.8, 5.4, 0.35, "Predicted vs. reconstructed route", 15, NAVY, True)
    slide.text(7.16, 2.16, 5.05, 0.27, "Distance in metres; diagonal = a perfect estimate", 10.5, MUTED)
    px, py, pw, ph = 7.52, 2.68, 4.55, 3.48
    max_val = max(max(float(r["reference_m"]), float(r["selected_m"])) for r in examples)
    axis_max = max(2000, math.ceil(max_val / 2000) * 2000)
    for tick in range(5):
        fraction = tick / 4
        gx = px + pw * fraction
        gy = py + ph * (1 - fraction)
        slide.line(gx, py, gx, py + ph, GRID, 9000)
        slide.line(px, gy, px + pw, gy, GRID, 9000)
        tick_val = axis_max * fraction
        slide.text(gx - 0.32, py + ph + 0.08, 0.64, 0.22, f"{tick_val / 1000:g}k",
                   8.5, MUTED, align="ctr", margin=0)
        slide.text(px - 0.48, py + ph - fraction * ph - 0.11, 0.4, 0.2,
                   f"{tick_val / 1000:g}k", 8.5, MUTED, align="r", margin=0)
    slide.line(px, py + ph, px + pw, py, TEAL, 18000)
    sample_n = min(80, len(examples))
    for idx in range(sample_n):
        source_idx = round(idx * (len(examples) - 1) / max(1, sample_n - 1))
        row = examples[source_idx]
        xv = float(row["reference_m"])
        yv = float(row["selected_m"])
        dot_x = px + pw * max(0, min(1, xv / axis_max))
        dot_y = py + ph * (1 - max(0, min(1, yv / axis_max)))
        slide.circle(dot_x, dot_y, 0.075, TEAL, WHITE, "Held-out wave")
    slide.text(7.55, 6.61, 4.9, 0.2,
               f"{sample_n} evenly spaced held-out waves shown; test set has {len(examples):,}.",
               9.5, MUTED, align="ctr")
    return slide


def add_route_frame(slide: Slide, x: float, y: float, w: float, title: str,
                    order: list[str], accent: str, caption: str) -> None:
    slide.text(x, y, w, 0.3, title, 13.5, NAVY, True)
    line_y = y + 0.75
    start_x = x + 0.15
    gap = (w - 0.35) / (len(order) - 1)
    slide.line(start_x + 0.16, line_y + 0.16, start_x + gap * (len(order) - 1) + 0.16,
               line_y + 0.16, GRID, 20000)
    for i, stop in enumerate(order):
        cx = start_x + i * gap + 0.16
        is_depot = stop == "D"
        slide.circle(cx, line_y + 0.16, 0.36, NAVY if is_depot else accent, WHITE)
        slide.text(cx - 0.14, line_y + 0.02, 0.28, 0.28, stop, 10, WHITE, True, align="ctr", margin=0)
        if i < len(order) - 1:
            slide.text(cx + 0.18, line_y + 0.02, max(0.2, gap - 0.28), 0.28, ">",
                       11, MUTED, True, align="ctr", margin=0)
    slide.text(x, y + 1.05, w, 0.38, caption, 10.5, MUTED, valign="t")


def make_slide_5(simulation: list[dict[str, str]]) -> Slide:
    slide = Slide(5)
    add_chrome(
        slide,
        "Try better plans",
        "CORE",
        "Results / Extensions",
        "Source: simulation_summary.csv, 32 held-out test days. Percent changes are simulated, not measured warehouse outcomes.",
    )
    slide.box(0.65, 1.62, 4.48, 5.28, PANEL, GRID, radius=True)
    slide.text(0.88, 1.82, 4.0, 0.42, "Routing race: same stops, new order", 14.5, NAVY, True)
    add_route_frame(slide, 0.94, 2.42, 3.78, "A  Follow the list", ["D", "1", "2", "3", "4", "D"],
                    BLUE, "Example sequence only; not actual shelf coordinates.")
    add_route_frame(slide, 0.94, 4.16, 3.78, "B  Reorder the visit", ["D", "2", "4", "1", "3", "D"],
                    TEAL, "Schematic only; the saved results use the mapped test plans.")
    slide.text(0.9, 6.34, 3.95, 0.32, "D = start / packing desk; 1-4 = shelf stops", 9.5, MUTED)

    rows = {r["policy"]: r for r in simulation}
    original = rows["A. Recorded"]
    route = rows["B. + NN/2-opt routing"]
    balanced = rows["C. + ML-balanced assignment"]
    rebatch = rows["D. Re-batched carts + routing + balance"]
    slide.box(5.36, 1.62, 7.32, 5.28, PANEL, GRID, radius=True)
    slide.text(5.62, 1.82, 6.65, 0.35, "What changed in the test replay?", 15, NAVY, True)
    slide.text(5.65, 2.26, 6.5, 0.3, "Total simulated walking (km; lower is better)", 11, MUTED)
    dist = [
        ("A  Original", float(original["total_distance_km"]), BLUE),
        ("B  New route", float(route["total_distance_km"]), TEAL),
        ("C  + ML balance", float(balanced["total_distance_km"]), TEAL),
        ("D  Re-batch*", float(rebatch["total_distance_km"]), AMBER),
    ]
    for i, (label, value, color) in enumerate(dist):
        bar_row(slide, 5.68, 2.62 + i * 0.48, label, value, 8500, 3.9, color,
                label_w=1.35, value_text=f"{value:,.0f}", row_h=0.4)
    slide.box(5.62, 4.66, 6.78, 0.02, GRID)
    base_finish = float(original["mean_makespan_min"])
    route_finish = float(route["mean_makespan_min"])
    balanced_finish = float(balanced["mean_makespan_min"])
    rebatch_finish = float(rebatch["mean_makespan_min"])
    pct_route_to_bal = 100 * (route_finish - balanced_finish) / route_finish
    pct_rebatch = 100 * (float(original["total_distance_km"]) -
                         float(rebatch["total_distance_km"])) / float(original["total_distance_km"])
    slide.text(5.68, 4.83, 6.5, 0.3, "Mean time until the last worker finishes (minutes)", 11, MUTED)
    finish = [
        ("A  Original", base_finish, BLUE),
        ("B  Route", route_finish, TEAL),
        ("C  ML balance", balanced_finish, TEAL),
        ("D  Re-batch*", rebatch_finish, AMBER),
    ]
    for i, (label, value, color) in enumerate(finish):
        bar_row(slide, 5.68, 5.17 + i * 0.39, label, value, 1200, 3.9, color,
                label_w=1.35, value_text=f"{value:,.0f}", row_h=0.34)
    slide.text(5.7, 6.78, 6.55, 0.22,
               f"B saves 16.3% walking; C then cuts finish time by {pct_route_to_bal:.0f}% vs B. "
               f"*D uses hindsight; walking falls {pct_rebatch:.1f}% vs A.",
               9.2, NAVY, True, margin=0)
    return slide


def make_slide_6() -> Slide:
    slide = Slide(6)
    add_chrome(slide, "What we learned", "CORE", "Extensions / honesty")
    cards = [
        ("1  Forecast", "Estimate planned route distance before a wave starts.", TEAL),
        ("2  Plan", "Use the estimate as one input to workload assignment.", BLUE),
        ("3  Measure", "Collect real walks, finish times, deadlines, and scan-confirmed picks.", AMBER),
    ]
    for i, (title, body, accent) in enumerate(cards):
        add_card(slide, 0.78 + i * 4.08, 2.0, 3.76, 1.58, title, body, accent,
                 title_size=16.5, body_size=13)
    slide.box(0.82, 4.04, 11.7, 1.12, NAVY, radius=True)
    slide.text(1.05, 4.18, 11.25, 0.28, "What SHELF does not claim", 14, "B9D9E5", True)
    slide.text(1.05, 4.55, 11.25, 0.44,
               "Not actual lateness. Not verified picking errors. Simulation is not a live measurement. "
               "Illustrative labor value is not revenue.",
               14, WHITE, True)
    slide.text(0.9, 5.62, 11.4, 0.65,
               "If every exact shelf is already assigned, calculate the route from the map. "
               "Use ML only for uncertainty the map cannot resolve.",
               16, NAVY, True, align="ctr")
    slide.text(0.9, 6.48, 11.4, 0.32,
               "Walking is hidden - measure it before optimizing.", 18, TEAL, True, align="ctr")
    return slide


def make_slide_7(simulation: list[dict[str, str]], labor: list[dict[str, str]]) -> Slide:
    slide = Slide(7)
    add_chrome(
        slide,
        "What might shorter walking be worth?",
        "OPTIONAL",
        "Illustrative scenario",
        "Source: route-only test replay and labor_replay.csv; walking speed from src/shelf/config.py. $25/hour is an example input, not a wage benchmark.",
    )
    rows = {r["policy"]: r for r in simulation}
    saved_m = (float(rows["A. Recorded"]["total_distance_km"]) -
               float(rows["B. + NN/2-opt routing"]["total_distance_km"])) * 1000
    n_orders = int(labor[0]["test_orders"])
    m_per_order = saved_m / n_orders
    orders_month = 100 * 30
    monthly_distance = m_per_order * orders_month
    monthly_hours = monthly_distance / 1.2 / 3600
    monthly_value = monthly_hours * 25
    slide.box(0.72, 1.68, 4.02, 2.12, NAVY, radius=True)
    slide.text(0.96, 1.9, 3.5, 0.32, "Scenario assumptions", 16, "B9D9E5", True)
    slide.text(0.96, 2.34, 3.48, 1.15,
               f"{m_per_order:.2f} m/order from test replay\n"
               "100 orders/day x 30 days/month\n"
               "1.2 m/s; CAD $25/worker-hour*",
               13, WHITE, valign="t")
    slide.text(0.98, 3.44, 3.45, 0.24, "*Illustrative only; no wage data in the dataset.", 9, "B9D9E5")
    periods = [("MONTH", 1, monthly_value), ("QUARTER", 3, monthly_value * 3),
               ("YEAR", 12, monthly_value * 12)]
    for i, (period, multiplier, value) in enumerate(periods):
        x = 5.05 + i * 2.52
        slide.box(x, 1.9, 2.27, 1.7, PANEL, GRID, radius=True)
        slide.text(x + 0.13, 2.08, 2.01, 0.3, period, 12, MUTED, True, align="ctr")
        slide.text(x + 0.13, 2.48, 2.01, 0.48, f"${value:,.0f}", 22, TEAL, True, align="ctr")
        slide.text(x + 0.13, 3.04, 2.01, 0.32, "labor-time equivalent", 9.5, MUTED, align="ctr")
    slide.box(0.75, 4.18, 11.88, 1.12, AMBER_LIGHT, radius=True)
    slide.text(1.02, 4.34, 11.25, 0.34, "This is not revenue, measured payroll savings, or ML-caused savings.",
               16, NAVY, True)
    slide.text(1.02, 4.77, 11.25, 0.34,
               "The distance gain comes from a separate route-order heuristic. The ML assignment did not reduce total walking vs route-only.",
               12.5, INK)
    slide.text(0.85, 5.74, 11.6, 0.7,
               f"Math: {m_per_order:.2f} m/order x 3,000 orders/month = "
               f"{monthly_distance / 1000:.2f} km/month; divide by 1.2 m/s, then multiply by $25/hour.",
               13, NAVY, True, align="ctr")
    return slide


def make_slide_8() -> Slide:
    slide = Slide(8)
    add_chrome(slide, "When should we calculate, and when might ML help?",
               "OPTIONAL", "Direct distance lookup")
    add_card(slide, 0.85, 2.05, 5.3, 2.0, "Exact shelf chosen already",
             "Use the warehouse map to calculate the planned route directly. "
             "That is the right baseline when every item's destination is known.",
             TEAL, title_size=18, body_size=14)
    add_card(slide, 7.15, 2.05, 5.3, 2.0, "Shelf not chosen yet",
             "Historical shelf patterns may help estimate work earlier, but compare "
             "the forecast with the deterministic route once locations are assigned.",
             BLUE, title_size=18, body_size=14)
    slide.text(6.2, 2.72, 0.9, 0.5, "OR", 16, AMBER, True, align="ctr")
    slide.box(0.9, 4.77, 11.5, 1.04, BLUE_LIGHT, radius=True)
    slide.text(1.18, 4.94, 10.95, 0.62,
               "This dataset shows historical pick locations. It does not show that a modern warehouse lacks location or inventory knowledge.",
               14, NAVY, True, align="ctr")
    slide.text(1.05, 6.17, 10.95, 0.44,
               "The model's useful window is before exact stops are known - not instead of a known map.",
               15, TEAL, True, align="ctr")
    return slide


def make_slide_9(split: dict[str, object]) -> Slide:
    slide = Slide(9)
    add_chrome(slide, "Data engineering and leakage control", "BACKUP", "Method depth")
    steps = [
        ("Normalize", "Shoe sizes recorded x10 were corrected.\nExample: 85 -> US 8.5.", TEAL),
        ("Map", "About 89% of planned-pick rows mapped to shelf coordinates.", BLUE),
        ("Filter", "Keep waves with at least 95% of stops located: 7,680 waves.", AMBER),
        ("Split by date", f"{split['train']:,} train  |  {split['val']:,} validation  |  "
         f"{split['test']:,} test; full days stay together.", TEAL),
    ]
    for i, (title, body, accent) in enumerate(steps):
        add_card(slide, 0.73 + i * 3.08, 1.95, 2.83, 1.63, title, body, accent,
                 title_size=15.5, body_size=12)
    slide.box(0.78, 4.12, 11.75, 1.43, PANEL, GRID, radius=True)
    slide.text(1.02, 4.28, 11.2, 0.32, "Historical features are time-safe", 16, TEAL, True)
    slide.text(1.02, 4.72, 11.1, 0.58,
               "Likely shelf locations are built only from earlier days. The distance target follows the planned stop sequence "
               "inferred from file order and the aisle map.",
               13, INK, valign="t")
    slide.box(0.78, 5.86, 11.75, 0.68, RED_LIGHT, radius=True)
    slide.text(1.02, 6.02, 11.1, 0.34,
               "Important: route order is inferred; no device tracked the worker's actual path.",
               13, RED, True, align="ctr")
    return slide


def make_slide_10(regression: list[dict[str, str]], bootstrap: list[dict[str, str]],
                  tolerance: list[dict[str, str]]) -> Slide:
    slide = Slide(10)
    add_chrome(slide, "Model selection, alternatives, and error tolerance", "BACKUP", "Method depth")
    gb = next(r for r in regression if r["model"] == "Gradient Boosting"
              and r["feature_set"].startswith("B:"))
    count = next(r for r in regression if r["model"].startswith("Count rule"))
    rf = next(r for r in regression if r["model"] == "Random Forest"
              and r["feature_set"].startswith("B:"))
    mlp = next(r for r in regression if r["model"] == "Neural Net (MLP)"
                and r["feature_set"].startswith("B:"))
    boot = next(r for r in bootstrap if r["model"] == "Gradient Boosting"
                and r["vs"] == "Count rule (n_lines)")
    tol = {r["model"]: r for r in tolerance}
    cards = [
        ("Selection", f"Validation MAE: {float(gb['validation_mae']):.0f} m\n"
         f"Test MAE: {float(gb['mae']):.0f} m\nR2: {float(gb['r2']):.3f}", TEAL),
        ("Baseline gain", f"Count rule: {float(count['mae']):.0f} m\n"
         f"MAE gain: {float(boot['mean']):.0f} m\n"
         f"95% paired CI: {float(boot['ci_low']):.0f}-{float(boot['ci_high']):.0f} m", BLUE),
        ("Close alternatives", f"Random forest: {float(rf['mae']):.0f} m\n"
         f"Neural net: {float(mlp['mae']):.0f} m\nOnly a small GB-RF gap.", AMBER),
    ]
    for i, (title, body, accent) in enumerate(cards):
        add_card(slide, 0.82 + i * 4.07, 1.95, 3.72, 1.8, title, body, accent,
                 title_size=16.5, body_size=13)
    slide.text(0.93, 4.22, 11.4, 0.38, "Planning margin from validation errors (empirical, not a guarantee)", 15, NAVY, True)
    y_values = [
        ("Count rule", float(tol["Count rule (n_lines)"]["half_width_m"]),
         float(tol["Count rule (n_lines)"]["test_coverage"]), BLUE),
        ("Gradient boosting", float(tol["Gradient Boosting"]["half_width_m"]),
         float(tol["Gradient Boosting"]["test_coverage"]), TEAL),
    ]
    for i, (label, width, coverage, color) in enumerate(y_values):
        y = 4.83 + i * 0.62
        slide.text(0.98, y, 2.25, 0.33, label, 12, NAVY, True)
        slide.box(3.35, y + 0.03, 4.25, 0.26, PALE, radius=True)
        slide.box(3.35, y + 0.03, 4.25 * width / 1700, 0.26, color, radius=True)
        slide.text(7.76, y - 0.01, 2.1, 0.34, f"+/- {width:,.0f} m", 12, NAVY, True)
        slide.text(10.03, y - 0.01, 2.2, 0.34, f"{coverage * 100:.1f}% test coverage",
                   11.5, MUTED)
    slide.text(1.0, 6.25, 11.2, 0.42,
               "Count needs a wider margin; compare interval width and coverage together, not just one number.",
               13, INK, align="ctr")
    return slide


def make_slide_11(delay_rows: list[dict[str, str]], delay_meta: dict[str, object]) -> Slide:
    slide = Slide(11)
    add_chrome(slide, "The lateness forecast is really a long-work warning", "BACKUP", "Label honesty")
    proxy = next(r for r in delay_rows if r["model"] == "Logistic Regression")
    baseline = next(r for r in delay_rows if r["model"] == "Single-feature rule")
    slide.box(0.78, 1.9, 5.45, 1.2, NAVY, radius=True)
    slide.text(1.03, 2.07, 4.95, 0.28, "Estimated work time", 14, "B9D9E5", True)
    slide.text(1.03, 2.47, 4.95, 0.42,
               "reconstructed route / 1.2 m/s + planned units x 10 s",
               15, WHITE, True)
    slide.box(6.72, 1.9, 5.77, 1.2, AMBER_LIGHT, radius=True)
    slide.text(6.96, 2.07, 5.22, 0.28, "Warning label", 14, AMBER, True)
    slide.text(6.96, 2.47, 5.22, 0.42,
               f"Above {float(delay_meta['threshold_minutes']):.2f} minutes (training 75th percentile)",
               14, NAVY, True)
    slide.text(0.96, 3.54, 11.3, 0.36, "Test average precision (higher is better)", 15, NAVY, True)
    bar_row(slide, 1.02, 4.08, "Single-feature count rule", float(baseline["pr_auc"]), 1.0,
            4.5, BLUE, label_w=2.3, value_text=f"{float(baseline['pr_auc']):.3f}", row_h=0.48)
    bar_row(slide, 1.02, 4.72, "Logistic regression", float(proxy["pr_auc"]), 1.0,
            4.5, TEAL, label_w=2.3, value_text=f"{float(proxy['pr_auc']):.3f}", row_h=0.48)
    slide.box(0.82, 5.62, 11.7, 0.89, RED_LIGHT, radius=True)
    slide.text(1.08, 5.77, 11.15, 0.32,
               "No deadlines or actual finish times exist. This is not a prediction of late shipments.",
               15, RED, True, align="ctr")
    slide.text(1.05, 6.21, 11.2, 0.22,
               "The 86-minute cutoff is an assumed work-time proxy, not a promised service deadline.",
               10.5, MUTED, align="ctr")
    return slide


def make_slide_12(simulation: list[dict[str, str]], fairness: dict[str, object]) -> Slide:
    slide = Slide(12)
    add_chrome(slide, "Simulation assumptions and fairness limits", "BACKUP", "Operational caveats")
    policies = {r["policy"]: r for r in simulation}
    metrics = [
        ("Route only", f"{abs(float(policies['B. + NN/2-opt routing']['distance_change_pct'])):.1f}% less walking",
         f"{abs(float(policies['B. + NN/2-opt routing']['makespan_change_pct'])):.1f}% less finish time vs original", BLUE),
        ("ML work balance", "same walking as route only",
         f"{abs(float(policies['B. + NN/2-opt routing']['makespan_change_pct']) - float(policies['C. + ML-balanced assignment']['makespan_change_pct'])):.1f}% less finish time vs route only", TEAL),
        ("Hindsight re-batch", f"{abs(float(policies['D. Re-batched carts + routing + balance']['distance_change_pct'])):.1f}% less walking",
         "Uses locations known after the plan is complete", AMBER),
    ]
    for i, (title, metric, detail, accent) in enumerate(metrics):
        add_card(slide, 0.78 + i * 4.08, 1.82, 3.72, 1.53, title,
                 metric + "\n" + detail, accent, title_size=15.5, body_size=12)
    slide.box(0.8, 3.8, 7.25, 2.35, PANEL, GRID, radius=True)
    slide.text(1.04, 3.98, 6.75, 0.35, "Replay assumptions", 16, NAVY, True)
    assumptions = (
        "Fixed walking speed: 1.2 m/s; handling: 10 s per planned unit.\n"
        "No congestion; depot-to-depot paths; work can be reassigned within the test day.\n"
        "Original visit order is inferred from file order, not a tracked picker route.\n"
        "The scheduler-plus-model comparison does not isolate ML from another scheduler."
    )
    slide.text(1.04, 4.42, 6.7, 1.53, assumptions, 12, INK, valign="t")
    slide.box(8.38, 3.8, 4.15, 2.35, BLUE_LIGHT, radius=True)
    slide.text(8.62, 3.98, 3.65, 0.35, "Fairness audit", 16, BLUE, True)
    slide.text(8.62, 4.42, 3.62, 1.53,
               f"Workload Gini: {float(fairness['workload_gini']):.3f} across "
               f"{int(fairness['operators'])} operators.\n"
               f"Residuals differ across {int(fairness['operators_ge30_waves'])} operators "
               f"with >=30 waves (p={float(fairness['kruskal_p']):.3f}).\n"
               "Not a productivity ranking or proof of unfairness.",
               11.5, INK, valign="t")
    slide.text(0.98, 6.43, 11.25, 0.35,
               "The records omit hours worked, availability, accommodations, and other duties.",
               12.5, NAVY, True, align="ctr")
    return slide


def slide_layout_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldLayout xmlns:a="{A_NS}" xmlns:r="{R_NS}" xmlns:p="{P_NS}" '
        'type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>'
        f"{group_tree()}</p:spTree></p:cSld>"
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
    )


def slide_master_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldMaster xmlns:a="{A_NS}" xmlns:r="{R_NS}" xmlns:p="{P_NS}">'
        f'<p:cSld><p:spTree>{group_tree()}</p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" '
        'accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" '
        'accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst>'
        '<p:txStyles><p:titleStyle><a:lvl1pPr algn="l"><a:defRPr sz="2800" b="1"/></a:lvl1pPr>'
        '</p:titleStyle><p:bodyStyle><a:lvl1pPr><a:defRPr sz="1600"/></a:lvl1pPr></p:bodyStyle>'
        '<p:otherStyle><a:defPPr><a:defRPr sz="1200"/></a:defPPr></p:otherStyle></p:txStyles>'
        '</p:sldMaster>'
    )


def theme_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<a:theme xmlns:a="{A_NS}" name="SHELF">'
        '<a:themeElements><a:clrScheme name="SHELF">'
        '<a:dk1><a:srgbClr val="10243A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="15263A"/></a:dk2><a:lt2><a:srgbClr val="F4F7FA"/></a:lt2>'
        '<a:accent1><a:srgbClr val="087F78"/></a:accent1><a:accent2><a:srgbClr val="3974A8"/></a:accent2>'
        '<a:accent3><a:srgbClr val="D78B21"/></a:accent3><a:accent4><a:srgbClr val="B94A55"/></a:accent4>'
        '<a:accent5><a:srgbClr val="2E8B66"/></a:accent5><a:accent6><a:srgbClr val="526276"/></a:accent6>'
        '<a:hlink><a:srgbClr val="087F78"/></a:hlink><a:folHlink><a:srgbClr val="3974A8"/></a:folHlink>'
        '</a:clrScheme><a:fontScheme name="Aptos">'
        '<a:majorFont><a:latin typeface="Aptos Display"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>'
        '<a:minorFont><a:latin typeface="Aptos"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>'
        '</a:fontScheme><a:fmtScheme name="SHELF">'
        '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr"/></a:gs>'
        '<a:gs pos="100000"><a:schemeClr val="phClr"/></a:gs></a:gsLst>'
        '<a:lin ang="0" scaled="0"/></a:gradFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
        '<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
        '<a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle>'
        '<a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        '</a:fmtScheme></a:themeElements></a:theme>'
    )


def content_types_xml(slide_count: int) -> str:
    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
    ]
    overrides.extend(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, slide_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Types xmlns="{CT_NS}"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'{"".join(overrides)}</Types>'
    )


def presentation_xml(slide_count: int) -> str:
    slide_ids = "".join(
        f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>'
        for i in range(1, slide_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:presentation xmlns:a="{A_NS}" xmlns:r="{R_NS}" xmlns:p="{P_NS}">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"<p:sldIdLst>{slide_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{W_EMU}" cy="{H_EMU}" type="wide"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '<p:defaultTextStyle><a:defPPr><a:defRPr lang="en-US" sz="1800">'
        '<a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
        '<a:latin typeface="Aptos"/></a:defRPr></a:defPPr></p:defaultTextStyle>'
        '</p:presentation>'
    )


def relationships_xml(entries: list[tuple[str, str, str]]) -> str:
    rels = "".join(
        f'<Relationship Id="{rid}" Type="{kind}" Target="{target}"/>'
        for rid, kind, target in entries
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{REL_NS}">{rels}</Relationships>'
    )


def build() -> None:
    regression = read_csv("regression.csv")
    examples = read_csv("distance_examples.csv")
    simulation = read_csv("simulation_summary.csv")
    split = read_json("split.json")
    bootstrap = read_csv("regression_bootstrap.csv")
    tolerance = read_csv("distance_tolerance.csv")
    delay_rows = read_csv("delay_classification.csv")
    delay_meta = read_json("delay_meta.json")
    fairness = read_json("fairness.json")
    labor = read_csv("labor_replay.csv")

    slides = [
        make_slide_1(),
        make_slide_2(split),
        make_slide_3(regression),
        make_slide_4(regression, examples),
        make_slide_5(simulation),
        make_slide_6(),
        make_slide_7(simulation, labor),
        make_slide_8(),
        make_slide_9(split),
        make_slide_10(regression, bootstrap, tolerance),
        make_slide_11(delay_rows, delay_meta),
        make_slide_12(simulation, fairness),
    ]

    root_rels = relationships_xml([
        ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
         "ppt/presentation.xml"),
    ])
    presentation_rels = [
        ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster",
         "slideMasters/slideMaster1.xml"),
    ]
    presentation_rels.extend(
        (f"rId{i + 1}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",
         f"slides/slide{i}.xml")
        for i in range(1, len(slides) + 1)
    )
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", content_types_xml(len(slides)))
        package.writestr("_rels/.rels", root_rels)
        package.writestr("ppt/presentation.xml", presentation_xml(len(slides)))
        package.writestr("ppt/_rels/presentation.xml.rels", relationships_xml(presentation_rels))
        package.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml())
        package.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            relationships_xml([
                ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
                 "../slideLayouts/slideLayout1.xml"),
                ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme",
                 "../theme/theme1.xml"),
            ]),
        )
        package.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml())
        package.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            relationships_xml([
                ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster",
                 "../slideMasters/slideMaster1.xml"),
            ]),
        )
        package.writestr("ppt/theme/theme1.xml", theme_xml())
        for i, slide in enumerate(slides, start=1):
            package.writestr(f"ppt/slides/slide{i}.xml", slide.xml())
            package.writestr(
                f"ppt/slides/_rels/slide{i}.xml.rels",
                relationships_xml([
                    ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
                     "../slideLayouts/slideLayout1.xml"),
                ]),
            )
    print(f"Created {OUTPUT} ({len(slides)} editable slides)")


if __name__ == "__main__":
    build()
