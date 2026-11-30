"""
SHELF Presentation Builder
Generates SHELF_Presentation.pptx from results data and figures.
Run: python3 build_pptx.py
"""

import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm
import io

# ─── Paths ───────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(ROOT, "results", "figures")
METRICS = os.path.join(ROOT, "results", "metrics")
OUT_PPTX = os.path.join(ROOT, "SHELF_Presentation.pptx")

# ─── Design tokens ───────────────────────────────────────────────────────────
DARK_BG   = RGBColor(0x1A, 0x1A, 0x2E)   # very dark navy
ACCENT1   = RGBColor(0x0F, 0xAB, 0xE4)   # bright cyan
ACCENT2   = RGBColor(0xE9, 0x4F, 0x37)   # vivid red-orange
ACCENT3   = RGBColor(0x39, 0xD3, 0x53)   # bright green
LIGHT_TXT = RGBColor(0xF0, 0xF0, 0xF0)
MID_TXT   = RGBColor(0xAA, 0xBB, 0xCC)
GOLD      = RGBColor(0xFF, 0xC2, 0x00)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

# ─── Helpers ─────────────────────────────────────────────────────────────────

def add_slide(prs, layout_idx=6):
    layout = prs.slide_layouts[layout_idx]
    slide = prs.slides.add_slide(layout)
    # Remove all placeholders and shapes
    for shape in list(slide.shapes):
        sp = shape._element
        sp.getparent().remove(sp)
    # Set background
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = DARK_BG
    return slide


def txbox(slide, left, top, width, height, text="", fontsize=18,
          bold=False, color=LIGHT_TXT, align=PP_ALIGN.LEFT, italic=False, wrap=True):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(fontsize)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = hex_to_rgb(color)
    return tb


def add_line(slide, x1, y1, x2, y2, color=ACCENT1, width_pt=2):
    from pptx.util import Pt as Pts
    line = slide.shapes.add_connector(1, x1, y1, x2, y2)
    line.line.color.rgb = hex_to_rgb(color)
    line.line.width = Pts(width_pt)


def hex_to_rgb(val):
    """Accept RGBColor or hex string '#RRGGBB'."""
    if isinstance(val, RGBColor):
        return val
    val = val.lstrip("#")
    return RGBColor(int(val[0:2],16), int(val[2:4],16), int(val[4:6],16))


def add_rect(slide, left, top, width, height, fill_color=ACCENT1, line_color=None, alpha=None):
    shape = slide.shapes.add_shape(1, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = hex_to_rgb(fill_color)
    if line_color:
        shape.line.color.rgb = hex_to_rgb(line_color)
    else:
        shape.line.fill.background()
    return shape


def fig_to_stream(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf


def add_tag(slide, tag, left=Inches(0.15), top=Inches(0.08)):
    color_map = {"[CORE]": ACCENT3, "[OPTIONAL]": GOLD, "[BACKUP]": ACCENT2}
    col = color_map.get(tag, MID_TXT)
    # pill background
    pill = slide.shapes.add_shape(9, left, top, Inches(1.1), Inches(0.3))
    pill.fill.solid()
    pill.fill.fore_color.rgb = hex_to_rgb(col)
    pill.line.fill.background()
    # text
    tb = slide.shapes.add_textbox(left + Inches(0.05), top + Inches(0.02),
                                   Inches(1.0), Inches(0.26))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = tag
    run.font.size = Pt(9)
    run.font.bold = True
    run.font.color.rgb = DARK_BG


def header_bar(slide, title, subtitle="", tag=None):
    """Dark bar across the top with title."""
    bar = add_rect(slide, 0, 0, SLIDE_W, Inches(1.05), fill_color=RGBColor(0x0D,0x0D,0x20))
    # accent line
    add_rect(slide, 0, Inches(1.05), SLIDE_W, Inches(0.03), fill_color=ACCENT1)
    # title
    txbox(slide, Inches(0.3), Inches(0.08), Inches(11), Inches(0.5),
          text=title, fontsize=28, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        txbox(slide, Inches(0.3), Inches(0.6), Inches(11), Inches(0.35),
              text=subtitle, fontsize=14, color=MID_TXT, align=PP_ALIGN.LEFT)
    if tag:
        add_tag(slide, tag, left=Inches(11.9), top=Inches(0.1))


# ─── Figure generators ───────────────────────────────────────────────────────

MUTED_DARK = "#1A1A2E"
C_CYAN  = "#0FABE4"
C_RED   = "#E94F37"
C_GREEN = "#39D353"
C_GOLD  = "#FFC200"
C_GREY  = "#6B7280"

def make_regression_mae_chart():
    """Bar chart: MAE by model for feature set B."""
    models = ["Count\nrule", "Linear\nreg.", "Random\nforest", "Grad.\nboosting", "Neural\nnet"]
    maes   = [737, 554, 534, 527, 557]
    colors = [C_GREY, C_CYAN, C_CYAN, C_GREEN, C_CYAN]
    edge   = ["none","none","none",C_GOLD,"none"]

    fig, ax = plt.subplots(figsize=(6, 4), facecolor=MUTED_DARK)
    ax.set_facecolor(MUTED_DARK)
    bars = ax.bar(models, maes, color=colors, edgecolor=edge, linewidth=2.5, zorder=3)
    # baseline ghost
    ax.axhline(1240, color=C_RED, linestyle="--", linewidth=1.5, label="Mean baseline 1,240 m", zorder=2)
    # labels on bars
    for bar, v in zip(bars, maes):
        ax.text(bar.get_x()+bar.get_width()/2, v+15, f"{v}", ha="center",
                va="bottom", fontsize=11, color="white", fontweight="bold")
    ax.set_ylabel("Test MAE (metres)", color=C_CYAN, fontsize=12)
    ax.set_ylim(0, 1400)
    ax.yaxis.set_tick_params(colors="white")
    ax.xaxis.set_tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.yaxis.grid(True, color="#2A2A3E", zorder=0)
    ax.set_title("Model comparison — test MAE (feature set B)", color="white",
                 fontsize=13, pad=10, fontweight="bold")
    ax.legend(fontsize=10, facecolor="#1A1A2E", edgecolor="#444", labelcolor="white")
    # gold star on selected
    ax.text(3, 527-60, "★ selected", ha="center", va="top", color=C_GOLD,
            fontsize=10, fontweight="bold")
    plt.tight_layout()
    return fig


def make_scatter_chart():
    """Predicted vs actual scatter (subsample of distance_examples.csv)."""
    rows = []
    csv_path = os.path.join(METRICS, "distance_examples.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    actual  = [float(r["reference_m"]) for r in rows]
    pred_gb = [float(r["selected_m"])  for r in rows]
    pred_ct = [float(r["count_m"])     for r in rows]

    fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor=MUTED_DARK)
    ax.set_facecolor(MUTED_DARK)

    ax.scatter(actual, pred_ct, c=C_GREY, s=25, alpha=0.5, label="Count rule (737 m)", zorder=2)
    ax.scatter(actual, pred_gb, c=C_CYAN, s=35, alpha=0.7, label="Grad. boosting ★ (527 m)", zorder=3)

    # perfect prediction line
    mn = min(min(actual), min(pred_gb))
    mx = max(max(actual), max(pred_gb))
    ax.plot([mn, mx], [mn, mx], color=C_GREEN, lw=1.8, linestyle="--",
            label="Perfect prediction", zorder=4)

    ax.set_xlabel("Reconstructed route (m)", color="white", fontsize=11)
    ax.set_ylabel("Predicted distance (m)", color="white", fontsize=11)
    ax.set_title("Predicted vs reconstructed route — test waves", color="white",
                 fontsize=12, fontweight="bold", pad=8)
    ax.yaxis.set_tick_params(colors="white")
    ax.xaxis.set_tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.yaxis.grid(True, color="#2A2A3E")
    ax.xaxis.grid(True, color="#2A2A3E")
    ax.legend(fontsize=9, facecolor="#1A1A2E", edgecolor="#444", labelcolor="white")
    plt.tight_layout()
    return fig


def make_simulation_chart():
    """Stacked grouped bars: total distance km per policy (32 test days)."""
    policies   = ["A.\nRecorded", "B.\nRouting", "C.\nML balance", "D.\nRe-batch"]
    distances  = [8140.7,       6810.6,       6810.6,          4447.5]
    makespans  = [1148.9,       970.8,         551.2,           365.8]
    colors     = [C_GREY, C_CYAN, C_GREEN, C_GOLD]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor=MUTED_DARK)
    for ax in axes:
        ax.set_facecolor(MUTED_DARK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.grid(True, color="#2A2A3E", zorder=0)

    # Distance
    b1 = axes[0].bar(policies, distances, color=colors, zorder=3)
    for bar, v in zip(b1, distances):
        axes[0].text(bar.get_x()+bar.get_width()/2, v+80, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
    axes[0].set_ylabel("Total distance (km)", color=C_CYAN, fontsize=11)
    axes[0].set_title("Simulated total walking distance\n(32 test days)", color="white",
                      fontsize=12, fontweight="bold")
    axes[0].yaxis.set_tick_params(colors="white")
    axes[0].xaxis.set_tick_params(colors="white", labelsize=10)
    axes[0].set_ylim(0, 9800)

    # Makespan
    b2 = axes[1].bar(policies, makespans, color=colors, zorder=3)
    for bar, v in zip(b2, makespans):
        axes[1].text(bar.get_x()+bar.get_width()/2, v+10, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
    axes[1].set_ylabel("Mean makespan (min/day)", color=C_CYAN, fontsize=11)
    axes[1].set_title("Mean last-worker finish time\n(simulated)", color="white",
                      fontsize=12, fontweight="bold")
    axes[1].yaxis.set_tick_params(colors="white")
    axes[1].xaxis.set_tick_params(colors="white", labelsize=10)
    axes[1].set_ylim(0, 1400)

    # annotations
    axes[0].annotate("−16%", xy=(1, 6810.6), xytext=(1.0, 7400),
                     color=C_CYAN, fontsize=10, ha="center",
                     arrowprops=dict(arrowstyle="->", color=C_CYAN))
    axes[0].annotate("−45%", xy=(3, 4447.5), xytext=(3.0, 7400),
                     color=C_GOLD, fontsize=10, ha="center",
                     arrowprops=dict(arrowstyle="->", color=C_GOLD))

    plt.tight_layout()
    return fig


def make_downstream_diagram():
    """Simple flowchart-style diagram showing SHELF as hub."""
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=MUTED_DARK)
    ax.set_facecolor(MUTED_DARK)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Central box
    center_box = plt.Rectangle((3.5, 2.2), 3.0, 1.5, linewidth=2,
                                edgecolor=C_CYAN, facecolor="#0D0D20", zorder=2)
    ax.add_patch(center_box)
    ax.text(5.0, 3.1, "SHELF ML\nDistance Forecast", ha="center", va="center",
            color=C_CYAN, fontsize=13, fontweight="bold", zorder=3)

    # Downstream boxes
    downs = [
        (0.3, 4.5, "Order\nBatching", C_GREEN),
        (0.3, 1.0, "Picker\nRouting", C_GOLD),
        (8.2, 4.5, "Staff\nScheduling", C_RED),
        (8.2, 1.0, "Slotting\nOptimisation", RGBColor(0xCC, 0x66, 0xFF).__str__() if False else "#CC66FF"),
    ]
    for (bx, by, label, col) in downs:
        box = plt.Rectangle((bx, by), 1.7, 0.8, linewidth=1.5,
                             edgecolor=col, facecolor="#12122A", zorder=2)
        ax.add_patch(box)
        ax.text(bx+0.85, by+0.4, label, ha="center", va="center",
                color=col, fontsize=10, fontweight="bold", zorder=3)
        # Arrow from center to box
        cx, cy = 5.0, 2.95
        bxc, byc = bx+0.85, by+0.4
        ax.annotate("", xy=(bxc, byc), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="#555577",
                                   lw=1.5, connectionstyle="arc3,rad=0.1"))

    ax.text(5.0, 5.6, "\"One prediction powers the whole pipeline\"",
            ha="center", va="center", color=C_GOLD, fontsize=11,
            fontstyle="italic")
    plt.tight_layout()
    return fig


def make_vocab_diagram():
    """Visual ELI5 reference card for warehouse terms."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=MUTED_DARK)
    ax.set_facecolor(MUTED_DARK)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)
    ax.axis("off")

    terms = [
        ("PICK", "Collect one item\nfrom a shelf", C_CYAN, 0.6, 3.0),
        ("SKU", "Exact shoe type+size\ne.g. Nike Air Max, US 9", C_GREEN, 2.5, 3.0),
        ("WAVE", "Bundle of jobs\nreleased together", C_GOLD, 4.5, 3.0),
        ("PICK-PATH", "The route a picker\nwalks between shelves", C_RED, 6.5, 3.0),
        ("BATCHING", "Put nearby jobs\non one cart", RGBColor(0xAA,0x55,0xFF).__str__() if False else "#AA55FF", 8.5, 3.0),
        ("RELEASE-TIME", "When a job becomes\navailable (not finish)", MID_TXT.__str__() if False else "#AABBCC", 1.5, 0.8),
    ]

    for (term, desc, col, tx, ty) in terms:
        # pill
        pill = plt.Rectangle((tx-0.75, ty+0.1), 1.5, 0.55,
                             linewidth=2, edgecolor=col, facecolor="#0D0D20",
                             zorder=2, clip_on=False)
        ax.add_patch(pill)
        ax.text(tx, ty+0.38, term, ha="center", va="center",
                color=col, fontsize=10, fontweight="bold", zorder=3)
        ax.text(tx, ty-0.3, desc, ha="center", va="center",
                color="#E0E0E0", fontsize=8.5, zorder=3,
                bbox=dict(facecolor="#12122A", edgecolor="none", pad=3))

    ax.text(5.5, 4.65, "Warehouse Vocabulary — ELI5 Primer",
            ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.text(5.5, 4.2, "These 6 concepts are all you need to follow this talk",
            ha="center", va="center", color=MID_TXT.__str__() if False else "#AABBCC",
            fontsize=11, fontstyle="italic")
    plt.tight_layout()
    return fig


# ─── PPTX builder ────────────────────────────────────────────────────────────

def build_pptx():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H

    print("Generating figures...")
    fig_mae   = make_regression_mae_chart()
    fig_scat  = make_scatter_chart()
    fig_sim   = make_simulation_chart()
    fig_down  = make_downstream_diagram()
    fig_vocab = make_vocab_diagram()

    # Also load existing figures
    reg_mae_path = os.path.join(FIGURES, "regression_mae.png")
    sim_path     = os.path.join(FIGURES, "simulation.png")
    fair_path    = os.path.join(FIGURES, "fairness.png")

    print("Building slides...")

    # ── SLIDE 0: Title ───────────────────────────────────────────────────────
    slide = add_slide(prs)
    # Giant hook title
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, fill_color=RGBColor(0x0A, 0x0A, 0x1E))
    # Accent stripe
    add_rect(slide, 0, Inches(3.65), SLIDE_W, Inches(0.05), fill_color=ACCENT1)

    txbox(slide, Inches(0.8), Inches(1.0), Inches(11.7), Inches(1.1),
          text="Walking is the hidden cost of every order.",
          fontsize=38, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txbox(slide, Inches(0.8), Inches(2.2), Inches(11.7), Inches(0.8),
          text="SHELF forecasts it before anyone knows where the items are.",
          fontsize=22, bold=False, color=ACCENT1, align=PP_ALIGN.CENTER)
    txbox(slide, Inches(0.8), Inches(3.1), Inches(11.7), Inches(0.5),
          text="That one prediction quietly powers batching, routing, and staffing.",
          fontsize=16, bold=False, color=MID_TXT, align=PP_ALIGN.CENTER)

    # Subtitle area
    txbox(slide, Inches(0.8), Inches(3.9), Inches(11.7), Inches(0.5),
          text="SHELF-ML   ·   Pick-Distance Forecasting for Warehouse Optimisation",
          fontsize=18, bold=True, color=ACCENT1, align=PP_ALIGN.CENTER)
    txbox(slide, Inches(0.8), Inches(4.5), Inches(11.7), Inches(0.4),
          text="ECE1513 Final Project   ·   3.5-minute talk",
          fontsize=14, color=MID_TXT, align=PP_ALIGN.CENTER)

    add_tag(slide, "[CORE]", left=Inches(12.1), top=Inches(0.1))

    # ── SLIDE 1: Vocabulary flash ─────────────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "The Walk Behind an Order", "Vocabulary primer — ELI5", tag="[CORE]")

    stream = fig_to_stream(fig_vocab)
    slide.shapes.add_picture(stream, Inches(0.3), Inches(1.15), Inches(12.7), Inches(5.6))

    # Closing hook hint
    txbox(slide, Inches(0.4), Inches(6.95), Inches(12.5), Inches(0.4),
          text="Like two treasure hunts with 4 clues — item count alone can't show which trip is longer.",
          fontsize=11, italic=True, color=MID_TXT, align=PP_ALIGN.CENTER)

    # ── SLIDE 2: Data / Hindrance ────────────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "What the Records Can Tell Us", "Situation → Hindrance", tag="[CORE]")

    # Data flow visual: 4 boxes linked
    boxes = [
        (Inches(0.4),  Inches(2.4), "Customer\nOrder", C_CYAN),
        (Inches(3.3),  Inches(2.4), "Planned\nShelves", C_GREEN),
        (Inches(6.2),  Inches(2.4), "Warehouse\nMap", C_GOLD),
        (Inches(9.1),  Inches(2.4), "Reconstructed\nRoute ✓", ACCENT1),
    ]
    for (bx, by, label, col) in boxes:
        add_rect(slide, bx, by, Inches(2.6), Inches(1.0),
                 fill_color=RGBColor(0x0D,0x0D,0x25), line_color=col)
        txbox(slide, bx+Inches(0.05), by+Inches(0.1), Inches(2.5), Inches(0.8),
              text=label, fontsize=14, bold=True, color=col, align=PP_ALIGN.CENTER)

    # arrows between boxes
    for i in range(3):
        x_start = Inches(0.4) + i * Inches(2.9) + Inches(2.6)
        y_mid   = Inches(2.9)
        # simple arrow using connector
        conn = slide.shapes.add_connector(1, x_start, y_mid, x_start + Inches(0.3), y_mid)
        conn.line.color.rgb = MID_TXT
        conn.line.width = Pt(2)

    # Stats cards
    stats = [
        ("32,634", "customer orders"),
        ("122,370", "order lines"),
        ("215,192", "planned-pick rows"),
        ("7,680",  "usable waves"),
    ]
    for i, (num, lbl) in enumerate(stats):
        bx = Inches(0.4) + i * Inches(3.2)
        add_rect(slide, bx, Inches(3.9), Inches(2.9), Inches(0.9),
                 fill_color=RGBColor(0x0D,0x14,0x2A))
        txbox(slide, bx+Inches(0.1), Inches(3.95), Inches(2.7), Inches(0.45),
              text=num, fontsize=22, bold=True, color=ACCENT1, align=PP_ALIGN.CENTER)
        txbox(slide, bx+Inches(0.1), Inches(4.4), Inches(2.7), Inches(0.3),
              text=lbl, fontsize=11, color=MID_TXT, align=PP_ALIGN.CENTER)

    # Hindrance callout
    add_rect(slide, Inches(0.4), Inches(5.1), Inches(12.5), Inches(0.75),
             fill_color=RGBColor(0x2A,0x10,0x10))
    txbox(slide, Inches(0.5), Inches(5.18), Inches(12.3), Inches(0.6),
          text="⚠  No finish times. No promised deadlines. Plans ≠ what was collected.  →  Actual lateness is unobservable.",
          fontsize=13, bold=True, color=ACCENT2, align=PP_ALIGN.LEFT)

    # Train/val/test split
    txbox(slide, Inches(0.4), Inches(6.0), Inches(12.5), Inches(0.35),
          text="Chronological split  |  Train: 4,558 waves  ·  Val: 1,521  ·  Test: 1,601  (held-out later dates)",
          fontsize=12, color=MID_TXT, align=PP_ALIGN.CENTER)

    # ── SLIDE 3: Actions / Model ladder ──────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "Teach, Improve, Choose", "Actions — model progression", tag="[CORE]")

    # Ladder visual
    ladder = [
        ("Count rule\n(n_lines)", "MAE 737 m", C_GREY,  Inches(0.5),  Inches(1.3)),
        ("+ Order mix\n(Linear Reg.)", "MAE 631 m  ↓14%", C_CYAN,  Inches(3.3),  Inches(1.3)),
        ("+ Shelf history\n(Linear)", "MAE 554 m  ↓11%", C_GREEN, Inches(6.1),  Inches(1.3)),
        ("Gradient Boosting\n★ Selected", "MAE 527 m  ↓5%", C_GOLD,  Inches(8.9),  Inches(1.3)),
    ]
    for i, (lbl, metric, col, bx, by) in enumerate(ladder):
        bw, bh = Inches(2.5), Inches(1.3)
        add_rect(slide, bx, by, bw, bh, fill_color=RGBColor(0x0D,0x14,0x2A), line_color=col)
        txbox(slide, bx+Inches(0.05), by+Inches(0.1), bw-Inches(0.1), Inches(0.7),
              text=lbl, fontsize=12, bold=True, color=col, align=PP_ALIGN.CENTER)
        txbox(slide, bx+Inches(0.05), by+Inches(0.75), bw-Inches(0.1), Inches(0.4),
              text=metric, fontsize=11, color=WHITE, align=PP_ALIGN.CENTER)
        if i < 3:
            conn = slide.shapes.add_connector(1,
                bx + bw, by + bh/2,
                bx + bw + Inches(0.3), by + bh/2)
            conn.line.color.rgb = MID_TXT
            conn.line.width = Pt(2)

    # Side-by-side alternates
    txbox(slide, Inches(0.4), Inches(2.9), Inches(12.5), Inches(0.35),
          text="Alternatives with same shelf-history features (B):",
          fontsize=13, bold=True, color=MID_TXT)
    alts = [
        ("Random Forest", "MAE 534 m", C_CYAN),
        ("Neural Net (MLP)", "MAE 557 m", C_CYAN),
        ("Linear + history", "MAE 554 m", C_CYAN),
        ("Grad. Boosting ★", "MAE 527 m (val 523)", C_GOLD),
    ]
    for i, (name, mae, col) in enumerate(alts):
        bx = Inches(0.4) + i * Inches(3.2)
        add_rect(slide, bx, Inches(3.3), Inches(2.95), Inches(0.75),
                 fill_color=RGBColor(0x0D,0x14,0x2A), line_color=col)
        txbox(slide, bx+Inches(0.08), Inches(3.38), Inches(2.8), Inches(0.3),
              text=name, fontsize=12, bold=True, color=col, align=PP_ALIGN.CENTER)
        txbox(slide, bx+Inches(0.08), Inches(3.7), Inches(2.8), Inches(0.28),
              text=mae, fontsize=11, color=WHITE, align=PP_ALIGN.CENTER)

    # Explanation of boosting
    txbox(slide, Inches(0.4), Inches(4.3), Inches(12.5), Inches(0.4),
          text="Gradient boosting = trees that correct earlier misses.  Selected by validation MAE — test set never touched during selection.",
          fontsize=12, italic=True, color=MID_TXT)

    # Feature sets
    txbox(slide, Inches(0.4), Inches(4.85), Inches(5.8), Inches(0.3),
          text="Feature set A: order composition (lines, SKUs, quantities)",
          fontsize=11, color=MID_TXT)
    txbox(slide, Inches(0.4), Inches(5.2), Inches(5.8), Inches(0.3),
          text="Feature set B: + modal shelf history from prior days (no leakage)",
          fontsize=11, color=MID_TXT)

    # Beyond-course tag
    add_rect(slide, Inches(6.5), Inches(4.7), Inches(6.5), Inches(0.6),
             fill_color=RGBColor(0x20,0x14,0x00))
    txbox(slide, Inches(6.6), Inches(4.78), Inches(6.3), Inches(0.45),
          text="★  Gradient boosting = beyond-course refinement (ECE1513 covers linear models + neural nets)",
          fontsize=11, bold=True, color=GOLD)

    # ── SLIDE 4: Results — model performance ─────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "How Close Were the Guesses?", "Results — prediction quality", tag="[CORE]")

    # Left: MAE bar chart
    stream_mae = fig_to_stream(fig_mae)
    slide.shapes.add_picture(stream_mae, Inches(0.2), Inches(1.1),
                             Inches(6.3), Inches(4.3))

    # Right: Scatter
    stream_scat = fig_to_stream(fig_scat)
    slide.shapes.add_picture(stream_scat, Inches(6.7), Inches(1.1),
                             Inches(6.3), Inches(4.3))

    # Key stats strip
    stats = [
        ("527 m", "Boosting test MAE", GOLD),
        ("R² = 0.787", "Test R-squared", ACCENT1),
        ("−29%", "vs. count rule", ACCENT3),
        ("0.85 AP", "Long-wave detector", MID_TXT),
    ]
    for i, (num, lbl, col) in enumerate(stats):
        bx = Inches(0.4) + i * Inches(3.2)
        add_rect(slide, bx, Inches(5.6), Inches(2.9), Inches(0.75),
                 fill_color=RGBColor(0x0D,0x14,0x2A))
        txbox(slide, bx+Inches(0.05), Inches(5.65), Inches(2.8), Inches(0.4),
              text=num, fontsize=18, bold=True, color=col, align=PP_ALIGN.CENTER)
        txbox(slide, bx+Inches(0.05), Inches(6.05), Inches(2.8), Inches(0.25),
              text=lbl, fontsize=10, color=MID_TXT, align=PP_ALIGN.CENTER)

    txbox(slide, Inches(0.3), Inches(6.5), Inches(12.7), Inches(0.3),
          text="527 m = average gap between prediction and reconstructed planned route — not trip length saved.",
          fontsize=10, italic=True, color=MID_TXT, align=PP_ALIGN.CENTER)

    # ── SLIDE 5: Results — simulation ────────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "Try Better Plans", "Results / Extensions — simulation replay", tag="[CORE]")

    stream_sim = fig_to_stream(fig_sim)
    slide.shapes.add_picture(stream_sim, Inches(0.2), Inches(1.1),
                             Inches(12.9), Inches(4.4))

    # Annotation strip
    ann = [
        ("Policy A", "Original inferred order", C_GREY),
        ("Policy B", "Reorder stops → −16% distance", C_CYAN),
        ("Policy C", "ML workload balance → −52% makespan", C_GREEN),
        ("Policy D", "Re-batch nearby stops → −45% distance (hindsight)", C_GOLD),
    ]
    for i, (pol, desc, col) in enumerate(ann):
        bx = Inches(0.3) + i * Inches(3.25)
        txbox(slide, bx, Inches(5.7), Inches(3.1), Inches(0.3),
              text=pol, fontsize=11, bold=True, color=col)
        txbox(slide, bx, Inches(6.0), Inches(3.1), Inches(0.4),
              text=desc, fontsize=10, color=MID_TXT)

    add_rect(slide, Inches(0.3), Inches(6.6), Inches(12.7), Inches(0.6),
             fill_color=RGBColor(0x14,0x14,0x08))
    txbox(slide, Inches(0.4), Inches(6.65), Inches(12.5), Inches(0.5),
          text="⚠  These are simulations over planned stops, not warehouse measurements. Policy D uses hindsight shelf locations — not an early forecast.",
          fontsize=11, bold=True, color=GOLD)

    # ── SLIDE 6: Extensions / Downstream ─────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "One Prediction Powers the Pipeline",
               "Extensions — downstream value & why distance is foundational", tag="[CORE]")

    stream_down = fig_to_stream(fig_down)
    slide.shapes.add_picture(stream_down, Inches(0.2), Inches(1.1),
                             Inches(7.8), Inches(5.4))

    # Right: 3 pillars
    pillars = [
        ("📦 Order Batching", "Group nearby waves on one cart — SHELF distance scores sort proximity without a map lookup.", C_GREEN),
        ("🗺  Picker Routing", "Score route difficulty before shelves are locked → plan staffing per-wave.", C_GOLD),
        ("👥 Staff Scheduling", "Forecast load per wave → equitable assignment, fewer overtime surprises.", C_RED),
    ]
    for i, (title, body, col) in enumerate(pillars):
        by = Inches(1.3) + i * Inches(1.8)
        add_rect(slide, Inches(8.2), by, Inches(4.9), Inches(1.5),
                 fill_color=RGBColor(0x0D,0x14,0x2A), line_color=col)
        txbox(slide, Inches(8.3), by+Inches(0.08), Inches(4.7), Inches(0.45),
              text=title, fontsize=14, bold=True, color=col)
        txbox(slide, Inches(8.3), by+Inches(0.5), Inches(4.7), Inches(0.85),
              text=body, fontsize=11, color=LIGHT_TXT)

    # ── SLIDE 7: Lessons / Honesty ───────────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "What We Learned — and What We Don't Claim",
               "Extensions · Lessons · Honesty", tag="[CORE]")

    # Three columns
    cols_data = [
        ("✅ What SHELF does", C_GREEN, [
            "Estimates planned walking distance before routes are fixed",
            "Flags likely long waves (proxy, not deadline)",
            "Improves simulated throughput when used for assignment",
        ]),
        ("🔄 Next steps needed", GOLD, [
            "Actual finish times + promised deadlines",
            "Scan-verified quantities retrieved",
            "Live assigned shelf locations",
            "Direct route calculation as the baseline",
        ]),
        ("❌ What SHELF does NOT claim", ACCENT2, [
            "On-time delivery prediction",
            "Verified picking error reduction",
            "Revenue or payroll savings",
            "Live measurement — simulations only",
        ]),
    ]
    for i, (heading, col, items) in enumerate(cols_data):
        bx = Inches(0.3) + i * Inches(4.3)
        add_rect(slide, bx, Inches(1.2), Inches(4.1), Inches(4.8),
                 fill_color=RGBColor(0x0D,0x14,0x2A), line_color=col)
        txbox(slide, bx+Inches(0.1), Inches(1.28), Inches(3.9), Inches(0.45),
              text=heading, fontsize=14, bold=True, color=col)
        add_rect(slide, bx, Inches(1.73), Inches(4.1), Inches(0.03), fill_color=col)
        for j, item in enumerate(items):
            txbox(slide, bx+Inches(0.1), Inches(1.85)+j*Inches(0.9),
                  Inches(3.9), Inches(0.8),
                  text=f"• {item}", fontsize=11, color=LIGHT_TXT)

    # Closing hook
    add_rect(slide, Inches(0.3), Inches(6.3), Inches(12.7), Inches(0.75),
             fill_color=RGBColor(0x0D,0x0D,0x20))
    txbox(slide, Inches(0.4), Inches(6.38), Inches(12.5), Inches(0.6),
          text="Walking is hidden — but measure it before optimizing. 🏁",
          fontsize=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════════════════════════════════════════
    # OPTIONAL SLIDES
    # ═══════════════════════════════════════════════════════════════════════════

    # ── SLIDE 8: [OPTIONAL] Revenue math ─────────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "What Might the Distance Saving Be Worth?",
               "Illustrative labor-time equivalent — every assumption stated", tag="[OPTIONAL]")

    add_rect(slide, Inches(0.3), Inches(1.2), Inches(12.7), Inches(0.45),
             fill_color=RGBColor(0x2A,0x14,0x00))
    txbox(slide, Inches(0.4), Inches(1.25), Inches(12.5), Inches(0.35),
          text="⚠  This is NOT revenue or payroll savings — it is a labor-TIME equivalent under stated assumptions. No wage data in dataset.",
          fontsize=12, bold=True, color=GOLD)

    # Assumptions table
    assumptions = [
        ("Observed route saving (Policy B, 32 test days)", "1,330 km   (8,141 → 6,811 km)", "simulation_summary.csv"),
        ("Linked test orders", "4,955 orders", "labor_replay.csv"),
        ("Per-order distance saving", "268 m/order", "1,330,140 ÷ 4,955"),
        ("Scenario volume (project-specified)", "100 orders/day × 30 days = 3,000/month", "Project prompt"),
        ("Walking speed (project assumption)", "1.2 m/s", "config.py"),
        ("Monthly walking time saved", "268 × 3,000 ÷ 1.2 ÷ 3,600 = 186 worker-hours", "calculated"),
        ("Illustrative wage (scenario input)", "CAD $25/hr", "not in dataset"),
    ]
    for i, (desc, val, src) in enumerate(assumptions):
        by = Inches(1.85) + i * Inches(0.52)
        bg = RGBColor(0x0D,0x14,0x2A) if i % 2 == 0 else RGBColor(0x10,0x18,0x32)
        add_rect(slide, Inches(0.3), by, Inches(12.7), Inches(0.5), fill_color=bg)
        txbox(slide, Inches(0.4), by+Inches(0.06), Inches(6.0), Inches(0.38),
              text=desc, fontsize=10, color=MID_TXT)
        txbox(slide, Inches(6.5), by+Inches(0.06), Inches(4.0), Inches(0.38),
              text=val, fontsize=10, bold=True, color=WHITE)
        txbox(slide, Inches(10.6), by+Inches(0.06), Inches(2.4), Inches(0.38),
              text=src, fontsize=9, italic=True, color=MID_TXT)

    # Summary row
    add_rect(slide, Inches(0.3), Inches(5.65), Inches(12.7), Inches(0.5),
             fill_color=RGBColor(0x0A,0x1A,0x0A))
    money_text = "Monthly ~$4,660  ·  Quarterly ~$13,980  ·  Annual ~$55,920   (at $25/hr)"
    txbox(slide, Inches(0.4), Inches(5.72), Inches(12.5), Inches(0.4),
          text=money_text, fontsize=14, bold=True, color=ACCENT3, align=PP_ALIGN.CENTER)

    txbox(slide, Inches(0.3), Inches(6.3), Inches(12.7), Inches(0.5),
          text="Attribution: saving is from the routing heuristic (Policy B), not the ML predictor alone. At $20/hr: $3,728/month; at $30/hr: $5,593/month.",
          fontsize=10, italic=True, color=MID_TXT, align=PP_ALIGN.CENTER)

    # ── SLIDE 9: [OPTIONAL] Direct lookup vs ML ───────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "When Does ML Add Value Over a Map Lookup?",
               "Operational context — honest limits", tag="[OPTIONAL]")

    # Two boxes
    for i, (title, body, col) in enumerate([
        ("Map route known", "Exact assigned pick-face location available\n→ Calculate route directly from warehouse map\n→ No ML needed: deterministic and cheaper\n\nWMS systems often know this at order release.", C_GREEN),
        ("Locations uncertain", "Pick-face not yet assigned (wave not yet slotted)\n→ ML forecasts expected distance from prior SKU history\n→ Useful for early batching, staffing, wave sizing\n\nSHELF targets this earlier planning window.", C_GOLD),
    ]):
        bx = Inches(0.5) + i * Inches(6.4)
        add_rect(slide, bx, Inches(1.5), Inches(5.9), Inches(4.5),
                 fill_color=RGBColor(0x0D,0x14,0x2A), line_color=col)
        txbox(slide, bx+Inches(0.1), Inches(1.6), Inches(5.7), Inches(0.5),
              text=title, fontsize=16, bold=True, color=col)
        txbox(slide, bx+Inches(0.1), Inches(2.2), Inches(5.7), Inches(3.5),
              text=body, fontsize=12, color=LIGHT_TXT)

    txbox(slide, Inches(0.4), Inches(6.3), Inches(12.5), Inches(0.6),
          text="The dataset shows locations in historical pick plans — it doesn't prove a modern WMS lacks this knowledge at assignment time.",
          fontsize=12, italic=True, color=MID_TXT, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════════════════════════════════════════
    # BACKUP SLIDES
    # ═══════════════════════════════════════════════════════════════════════════

    # ── SLIDE 10: [BACKUP] Data engineering ──────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "Data Engineering & Leakage Control",
               "Q&A depth — backup slide", tag="[BACKUP]")

    items = [
        ("Shoe size bug", "Sizes recorded ×10 (e.g. 85 → US 8.5) — corrected in preprocessing.", ACCENT2),
        ("Corridor graph", "Built from Support_Points_Navigation.csv; shelf height ignored; ~89% rows mapped.", MID_TXT),
        ("Wave retention", "Kept only waves with ≥95% of stops located in the graph.", MID_TXT),
        ("Leakage control", "Historical SKU modal shelf = strictly prior calendar days; never same or future day.", ACCENT3),
        ("Chronological split", "Train 4,558 / Val 1,521 / Test 1,601 — by date, not random shuffle.", ACCENT1),
        ("Regression target", "Reconstructed planned route distance (metres) — not actual tracked walking.", GOLD),
        ("Delay proxy", "Est. minutes = route ÷ 1.2 m/s + planned_units × 10 s. 'Long' = above 75th pctile.", MID_TXT),
        ("Short-pick flag", "quantityToPick vs order lines discrepancy — plan disagreement, not picker error.", MID_TXT),
    ]
    for i, (name, detail, col) in enumerate(items):
        by = Inches(1.3) + i * Inches(0.68)
        add_rect(slide, Inches(0.3), by, Inches(12.7), Inches(0.62),
                 fill_color=RGBColor(0x0D,0x14,0x2A) if i%2==0 else RGBColor(0x10,0x18,0x30))
        txbox(slide, Inches(0.4), by+Inches(0.07), Inches(2.8), Inches(0.46),
              text=name, fontsize=12, bold=True, color=col)
        txbox(slide, Inches(3.3), by+Inches(0.07), Inches(9.6), Inches(0.46),
              text=detail, fontsize=11, color=LIGHT_TXT)

    # ── SLIDE 11: [BACKUP] Error metrics deep ────────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "Error Metrics & Model-Selection Protocol",
               "Q&A depth — backup slide", tag="[BACKUP]")

    metrics_data = [
        ("Metric", "Value", "Interpretation", WHITE),
        ("Test MAE (Gradient Boosting)", "527 m", "Mean absolute prediction error on 1,601 test waves", MID_TXT),
        ("Test R²", "0.787", "Fraction of variance explained vs. constant-mean baseline", MID_TXT),
        ("Validation MAE (selected model)", "523 m", "Used for model selection — test never seen during this", ACCENT1),
        ("Count rule test MAE", "737 m", "Naive baseline: predict from n_lines only", MID_TXT),
        ("Bootstrap gain vs count rule", "210 m (95% CI: 184–234 m)", "Paired bootstrap, 1,000 iterations", ACCENT3),
        ("Random forest test MAE", "534 m", "Similar performance; boosting wins by 7 m on test", MID_TXT),
        ("Neural net test MAE", "557 m", "5-seed average; slightly worse; higher variance", MID_TXT),
        ("Long-wave AP (logistic reg.)", "0.85 vs 0.64 count rule", "Average precision; 30.9% prevalence on test", GOLD),
    ]
    for i, row in enumerate(metrics_data):
        by = Inches(1.3) + i * Inches(0.65)
        is_hdr = i == 0
        bg = RGBColor(0x0D,0x20,0x40) if is_hdr else (
             RGBColor(0x0D,0x14,0x2A) if i%2==1 else RGBColor(0x10,0x18,0x30))
        add_rect(slide, Inches(0.3), by, Inches(12.7), Inches(0.6), fill_color=bg)
        for j, (cell, w) in enumerate(zip(row[:3], [4.0, 2.5, 6.0])):
            bx = Inches(0.4) + sum([4.0, 2.5, 6.0][:j]) / 1.0 * Inches(0.0)
            offsets = [Inches(0.4), Inches(4.5), Inches(7.1)]
            txbox(slide, offsets[j], by+Inches(0.08), Inches(w), Inches(0.44),
                  text=cell, fontsize=11, bold=is_hdr,
                  color=row[3] if not is_hdr else ACCENT1)

    # ── SLIDE 12: [BACKUP] Simulation assumptions ─────────────────────────────
    slide = add_slide(prs)
    header_bar(slide, "Simulation Assumptions & Fairness",
               "Q&A depth — backup slide", tag="[BACKUP]")

    sim_items = [
        ("Walking speed", "1.2 m/s — project assumption, not measured", GOLD),
        ("Handling time", "10 s per planned unit — project assumption", GOLD),
        ("Route model", "Depot-to-depot; no congestion; planned stops only", MID_TXT),
        ("Original order", "First appearance of shelf in the file — inferred, not GPS-tracked", ACCENT2),
        ("Policy C vs C'", "ML assignment vs hindsight-balanced; ML ≈ hindsight in throughput", ACCENT1),
        ("Policy D", "Uses hindsight shelf locations — not an early-forecast capability", ACCENT2),
        ("Fairness baseline", "Gini 0.525 across 13 operators; only 7 have ≥30 waves for analysis", MID_TXT),
        ("No hours-worked data", "Cannot compute actual picker productivity; fairness is planned-work only", ACCENT2),
    ]
    for i, (name, detail, col) in enumerate(sim_items):
        by = Inches(1.3) + i * Inches(0.68)
        add_rect(slide, Inches(0.3), by, Inches(12.7), Inches(0.62),
                 fill_color=RGBColor(0x0D,0x14,0x2A) if i%2==0 else RGBColor(0x10,0x18,0x30))
        txbox(slide, Inches(0.4), by+Inches(0.07), Inches(2.8), Inches(0.46),
              text=name, fontsize=12, bold=True, color=col)
        txbox(slide, Inches(3.3), by+Inches(0.07), Inches(9.6), Inches(0.46),
              text=detail, fontsize=11, color=LIGHT_TXT)

    # ─── Save ────────────────────────────────────────────────────────────────
    prs.save(OUT_PPTX)
    plt.close("all")
    print(f"\n✅  Saved: {OUT_PPTX}")
    print(f"   Total slides: {len(prs.slides)}")
    print("   CORE: slides 1–8 (title + 6 core + honesty)")
    print("   OPTIONAL: slides 9–10")
    print("   BACKUP: slides 11–13")


if __name__ == "__main__":
    build_pptx()
