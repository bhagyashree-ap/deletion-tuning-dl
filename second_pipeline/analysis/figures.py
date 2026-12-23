"""Figures F1-F6 and F6b (docs/plan.md, "Report"; the report prints F2, F3's strip, F4 and F6b), drawn from the
pulled results; each skips without its inputs.

- F1 reproduction and baselines: macro accuracy with 95% bootstrap intervals (paired, questions resampled within
  categories) for the rules (chance and longest option, scored with the authors' correctness rule), the base model
  (plain, with BOS, under summed PMI), the released masks, our DT runs and the FFT runs; the paper's Table 5 values
  as markers.
- F2 per-category gain over the base model against the longest-option rule's accuracy, with Spearman's rho; in the
  categories with repeated test questions (health and law), also the gain without them (hollow, exploratory).
- F3 P4 on the authors' 14 x 14 transfer run, as ``report_numbers.p4`` computes it: per evaluated category the own
  mask minus the mean of the other 13 masks, and overall, with all questions and without the repeated ones; alone as
  a compact strip (``F3_own_minus_others``) and next to the transfer matrix (``F3_transfer_matrix``: accuracy minus
  the evaluated category's mean over masks).
- F4 how many of the 14 released masks delete each weight (log scale), against the pre-registered null (independent
  masks at per-layer rates) and, once a DT run with regenerable initial logits is pulled, the exploratory
  shared-start null (``forensics.shared_start_null``); our dt-n0d0 masks too once pulled.
- F5 noise tests, one figure per GPU type with runs (``F5_noise`` A100, ``F5_noise_t4`` Kaggle T4): the overlap of
  final deletions outside the Wanda sets (same / different category x same noise, another noise seed, and the
  released masks from another draw, exploratory) and the final sparsity of each initialisation variant against P5's
  predicted ranges.
- F6 dt-n0d0 over training: sparsity (history.jsonl, and the saved hard masks at steps 0, 100-300 and 400) and macro
  accuracy at steps 0 (base), 100-300 (e-dt-steps) and 400; F6b (``F6_learning_curve``) is the accuracy panel alone,
  at F4's height to sit beside it.

Style: categorical slots in a fixed order, one colour per entity in every figure (base blue,
released masks orange, our DT aqua, FFT yellow, rules gray); hairline axes and grids; reference lines and null models
in the inks (dashed or dotted), named; values printed at bar tips; text in ink colours only; legends with short labels
inside an empty plot region or in a band under the plot (the report's captions carry the detail); what docs/plan.md
did not pre-register is labelled exploratory. Sizes: each figure is drawn at a fraction of the report's text width (A4,
1.8 cm margins: text width 6.85 in): F1, F2, F3's strip and F6 at 0.48 of it (3.29 in; the report prints F2 and
F3's strip at 0.49, 2% larger), F4 at 0.55 (3.77 in) with F6b beside it at 0.43 (2.95 in), F5 and F3's matrix at
the full width, and saved at exactly that size
(constrained layout, nothing outside the figure; ``save`` warns otherwise), so a font size here is its printed size:
every text 7 pt or more (``MIN_TEXT``), axis labels and tick labels 8 pt; log axes have plain tick labels (0.1, 1,
10; 1k, 1M). A figure with one panel has no title (the caption names it); the panels of a figure with several have a
letter and a short title. Each figure is saved as vector PDF and 200-dpi PNG in ``figures/`` (``--out``), with the
plotted numbers as ``<out>/data/F<k>_*.csv``.

    python -m analysis.figures [--only F1,F4] [--root RUNS] [--masks DIR] [--out figures] [--n_boot 10000]
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.transforms import Bbox

from analysis import (
    FIGURES_DIR,
    forensics,
    plan,
    questions,
    records,
    report_numbers,
    results,
    runs_root,
    shortcut,
    stats,
)
from dmask import paths

# Palette: the light-mode reference palette of Claude Code's data-visualisation guide, checked with the guide's
# palette validator: slots 1-4 as adjacent pairs (worst CVD dE 11.8), slots 2-3 all pairs, slots 7 and 5 (the P5
# bands). Orange, aqua, yellow and pink are below 3:1 contrast on white, so every mark in them sits in a named row or
# carries a visible label.
INK, INK2, GRID, AXIS, RULE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR = {"rule": RULE, "base": SLOTS[0], "authors": SLOTS[1], "dt": SLOTS[2], "fft": SLOTS[3]}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                                                         "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#ec4647"])

# Sizes drawn for the report (report/sections/results.tex), inches: A4 with 1.8 cm margins leaves 6.85 in (493 pt).
TEXT_WIDTH = 6.85  # F5 and F3's matrix
HALF_WIDTH = 0.48 * TEXT_WIDTH  # 3.29 in: F1, F2, F3's strip and F6 (the report prints F2 and F3's strip at 0.49)
F4_WIDTH = 0.55 * TEXT_WIDTH  # 3.77 in: F4, the left panel of the report's Figure 2
F6B_WIDTH = 0.43 * TEXT_WIDTH  # 2.95 in: F6b, the right panel of Figure 2
F4_HEIGHT = 2.7  # F4 and F6b, side by side
HALF_HEIGHT = 2.75  # F2 and F3's strip, which sit side by side
MIN_TEXT = 7.0  # points: the smallest text in any figure at its printed size (axis labels and ticks: 8)

PAPER = plan.PAPER_TABLE5

STYLE = {
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "standard", "pdf.fonttype": 42, "lines.linewidth": 1.5, "text.color": INK,
    "axes.titlelocation": "left", "hatch.linewidth": 0.6, "legend.handlelength": 1.4,
}
INSIDE_LEGEND = {"frameon": True, "facecolor": "white", "edgecolor": "none", "framealpha": 1.0, "borderpad": 0.3,
                 "borderaxespad": 0.3, "labelspacing": 0.35, "handletextpad": 0.5}  # a legend over the plot


def minus(text: str) -> str:
    """Return a number's text with a true minus sign (U+2212) in place of the hyphen."""
    return text.replace("-", "\u2212")


def plain_log_label(value: float) -> str:
    """Return a log axis's tick label without exponents: 0.1, 1, 10, 100, 1k, 10k, 100k, 1M, 10M."""
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if value >= size:
            return f"{value / size:g}{suffix}"
    return f"{value:g}"


def plain_log_axis(axis, low: float, high: float) -> None:
    """Put a log axis's major ticks at the powers of ten from ``low`` to ``high`` with plain labels
    (``plain_log_label``); minor ticks stay unlabelled."""
    exponents = range(int(np.ceil(np.log10(low) - 1e-9)), int(np.floor(np.log10(high) + 1e-9)) + 1)
    axis.set_major_locator(FixedLocator([10.0 ** e for e in exponents]))
    axis.set_major_formatter(FuncFormatter(lambda value, _: plain_log_label(value)))
    axis.set_minor_formatter(NullFormatter())


def drawn_texts(fig) -> list[Text]:
    """Return the figure's visible, non-empty texts: titles, axis and tick labels, annotations, legend entries."""
    return [text for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def check_text(fig) -> list[str]:
    """Return what would print badly, after laying the figure out: text under ``MIN_TEXT`` points, mathtext (its
    exponents print smaller) and any axes or legend reaching outside the figure (the figure is saved at its size)."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    texts = drawn_texts(fig)
    problems = [f"{text.get_fontsize():g} pt text {text.get_text()!r}" for text in texts
                if text.get_fontsize() < MIN_TEXT - 1e-9]
    problems += [f"mathtext {text.get_text()!r}" for text in texts if "$" in text.get_text()]
    frame = fig.bbox.padded(1)  # a pixel for rounding
    boxes = [(ax.get_title(loc="left") or ax.get_xlabel() or "axes", ax.get_tightbbox(renderer)) for ax in fig.axes]
    boxes += [("legend", legend.get_window_extent(renderer)) for legend in fig.legends]
    problems += [f"{what} reaches outside the figure" for what, box in boxes if box is not None and not (
        frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1)]
    return problems


def save(fig, name: str, out: Path) -> list[Path]:
    """Save a figure at its drawn size as ``<out>/<name>.pdf`` (vector, no timestamp) and
    ``.png`` (200 dpi); close it. Prints what ``check_text`` finds (of the committed figures, only
    F3_transfer_matrix, which the report does not print: its panel b reaches outside the figure)."""
    for problem in check_text(fig):
        print(f"{name}: {problem}")
    out.mkdir(parents=True, exist_ok=True)
    written = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(written[0], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(written[1])
    plt.close(fig)
    return written


def save_data(table: pd.DataFrame, name: str, out: Path) -> Path:
    """Write the numbers a figure plots as ``<out>/data/<name>.csv`` (the figure's table view)."""
    (out / "data").mkdir(parents=True, exist_ok=True)
    path = out / "data" / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    return path


def freeze_layout(fig) -> None:
    """Lay the figure out now (constrained layout) and keep that layout, so that what is placed in display space
    afterwards (``place_labels``) stays where it was put."""
    fig.draw_without_rendering()
    fig.set_layout_engine("none")


HEADROOM_STEP = 0.2  # ``make_room``'s step: decades on a log y axis, a fraction of the range on a linear one


def legend_clear(ax, legend, pad: float = 2.0) -> bool:
    """Return whether a legend inside ``ax`` keeps ``pad`` points clear of the axes' bars and other patches, its
    points (scatter markers, ``DOT_RADIUS`` around each), the vertices and segment midpoints of its lines, and its
    texts (display space, as laid out now)."""
    renderer = ax.figure.canvas.get_renderer()
    pt = ax.figure.dpi / 72
    box = legend.get_window_extent(renderer).padded(pad * pt)
    covered = [patch.get_window_extent(renderer) for patch in ax.patches]
    covered += [text.get_window_extent(renderer) for text in ax.texts]
    for line in ax.lines:
        xy = line.get_xydata()
        if line.get_transform() == ax.transData and len(xy):
            xy = np.vstack([xy, (xy[1:] + xy[:-1]) / 2])
            if _inside(box, ax.transData.transform(xy)).any():
                return False
    for points in ax.collections:
        xy = np.asarray(points.get_offsets(), dtype=float).reshape(-1, 2)
        if (points.get_offset_transform() == ax.transData and len(xy)
                and _inside(box.padded(DOT_RADIUS * pt), ax.transData.transform(xy)).any()):
            return False
    return not any(box.overlaps(other) for other in covered)


def make_room(ax, legend, tries: int = 60) -> None:
    """Raise the top of the y axis (``HEADROOM_STEP``) until a legend inside ``ax`` clears the data
    (``legend_clear``), laying the figure out each time."""
    for _ in range(tries):
        ax.figure.draw_without_rendering()
        if legend_clear(ax, legend):
            return
        low, high = ax.get_ylim()
        log = ax.get_yscale() == "log"
        ax.set_ylim(low, high * 10 ** HEADROOM_STEP if log else high + HEADROOM_STEP * (high - low))


def reference_line(ax, value: float, label: str, axis: str = "x", where: str = "end") -> None:
    """Draw a named reference line (dashed, secondary ink) across the plot.

    The name sits at the top (x lines) or the right end (y lines); ``where="start"`` puts it at the bottom / left.
    """
    style = {"fontsize": 7, "color": INK2, "textcoords": "offset points"}
    if axis == "x":
        ax.axvline(value, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate(label, (value, 1.0 if where == "end" else 0.0), xycoords=("data", "axes fraction"),
                    xytext=(2, 1), va="bottom", ha="left", **style)
    else:
        ax.axhline(value, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        x, ha, dx = (1.0, "right", -2) if where == "end" else (0.0, "left", 2)
        ax.annotate(label, (x, value), xycoords=("axes fraction", "data"), xytext=(dx, 2), va="bottom", ha=ha,
                    **style)


def two_rows(handles: list, labels: list[str]) -> tuple[list, list[str], int]:
    """Return legend entries reordered for a legend of at most two rows that reads row by row (matplotlib fills
    columns first), and its number of columns."""
    ncols = max(1, -(-len(handles) // 2))
    order = [row * ncols + col for col in range(ncols) for row in range(2) if row * ncols + col < len(handles)]
    return [handles[i] for i in order], [labels[i] for i in order], ncols


LABEL_OFFSETS = [(4, 2, "left", "bottom"), (4, -2, "left", "top"), (-4, 2, "right", "bottom"),
                 (-4, -2, "right", "top"), (0, 5, "center", "bottom"), (0, -5, "center", "top"),
                 (7, 0, "left", "center"), (-7, 0, "right", "center"), (4, 9, "left", "bottom"),
                 (4, -9, "left", "top"), (-4, 9, "right", "bottom"), (-4, -9, "right", "top"),
                 (0, 14, "center", "bottom"), (0, -14, "center", "top"), (4, 16, "left", "bottom"),
                 (4, -16, "left", "top"), (-4, 16, "right", "bottom"), (-4, -16, "right", "top")]
LEADER_FROM = 8  # LABEL_OFFSETS from this one on are 9 pt or more from the point: drawn with a leader line
LABEL_PAD = 1.5  # points a label keeps clear of other labels, other points and leader lines (touching collides)
LABEL_SIZE = 7.0  # points: F2's category labels
DOT_RADIUS = 3.5  # points: the area a point's marker covers (F2's circles, white edge included)
LEADER_RADII = (16, 22, 28, 36, 44, 54, 66)  # points from the point: farther positions, with a leader line
LEADER_ANGLES = 24
LABEL_ATTEMPTS = 64  # label orders tried (seeded shuffles after the data order); the best layout is drawn
IMPROVE_SWEEPS = 20  # passes moving each label to its best position given all the others (stops when none moves)
LEADER_SAMPLES = 60  # points along a leader line checked against the labels and points
LEADER_OVER_POINT = 60  # points of extra distance a label accepts to keep its leader line off another point
LEADER_CROSSING = 48  # points of extra distance a label accepts to keep its leader line from crossing a drawn line


def leader_offsets():
    """Yield the farther label offsets ``(dx, dy, ha, va)`` (points), ring by ring, each label on the far side of
    its offset so that it points away from its point."""
    for r in LEADER_RADII:
        for angle in np.arange(LEADER_ANGLES) * 2 * np.pi / LEADER_ANGLES:
            dx, dy = r * np.cos(angle), r * np.sin(angle)
            ha = "left" if dx > 0.5 else "right" if dx < -0.5 else "center"
            va = "bottom" if dy > 0.5 else "top" if dy < -0.5 else "center"
            yield float(dx), float(dy), ha, va


def text_box(label, renderer) -> Bbox:
    """Return an annotation's text box in display space, without its arrow (which its own extent includes)."""
    label.get_window_extent(renderer)  # places the text (and the arrow) first
    return Text.get_window_extent(label, renderer)


def _inside(box: Bbox, xy: np.ndarray) -> np.ndarray:
    """Return which of the points ``xy`` ([n, 2], display space) lie strictly inside ``box``."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return (box.x0 < xy[:, 0]) & (xy[:, 0] < box.x1) & (box.y0 < xy[:, 1]) & (xy[:, 1] < box.y1)


def segments_cross(p, q, r, s):
    """Return whether the segments pq and rs cross, each one's ends strictly on both sides of the other's line.

    The points are ``[..., 2]`` arrays and broadcast against each other; a segment with a NaN end crosses nothing.
    """
    p, q, r, s = (np.asarray(point, dtype=float) for point in (p, q, r, s))

    def side(a, b, c):
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                       - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    return (side(p, q, r) * side(p, q, s) < 0) & (side(r, s, p) * side(r, s, q) < 0)


def _overlap(boxes: np.ndarray, others: np.ndarray, gap: float = 0.0) -> np.ndarray:
    """Return the area each of ``boxes`` shares with each of ``others`` (extents ``[x0, y0, x1, y1]``, [m, 4] and
    [n, 4]) when they must stay ``gap`` apart, each grown by half of it: [m, n], 0 where they are clear."""
    width = np.minimum(boxes[:, None, 2], others[None, :, 2]) - np.maximum(boxes[:, None, 0], others[None, :, 0])
    height = np.minimum(boxes[:, None, 3], others[None, :, 3]) - np.maximum(boxes[:, None, 1], others[None, :, 1])
    return np.clip(width + gap, 0, None) * np.clip(height + gap, 0, None)


def _points_in(points: np.ndarray, boxes: np.ndarray, gap: float = 0.0) -> np.ndarray:
    """Return how many of each row of ``points`` ([m, s, 2]; NaN: no point) lie strictly inside each of ``boxes``
    ([n, 4] extents) grown by ``gap``: [m, n]."""
    x, y = points[:, :, None, 0], points[:, :, None, 1]
    inside = (boxes[:, 0] - gap < x) & (x < boxes[:, 2] + gap) & (boxes[:, 1] - gap < y) & (y < boxes[:, 3] + gap)
    return inside.sum(axis=1)


def place_labels(ax, xs, ys, texts, avoid=(), fontsize: float = LABEL_SIZE, keep_out=(), segments=()) -> list:
    """Name points: each label where it stays inside the axes and ``LABEL_PAD`` points clear of every other label,
    every other point, every leader line and every box in ``keep_out``, and off its own point, as near its point as
    that allows. Returns the labels.

    The positions are ``LABEL_OFFSETS``, then farther ones (``leader_offsets``); from 9 pt out (``LEADER_FROM``) a
    label is drawn with a thin leader line to its point, which must not cross another label or another leader line
    (``segments_cross``) and should not cross one of ``segments`` or pass over another point or box (inside a
    cluster it may have to). ``avoid`` holds more points (data coordinates) to keep clear; ``keep_out`` boxes
    (display space, e.g. a legend's extent, or a line drawn in the plot) count as points that cover them;
    ``segments`` are lines already drawn (display-space end pairs, e.g. connectors; give their boxes as
    ``keep_out`` too). Every position is measured once, in display space (set the axis limits and lay the figure
    out first: ``freeze_layout``). A label's best position, given the others, is a free one first, then the least
    disliked: the nearest, counting ``LEADER_OVER_POINT`` pt more for each other point or box under its leader line
    and ``LEADER_CROSSING`` pt more for each of ``segments`` it crosses. The labels are placed one by one, each at
    its best position given those before it, then moved one at a time to their best position given all the others
    until none moves (``IMPROVE_SWEEPS`` passes at most). ``LABEL_ATTEMPTS`` orders are tried (data order; then the
    labels left without a free position first, or a seeded shuffle), and the best layout is drawn: the fewest labels
    left overlapping, then the least overlap, then the least disliked. Should no layout be free (not met in this
    report's figures), each label that overlaps is drawn where it overlaps least, and a warning printed.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    radius, pad = DOT_RADIUS * pt, LABEL_PAD * pt
    centres = np.array([ax.transData.transform((x, y)) for x, y in [*zip(xs, ys, strict=True), *avoid]
                        if np.isfinite([x, y]).all()], dtype=float).reshape(-1, 2)
    blocked = np.array([Bbox(box).extents for box in keep_out], dtype=float).reshape(-1, 4)
    drawn_lines = np.array(segments, dtype=float).reshape(-1, 2, 2)
    dots = np.vstack([np.hstack([centres - radius, centres + radius]), blocked])  # the areas the points cover
    frame = ax.get_window_extent(renderer)
    items = [(x, y, text) for x, y, text in zip(xs, ys, texts, strict=True) if np.isfinite([x, y]).all()]
    candidates = [*((o, False) for o in LABEL_OFFSETS[:LEADER_FROM]),
                  *((o, True) for o in LABEL_OFFSETS[LEADER_FROM:]), *((o, True) for o in leader_offsets())]
    steps = np.linspace(0, 1, LEADER_SAMPLES)[:, None]

    def put(x, y, text, offset, leader: bool):
        dx, dy, ha, va = offset
        arrow = {"arrowstyle": "-", "color": INK2, "lw": 0.5, "shrinkA": 0, "shrinkB": DOT_RADIUS} if leader else None
        label = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=INK2, arrowprops=arrow)
        return label, text_box(label, renderer)

    def measure(x, y, text) -> dict:
        """Every position of one label: its box, the visible part of its leader line (from 2 pt outside the box to
        the point's marker; NaN where there is none) and the line's two ends, its overlap with the points (hard;
        infinite outside the axes) and how much it is disliked: its distance from the point (pt) plus
        ``LEADER_OVER_POINT`` for each other point its leader line passes over."""
        centre = ax.transData.transform((x, y))
        own = np.hypot(*(centres - centre).T) < 0.5  # its own marker (and any drawn at the same place)
        own = np.concatenate([own, np.zeros(len(blocked), dtype=bool)])
        boxes, lines = np.zeros((len(candidates), 4)), np.full((len(candidates), LEADER_SAMPLES, 2), np.nan)
        for c, (offset, leader) in enumerate(candidates):
            label, box = put(x, y, text, offset, leader)
            label.remove()
            boxes[c] = box.extents
            if leader:
                line = (start := np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])) + steps * (centre - start)
                visible = ~_inside(box.padded(2 * pt), line) & (np.hypot(*(line - centre).T) > radius)
                lines[c, visible] = line[visible]
        drawn = ~np.isnan(lines[:, :, 0])
        rows, last = np.arange(len(candidates)), LEADER_SAMPLES - 1 - drawn[:, ::-1].argmax(axis=1)
        ends = np.stack([lines[rows, drawn.argmax(axis=1)], lines[rows, last]], axis=1)
        ends[drawn.sum(axis=1) < 2] = np.nan
        inside = ((frame.x0 <= boxes[:, 0]) & (boxes[:, 2] <= frame.x1) & (frame.y0 <= boxes[:, 1])
                  & (boxes[:, 3] <= frame.y1))
        hard = _overlap(boxes, dots[~own], pad).sum(axis=1) + _overlap(boxes, dots[own]).sum(axis=1)
        crossed = segments_cross(ends[:, None, 0], ends[:, None, 1], drawn_lines[None, :, 0], drawn_lines[None, :, 1])
        return {"boxes": boxes, "lines": lines, "ends": ends, "hard": np.where(inside, hard, np.inf),
                "dislike": np.array([np.hypot(offset[0], offset[1]) for offset, _ in candidates])
                + LEADER_OVER_POINT * (_points_in(lines, dots[~own], pad) > 0).sum(axis=1)
                + LEADER_CROSSING * crossed.sum(axis=1)}

    def clash(i: int, j: int, k: int) -> np.ndarray:
        """The hard cost of each position of label i next to label j at its position k (the same seen from j):
        boxes closer than the gap, a leader line inside the gap around the other's box, crossing leader lines."""
        a, b = options[i], options[j]
        box, line = b["boxes"][k:k + 1], b["lines"][k:k + 1]
        cost = _overlap(a["boxes"], box, pad)[:, 0]
        cost += pad * pad * (_points_in(line, a["boxes"], pad)[0] + _points_in(a["lines"], box, pad)[:, 0])
        return cost + pad * pad * segments_cross(a["ends"][:, 0], a["ends"][:, 1], b["ends"][k, 0], b["ends"][k, 1])

    def hard_costs(i: int, choice: dict[int, int]) -> np.ndarray:
        """The hard cost of each position of label i given the labels in ``choice`` (label -> position)."""
        hard = options[i]["hard"].copy()
        for j, k in choice.items():
            if j != i:
                hard += clash(i, j, k)
        return hard

    def best(i: int, choice: dict[int, int]) -> int:
        """Label i's best position given the labels in ``choice``: the least hard cost (0: free), then the least
        disliked (then the order of ``candidates``)."""
        return int(np.lexsort((options[i]["dislike"], hard_costs(i, choice)))[0])

    def layout(order: list[int]) -> tuple[tuple, dict[int, int], list[int]]:
        """Place the labels in ``order``, then move them until none moves; return the layout's cost (labels left
        overlapping; hard cost, each pair of labels counted once; dislike), the positions and the labels left
        overlapping."""
        choice = {}
        for i in order:
            choice[i] = best(i, choice)
        for _ in range(IMPROVE_SWEEPS):
            moved = False
            for i in order:
                position = best(i, choice)
                moved |= position != choice[i]
                choice[i] = position
            if not moved:
                break
        hard = {i: hard_costs(i, choice)[choice[i]] for i in order}
        failed = [i for i in order if hard[i] > 0]
        cost = (len(failed), sum((hard[i] + options[i]["hard"][choice[i]]) / 2 for i in order),
                sum(options[i]["dislike"][choice[i]] for i in order))
        return cost, choice, failed

    options = [measure(*item) for item in items]
    order, chosen, rng = list(range(len(items))), None, np.random.default_rng(0)
    for _ in range(LABEL_ATTEMPTS):  # data order first; then the labels left without room first, or another order
        attempt = layout(order)
        if chosen is None or attempt[0] < chosen[0]:
            chosen = attempt
        first = attempt[2] + [index for index in order if index not in attempt[2]]
        order = first if attempt[2] and first != order else [int(index) for index in rng.permutation(len(items))]
    _, choice, failed = chosen
    for index in failed:
        print(f"place_labels: no free position for {items[index][2]!r}; placed where it overlaps least")
    return [put(*items[index], *candidates[choice[index]])[0] for index in range(len(items))]


def merge_overlapping(ax, xs, ys, texts, distance: float = 2 * DOT_RADIUS) -> tuple[list, list, list, list]:
    """Merge the labels of points whose markers overlap (centres closer than ``distance`` points apart as laid out
    now): one label per group, anchored at the group's centroid and naming its points in x order, comma-separated;
    a point alone keeps its label. Returns the labels' xs, ys and texts, and the merged groups' points (data
    coordinates), for ``place_labels`` to keep clear of."""
    xs, ys, texts = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), list(texts)
    screen = ax.transData.transform(np.column_stack([xs, ys])) * 72 / ax.figure.dpi
    group = list(range(len(xs)))

    def find(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if np.isfinite(screen[[i, j]]).all() and np.hypot(*(screen[i] - screen[j])) < distance:
                group[find(j)] = find(i)
    label_x, label_y, label_text, merged = [], [], [], []
    for first in dict.fromkeys(find(i) for i in range(len(xs))):
        members = sorted((i for i in range(len(xs)) if find(i) == first), key=lambda i: xs[i])
        label_x.append(float(np.mean(xs[members])))
        label_y.append(float(np.mean(ys[members])))
        label_text.append(", ".join(texts[i] for i in members))
        if len(members) > 1:
            merged += [(xs[i], ys[i]) for i in members]
    return label_x, label_y, label_text, merged


def panel_letters(n_panels: int) -> list[str]:
    """Return the panel letters of a figure with ``n_panels`` panels: a, b, ... for several, none for one."""
    return list("abcdefgh"[:n_panels]) if n_panels > 1 else [""]


def panel_title(letter: str, text: str) -> str:
    """Return a panel's title, led by its letter; a figure's only panel (no letter) has none: its caption names it."""
    return f"{letter}  {text}" if letter else ""


def skipped(name: str, why: str) -> None:
    """Report a figure that was not drawn and why."""
    print(f"{name}: skipped ({why})")


def questions_missing() -> str | None:
    """Return why the question tables (rules, option lengths) cannot be built, or None: the MMLU-Pro parquet."""
    parquet = paths.default_mmlu_parquet()
    return None if os.path.exists(parquet) else f"missing {parquet}; set DL3_DATA"


# ---------------------------------------------------------------------------------------------------------- F1

F1_ROWS = [  # (label, entity, record source or rule, scoring, paper value or None)
    ("chance", "rule", "chance_authors", None, None),
    ("longest option", "rule", "longest", None, None),
    ("base", "base", "e-base:base", "plain", PAPER["base"]),
    ("base + BOS", "base", "e-base:base", "bos", None),
    ("base, summed PMI", "base", "e-base:base", "pmi", None),
    ("released masks", "authors", "e-authors:authors", "plain", PAPER["dt"]),
    ("released masks + BOS", "authors", "e-authors:authors", "bos", None),
    ("DT (noise 0, data 0)", "dt", "dt-n0d0", "plain", PAPER["dt"]),
    ("DT repeat", "dt", "dt-n0d0-rep", "plain", None),
    ("DT (noise 1, data 0)", "dt", "dt-n1d0", "plain", None),
    ("DT (noise 0, data 1)", "dt", "dt-n0d1", "plain", None),
    ("DT (noise 2, data 2)", "dt", "dt-n2d2", "plain", None),
    ("FFT lr 3e-6 (data 0)", "fft", "fft-lr3e-6-d0", "plain", PAPER["fft"]),
    ("FFT lr 3e-6 (data 1)", "fft", "fft-lr3e-6-d1", "plain", None),
    ("FFT lr 3e-6 (data 2)", "fft", "fft-lr3e-6-d2", "plain", None),
    ("FFT lr 1e-5 (data 0)", "fft", "fft-lr1e-5-d0", "plain", None),
]
ENTITY_NAMES = {"rule": "rule (no model)", "base": "base model", "authors": "released masks", "dt": "our DT",
                "fft": "FFT"}


def reproduction_table(root=None, n_boot: int = stats.N_BOOT, seed: int = 0) -> pd.DataFrame | None:
    """Return F1's rows (macro accuracy and paired bootstrap interval), or None if no model run is available.

    The rules are scored with the authors' correctness rule, as the models are (chance is 11.34% under it, not 10%);
    all rows are resampled together on the questions every row has. Rows whose records are missing are left out.
    """
    arms, rows = {}, []
    for label, entity, source, scoring, paper in F1_ROWS:
        if entity == "rule":
            arms[label] = records.rule_table(source, "char")
        else:
            ch = records.scored(source, scoring, root)
            if ch is None:
                continue
            arms[label] = ch
        rows.append({"label": label, "entity": entity, "source": source, "scoring": scoring, "paper": paper})
    if all(row["entity"] == "rule" for row in rows):
        return None
    boot = records.bootstrap_arms(arms, n_boot=n_boot, seed=seed)
    for row in rows:
        interval = boot["intervals"][row["label"]]
        row.update(macro=interval["estimate"], ci_low=interval["ci_low"], ci_high=interval["ci_high"],
                   n_questions=boot["n_questions"])
    return pd.DataFrame(rows)


def fig1_reproduction(root=None, out: Path = FIGURES_DIR, n_boot: int = stats.N_BOOT, seed: int = 0):
    """F1: macro accuracy of the rules, base model, released masks, our DT and FFT runs (bars, 95% intervals)."""
    if why := questions_missing():
        return skipped("F1", why)
    table = reproduction_table(root, n_boot, seed)
    if table is None:
        return skipped("F1", "no model records (e-base, e-authors, dt-*, fft-*)")
    save_data(table, "F1_reproduction", out)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(HALF_WIDTH, 0.95 + 0.19 * len(table)), layout="constrained")
        y = np.arange(len(table))[::-1]
        for yi, row in zip(y, table.itertuples(), strict=True):
            ax.barh(yi, row.macro, height=0.62, color=COLOR[row.entity], zorder=2)
            ax.plot([row.ci_low, row.ci_high], [yi, yi], color=INK, lw=0.8, zorder=3, solid_capstyle="butt")
            ax.annotate(f"{row.macro:.1f}", (row.ci_high, yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
            if row.paper is not None and not pd.isna(row.paper):
                ax.plot(row.paper, yi, marker="D", ms=4.5, mfc="white", mec=INK, mew=0.9, zorder=4, ls="none")
        ax.set_yticks(y, table["label"])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(table) - 0.4)
        ax.set_xlim(0, max(25.0, float(table["ci_high"].max()) + 3))
        ax.set_xlabel("accuracy, mean of 14 categories (%)")
        ax.grid(axis="x", zorder=0)
        ax.spines["left"].set_visible(False)
        present = [e for e in ENTITY_NAMES if e in set(table["entity"])]
        handles = [Rectangle((0, 0), 1, 1, color=COLOR[e]) for e in present]
        labels = [ENTITY_NAMES[e] for e in present]
        handles.append(Line2D([], [], marker="D", ms=4.5, mfc="white", mec=INK, mew=0.9, ls="none"))
        labels.append("paper, Table 5")
        handles, labels, ncols = two_rows(handles, labels)
        fig.legend(handles, labels, loc="outside lower center", ncols=ncols, columnspacing=1.0, handletextpad=0.5)
        return save(fig, "F1_reproduction", out)


# ---------------------------------------------------------------------------------------------------------- F2

F2_ARMS = (("authors", "e-authors:authors"), ("dt", "dt-n0d0"))  # the first one's points are labelled
F2_MARKERS = {"authors": ("o", 40.0), "dt": ("D", 15.0)}  # marker, area (pt^2): a diamond inside the circle
LEFT_ROOM = 0.17  # F2's x axis starts this fraction of the x range left of the leftmost point: room for its label
F2_NAMES = {"computer science": "computer\nscience"}  # F2's labels on two lines where one would be long


def gain_table(root=None, seed: int = 0) -> tuple[pd.DataFrame, dict] | None:
    """Return F2's numbers and each arm's Spearman test (``records.gain_correlation``), or None without the base
    model or both arms.

    Per category: the longest-option rule's accuracy (``longest_rate``); each arm's gain over the base model
    (``gain_<arm>``); in the categories with repeated test questions (``questions.repeat_counts``: health and law),
    the gain without the 92 repeats (``gain_<arm>_without_repeats``, as report_numbers' ``repeats.gain_per_task``).
    """
    base = records.scored("e-base:base", "plain", root)
    arms = [(name, ch) for name, source in F2_ARMS if (ch := records.scored(source, "plain", root)) is not None]
    if base is None or not arms:
        return None
    keys = records.exclude_keys("repeats")
    repeated = list(questions.repeat_counts()["repeats"]["per_task"])
    base_acc = records.task_accuracy(base)
    base_without = records.task_accuracy(records.drop_questions(base, keys))
    rate = shortcut.longest_option_rate(records.question_context()[1], "char")
    table = pd.DataFrame({"task": list(rate), "longest_rate": list(rate.values())})
    tests = {}
    for name, ch in arms:
        gain = records.gains(records.task_accuracy(ch), base_acc)
        tests[name] = records.gain_correlation(gain, "char", seed)
        without = records.gains(records.task_accuracy(records.drop_questions(ch, keys)), base_without)
        table[f"gain_{name}"] = table["task"].map(gain)
        table[f"gain_{name}_without_repeats"] = table["task"].map({t: without[t] for t in repeated if t in without})
    return table, tests


def draw_gains(ax, table: pd.DataFrame, rho: dict[str, float]) -> list:
    """Draw F2 on ``ax`` (its figure laid out with constrained layout; this freezes it): each arm's gain per
    category (released masks: circles, our DT: diamonds, drawn smaller on top, so equal gains show both), the gain
    without the repeated questions (hollow, joined by a thin dotted connector), a legend in the upper right
    (Spearman's ``rho`` per arm; the y axis raised until it clears the points: ``make_room``) and the first arm's
    points labelled (``place_labels``, clear of everything drawn,
    leader lines off the connectors where it can; points whose markers overlap share a label:
    ``merge_overlapping``). Returns the labels."""
    names = [name for name, _ in F2_ARMS if f"gain_{name}" in table]
    x = table["longest_rate"].to_numpy()
    handles, labels, hollow, avoid = [], [], [], []
    pt = ax.figure.dpi / 72
    for i, name in enumerate(names):
        marker, area = F2_MARKERS[name]
        gain = table[f"gain_{name}"].to_numpy()
        ax.scatter(x, gain, s=area, marker=marker, color=COLOR[name], edgecolors="white", linewidths=0.7,
                   zorder=4 + 2 * i)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=np.sqrt(area), mfc=COLOR[name], mec="white",
                              mew=0.7))
        labels.append(f"{ENTITY_NAMES[name]}, \u03c1 = {minus(f'{rho[name]:.2f}')}")
        if i > 0:
            avoid += list(zip(x, gain, strict=True))
        without = table.get(f"gain_{name}_without_repeats", pd.Series(np.nan, index=table.index)).to_numpy()
        shown = np.isfinite(without)
        if shown.any():
            ax.scatter(x[shown], without[shown], s=area, marker=marker, facecolors="white", edgecolors=COLOR[name],
                       linewidths=1.0, zorder=5 + 2 * i)
            for xi, top, bottom in zip(x[shown], gain[shown], without[shown], strict=True):
                ax.plot([xi, xi], [top, bottom], color=RULE, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
            hollow.append(name)
            avoid += list(zip(x[shown], without[shown], strict=True))
    if hollow:
        handles.append(tuple(Line2D([], [], ls="none", marker=F2_MARKERS[name][0], ms=np.sqrt(F2_MARKERS[name][1]),
                                    mfc="white", mec=COLOR[name], mew=1.0) for name in hollow))
        labels.append("without repeats (exploratory)")
    ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
    ax.set_xlabel("longest-option rule, accuracy (%)")
    ax.set_ylabel("gain over the base model (points)")
    ax.grid(zorder=0)
    ax.margins(x=0.08, y=0.1)
    low, high = ax.get_xlim()
    ax.set_xlim(min(low, x.min() - LEFT_ROOM * np.ptp(x)), high)
    ax.set_ylim(ax.get_ylim())
    legend = ax.legend(handles, labels, loc="upper right", handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                       **INSIDE_LEGEND)
    make_room(ax, legend)
    freeze_layout(ax.figure)
    connectors = [ax.transData.transform([(xi, top), (xi, bottom)]) for name in hollow
                  for xi, top, bottom in zip(x, table[f"gain_{name}"], table[f"gain_{name}_without_repeats"],
                                             strict=True) if np.isfinite(bottom)]
    keep_out = [legend.get_window_extent(ax.figure.canvas.get_renderer())]
    keep_out += [Bbox([[a[0] - 0.5 * pt, min(a[1], b[1])], [a[0] + 0.5 * pt, max(a[1], b[1])]]) for a, b in connectors]
    label_x, label_y, texts, merged = merge_overlapping(ax, x, table[f"gain_{names[0]}"],
                                                        table["task"].replace(F2_NAMES))
    return place_labels(ax, label_x, label_y, texts, avoid=avoid + merged, keep_out=keep_out, segments=connectors)


def fig2_gain_vs_longest(root=None, out: Path = FIGURES_DIR, seed: int = 0):
    """F2: per-category gain over the base model against the longest-option rule's accuracy (Spearman's rho), and
    the gain without the repeated questions where there are any (``gain_table``, ``draw_gains``)."""
    if why := questions_missing():
        return skipped("F2", why)
    gains = gain_table(root, seed)
    if gains is None:
        return skipped("F2", "needs e-base and e-authors or dt-n0d0")
    table, tests = gains
    save_data(table, "F2_gain_vs_longest", out)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(HALF_WIDTH, HALF_HEIGHT), layout="constrained")
        draw_gains(ax, table, {name: test["rho"] for name, test in tests.items()})
        return save(fig, "F2_gain_vs_longest", out)


# ---------------------------------------------------------------------------------------------------------- F3

OVERALL = "all categories (P4)"  # F3's last row: P4's statistic (diagonal mean minus off-diagonal mean)
INTERVAL = ("estimate", "ci_low", "ci_high")


def own_minus_others_table(root=None, n_boot: int = stats.N_BOOT, seed: int = 0) -> pd.DataFrame | None:
    """Return P4 as ``report_numbers.p4`` computes it from e-authors-transfer, or None when that run is missing or
    incomplete: per evaluated category (``eval_task``, in category order) the own mask minus the mean of the other
    masks on its questions, then the overall statistic (``OVERALL``: mean of the diagonal minus mean of the
    off-diagonal, also the mean of the rows), each with its paired 95% interval (questions resampled within each
    category), on all questions and without the 92 repeated ones (``*_without_repeats``, as report_numbers'
    ``repeats.without.P4``)."""
    full = report_numbers.p4(report_numbers.Numbers(root, n_boot, seed))
    if "missing" in full:
        return None
    without = report_numbers.p4(report_numbers.Numbers(root, n_boot, seed, exclude=records.exclude_keys("repeats")))
    rows = []
    for category, entry in [*full["by_eval_task"].items(), (OVERALL, full["diagonal_minus_off_diagonal"])]:
        other = (without["by_eval_task"].get(category) if category != OVERALL
                 else without["diagonal_minus_off_diagonal"]) if "missing" not in without else None
        rows.append({"eval_task": category, **{key: entry[key] for key in INTERVAL},
                     **{f"{key}_without_repeats": other[key] if other else np.nan for key in INTERVAL}})
    return pd.DataFrame(rows)


def _own_minus_others_panel(ax, table: pd.DataFrame, letter: str = "") -> tuple[list, list[str]]:
    """Draw ``own_minus_others_table``: one row per evaluated category, then the overall statistic set apart; the
    own mask minus the mean of the other masks (filled, all questions) and, where leaving out the repeated
    questions changes it, the same without them (hollow, below), each with its 95% interval; a zero line. Returns
    the legend's entries (the figure places the legend, outside the rows: they span the whole axis)."""
    n_others = len(table) - 2  # the other masks: the categories but one (the last row is the overall)
    y = np.arange(len(table), dtype=float)
    y[-1] += 0.6
    colour = COLOR["authors"]
    for yi, row in zip(y, table.itertuples(), strict=True):
        changed = np.isfinite(row.estimate_without_repeats) and abs(row.estimate_without_repeats - row.estimate) > 1e-9
        shift = 0.2 if changed else 0.0
        ax.plot([row.ci_low, row.ci_high], [yi - shift] * 2, color=INK, lw=0.8, zorder=2, solid_capstyle="butt")
        ax.scatter(row.estimate, yi - shift, s=22, color=colour, edgecolors="white", linewidths=0.6, zorder=3)
        if changed:
            ax.plot([row.ci_low_without_repeats, row.ci_high_without_repeats], [yi + shift] * 2, color=INK2, lw=0.8,
                    zorder=2, solid_capstyle="butt")
            ax.scatter(row.estimate_without_repeats, yi + shift, s=18, facecolors="white", edgecolors=colour,
                       linewidths=1.0, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.axhline(y[-2] + 0.8, color=AXIS, lw=0.6, zorder=1)
    ax.set_ylim(y[-1] + 0.7, -0.7)  # first category on top
    ax.set_yticks(y, table["eval_task"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", zorder=0)
    ax.set_xlabel(f"own mask minus the other {n_others} (points)")
    ax.set_title(panel_title(letter, "Own mask minus the others"))
    handles = [Line2D([], [], ls="none", marker="o", ms=np.sqrt(22), mfc=colour, mec="white", mew=0.6),
               Line2D([], [], ls="none", marker="o", ms=np.sqrt(18), mfc="white", mec=colour, mew=1.0)]
    return handles, ["all questions", "without repeats (exploratory)"]


def fig3_transfer(root=None, out: Path = FIGURES_DIR, n_boot: int = stats.N_BOOT, seed: int = 0):
    """F3: P4 on the authors' transfer run (``own_minus_others_table``) as a strip at half width
    (``F3_own_minus_others``) and next to the 14 x 14 transfer matrix, centred per evaluated category
    (``F3_transfer_matrix``)."""
    out = Path(out)
    ch = records.scored("e-authors-transfer:authors", "plain", root)
    table = None if ch is None or not records.is_transfer(ch) else own_minus_others_table(root, n_boot, seed)
    if table is None:
        return skipped("F3", "needs e-authors-transfer: every released mask on every category")
    names = list(table["eval_task"][:-1])
    pairs = records.accuracy_by_pair(ch)  # (mask, evaluated category) -> accuracy %
    index = [paths.TASKS.index(name) for name in names]
    matrix = np.array([[pairs[(m, t)] for t in index] for m in index])
    save_data(pd.DataFrame(matrix, columns=names).assign(mask=names)[["mask", *names]], "F3_transfer_matrix", out)
    save_data(table, "F3_own_minus_other", out)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(HALF_WIDTH, HALF_HEIGHT), layout="constrained")
        fig.legend(*_own_minus_others_panel(ax, table), loc="outside upper center", ncols=2, columnspacing=1.0)
        written = save(fig, "F3_own_minus_others", out)
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.9), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.1, 1]})
        centred = matrix - matrix.mean(axis=0, keepdims=True)
        limit = max(1.0, float(np.abs(centred).max()))
        image = ax.imshow(centred, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        for i in range(len(names)):
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("evaluated on")
        ax.set_ylabel("mask trained on")
        bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02)
        bar.set_label("vs the category's mean (points)", color=INK2)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2)
        ax.set_title(panel_title("a", "Accuracy of each released mask (outlined: own category)"))
        fig.legend(*_own_minus_others_panel(ax2, table, "b"), loc="outside lower right", ncols=2,
                   columnspacing=1.0)
        return written + save(fig, "F3_transfer_matrix", out)


# ---------------------------------------------------------------------------------------------------------- F4

SHARED_START_SOLID_UP_TO = 8  # above this k the shared-start null depends on how the Wanda sets are modelled


def k_histogram_table(masks_root=None, root=None) -> pd.DataFrame | None:
    """Return F4's k-histograms: observed and expected under independence at per-layer rates (the pre-registered
    null), for the released masks and for dt-n0d0's masks.

    dt-n0d0's masks are left out when the released masks are there but differ in number or layer shapes (e.g. a
    synthetic run next to the real masks).
    """
    masks_root = Path(masks_root or paths.default_authors_masks())
    sets = {}
    if len(results.tasks_with_masks(masks_root)) >= 2:
        sets["authors"] = forensics.mask_set(masks_root)
    ours = results.mask_root("dt-n0d0", "masks", root)
    if len(results.tasks_with_masks(ours)) >= 2:
        sets["dt"] = forensics.mask_set(ours)
    if not sets:
        return None
    if len(sets) == 2 and (len(sets["authors"]) != len(sets["dt"])
                           or sets["authors"][0].shapes != sets["dt"][0].shapes):
        del sets["dt"]
    hists = {name: forensics.k_histogram(masks) for name, masks in sets.items()}
    table = pd.DataFrame({"k": next(iter(hists.values()))["k"]})
    for name, hist in hists.items():
        table[f"observed_{name}"] = hist["observed"]
        table[f"expected_{name}"] = hist["expected"]
    return table


def fig4_k_histogram(root=None, out: Path = FIGURES_DIR, masks_root=None):
    """F4: how many masks delete each weight (k = 1..M), log scale: the released masks and dt-n0d0's, against the
    pre-registered independence null and the exploratory shared-start null (``forensics.usable_null``; drawn solid up
    to k = 8, dotted above, where it depends on how the Wanda sets are modelled), both for the first mask set drawn.
    Next to the released masks the shared-start null is the one scaled to each released mask's count outside the
    Wanda set (``scaled``, CSV column ``expected_shared_start_scaled``); ``expected_shared_start``, the unscaled null,
    is the one for dt-n0d0's own masks. The legend sits in the upper right, the y axis raised until it clears the
    data (``legend_clear``)."""
    out = Path(out)
    masks_root = Path(masks_root or paths.default_authors_masks())
    table = k_histogram_table(masks_root, root)
    if table is None:
        return skipped("F4", "no mask set (released masks or dt-n0d0)")
    authors = "observed_authors" in table
    null = forensics.usable_null(root, out / "data", len(table) - 1, released=masks_root if authors else None)
    if null is not None and len(null["expected"]) == len(table):
        table["expected_shared_start"] = null["expected"]
        if authors and null.get("scaled") is not None:
            table["expected_shared_start_scaled"] = null["scaled"]["expected"]
    else:
        null = None
    save_data(table, "F4_k_histogram", out)
    names = [name for name in ("authors", "dt") if f"observed_{name}" in table]
    k = table["k"].to_numpy()[1:]
    n_masks = len(k)
    width = 0.8 / len(names)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(F4_WIDTH, F4_HEIGHT), layout="constrained")
        handles, labels = [], []
        for i, name in enumerate(names):
            bars = ax.bar(k + (i - (len(names) - 1) / 2) * width, table[f"observed_{name}"].to_numpy()[1:],
                          width=width * 0.92, color=COLOR[name], zorder=2)
            handles.append(bars)
            labels.append(ENTITY_NAMES[name] if name == "authors" else f"{ENTITY_NAMES[name]} (dt-n0d0)")
        expected = table[f"expected_{names[0]}"].to_numpy()[1:]
        shown = expected >= 1
        handles.append(ax.plot(k[shown], expected[shown], color=INK2, lw=1.0, ls=(0, (4, 2)), marker="o", ms=3.5,
                               mfc="white", mec=INK2, zorder=4)[0])
        labels.append("independent masks")
        if null is not None:
            scaled = "expected_shared_start_scaled" in table
            shared = table["expected_shared_start_scaled" if scaled else "expected_shared_start"].to_numpy()[1:]
            solid = k <= SHARED_START_SOLID_UP_TO
            tail = k >= SHARED_START_SOLID_UP_TO
            line = ax.plot(k[solid], shared[solid], color=INK, lw=1.2, marker="s", ms=2.6, zorder=5)[0]
            dotted = ax.plot(k[tail], shared[tail], color=INK, lw=1.2, ls=(0, (1, 1.5)), zorder=5)[0]
            handles.append((line, dotted))
            labels.append("shared start" + (", scaled" if scaled else ", unscaled" if authors else "")
                          + " (exploratory)")
        top = max(expected.max(), table[[f"observed_{name}" for name in names]].to_numpy()[1:].max())
        ax.set_yscale("log")
        ax.set_ylim(1, top * 2)
        plain_log_axis(ax.yaxis, 1, top)
        ax.set_xticks(k)
        ax.set_xlabel("number of masks deleting the weight (k)")
        ax.set_ylabel("weights (log scale)")
        ax.grid(axis="y", zorder=0)
        observed = table[f"observed_{names[0]}"].to_numpy()
        who = ENTITY_NAMES["authors"] if names[0] == "authors" else "dt-n0d0"
        ax.annotate(f"{who}: {observed[-1]:,}\ndeleted by all {n_masks}", (k[-1], observed[-1]), xytext=(4, 4),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK)
        legend = ax.legend(handles, labels, loc="upper right",
                           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, **INSIDE_LEGEND)
        make_room(ax, legend)
        return save(fig, "F4_k_histogram", out)


# ---------------------------------------------------------------------------------------------------------- F5

F5_RUNS = {  # A100 run name -> row label, top to bottom; a GPU type's runs carry its suffix (forensics.GPU_SUFFIXES)
    "dt-n0d0": "\u03c3 = 0.01 (paper)", "dt-nonoise": "\u03c3 = 0 (no noise)", "dt-sigma0.005": "\u03c3 = 0.005",
    "dt-sigma0.02": "\u03c3 = 0.02", "dt-sharp1000": "sharpness 1000", "dt-randpos": "random positions",
    "dt-keepall": "keep-all start",
}
NOISE_LAYOUT = [("same_task_same_noise", "same_task_diff_noise", "same_task_released"),
                ("diff_task_same_noise", "diff_task_diff_noise", "diff_task_released")]
NOISE_COLUMNS = ["same\nnoise", "noise\nseed 1", "released masks,\nother draw\n(exploratory)"]
NOISE_ROWS = ["same\ncategory", "different\ncategory"]
MISSING_CELL = "#f3f3f3"  # background of a cell whose runs are not there yet
BANDS = {  # band -> (colour, alpha, hatch, legend label)
    "released": (RULE, 0.22, None, "released masks' range"),
    "noise-driven": (SLOTS[6], 0.16, "////", "P5: noise-driven"),
    "signal-driven": (SLOTS[4], 0.28, None, "P5: signal-driven"),
}


def fig5_noise(root=None, out: Path = FIGURES_DIR, masks_root=None):
    """F5, one figure per GPU type with runs: (a) overlap of final deletions outside the Wanda sets across category
    x noise (same noise, noise seed 1, the released masks); (b) final sparsity per initialisation variant with P5's
    predicted ranges (``plan.PREDICTED_SPARSITY``)."""
    out = Path(out)
    masks_root = Path(masks_root or paths.default_authors_masks())
    released = masks_root if len(results.tasks_with_masks(masks_root)) >= 2 else None
    written = []
    for suffix in forensics.run_suffixes(root):
        written += _fig5_one_gpu(root, out, suffix, released) or []
    if not written:
        return skipped("F5", "needs dt-n0d0 with a noise or variant run (or the released masks)")
    return written


def _fig5_one_gpu(root, out: Path, suffix: str, released) -> list[Path] | None:
    """Draw F5 for one GPU type's runs (``suffix``); None when it has nothing to show. Two panels fill the text
    width (one alone: half of it), with panel b's legend in a band under the panels."""
    tag = suffix.replace("-", "_")
    gpu = forensics.gpu_label(suffix, root)
    noise = forensics.noise_table(root, True, suffix, released)["cells"]
    for cell in (cell for row in NOISE_LAYOUT for cell in row):
        noise.setdefault(cell, None)  # the released-mask cells exist only with the released masks
    have_noise = sum(noise[cell] is not None for row in NOISE_LAYOUT for cell in row) >= 2
    sparsity = {base: table for base in F5_RUNS if (table := forensics.run_sparsity(base + suffix, root)) is not None}
    if not have_noise and not sparsity:
        return None
    panels = (["noise"] if have_noise else []) + (["sparsity"] if sparsity else [])
    with plt.rc_context(STYLE):
        height = 1.75 + 0.26 * max(len(sparsity), 2)  # panel b: one row per variant
        fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH if len(panels) == 2 else HALF_WIDTH, height),
                                 layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]} if len(panels) == 2
                                 else None)
        axes = np.atleast_1d(axes)
        for ax, panel, letter in zip(axes, panels, panel_letters(len(panels)), strict=True):
            if panel == "noise":
                _noise_panel(ax, noise, out, gpu, tag, letter)
            else:
                handles, labels, ncols = two_rows(*_sparsity_panel(ax, sparsity, out, suffix, gpu, tag, letter))
                fig.legend(handles, labels, loc="outside lower right", ncols=ncols, columnspacing=1.2,
                           handletextpad=0.5)
        return save(fig, f"F5_noise{tag}", out)


def _noise_panel(ax, cells: dict, out: Path, gpu: str = "A100", tag: str = "", letter: str = "a") -> None:
    """Draw the overlap table (mean Jaccard outside the Wanda sets, and intersection / chance) as a small heatmap."""
    values = np.array([[cells[c]["mean_jaccard"] if cells[c] else np.nan for c in row] for row in NOISE_LAYOUT])
    vmax = max(0.05, float(np.nanmax(values)))
    ax.imshow(np.ma.masked_invalid(values), cmap=SEQUENTIAL.with_extremes(bad=MISSING_CELL), vmin=0, vmax=vmax,
              aspect="auto")
    for i, row in enumerate(NOISE_LAYOUT):
        for j, cell in enumerate(row):
            value = cells[cell]
            if value is None:
                ax.text(j, i, "not run", ha="center", va="center", fontsize=7.5, color=INK2)
                continue
            dark = value["mean_jaccard"] > 0.55 * vmax
            ax.text(j, i, f"{value['mean_jaccard']:.3f}\n{value['mean_vs_chance']:.1f}\u00d7 chance\n"
                          f"{value['n_pairs']} pairs", ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)
    for x in (0.5, 1.5):  # cell borders in the surface colour
        ax.axvline(x, color="white", lw=1.5)
    ax.axhline(0.5, color="white", lw=1.5)
    ax.set_xticks(range(len(NOISE_COLUMNS)), NOISE_COLUMNS)
    ax.set_yticks([0, 1], NOISE_ROWS)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    data = cells.get("same_task_same_noise_diff_data")
    if data:
        ax.set_xlabel(f"same category and noise, other data order: {data['mean_jaccard']:.3f} (exploratory)")
    ax.set_title(panel_title(letter, f"Overlap outside the Wanda sets (Jaccard), {gpu}"))
    rows = [{"cell": cell, **{k: v for k, v in (cells[cell] or {}).items() if k not in ("tasks", "pairs")}}
            for cell in cells]
    table = pd.DataFrame(rows)
    if "runs" in table:
        table["runs"] = table["runs"].map(lambda runs: " vs ".join(runs) if isinstance(runs, list) else runs)
    save_data(table, f"F5_noise_table{tag}", out)


def _sparsity_panel(ax, sparsity: dict[str, pd.DataFrame], out: Path, suffix: str = "", gpu: str = "A100",
                    tag: str = "", letter: str = "b") -> tuple[list, list[str]]:
    """Draw one row per variant (horizontal, so the labels stay readable with all seven): each category's final
    sparsity (dots), their mean (tick, value at the right), the start (dashed tick) and P5's predicted ranges
    (bands). Returns the legend's entries, marks first, then the bands drawn."""
    runs = list(sparsity)
    finals = np.concatenate([table["final"].to_numpy() for table in sparsity.values()])
    positive = finals[finals > 0]
    low = min(0.03, positive.min() / 2) if positive.size else 0.03
    high = max(10.0, 2 * positive.max()) if positive.size else 10.0
    bands = {}

    def band(y: int, name: str, bounds: tuple) -> None:
        colour, alpha, hatch, _ = BANDS[name]
        lo, hi = bounds[0] or low, bounds[1] or high
        bands[name] = ax.add_patch(Rectangle((lo, y - 0.42), hi - lo, 0.84, facecolor=(*to_rgb(colour), alpha),
                                             edgecolor=(*to_rgb(colour), 0.6) if hatch else "none", hatch=hatch,
                                             lw=0, zorder=1))

    for y, run in enumerate(runs):
        if run == "dt-n0d0":
            band(y, "released", plan.RELEASED_RANGE)
        for hypothesis, bounds in plan.PREDICTED_SPARSITY.get(run, {}).items():
            band(y, hypothesis, bounds)
        table = sparsity[run]
        values = np.clip(table["final"].to_numpy(), low, None)
        jitter = np.linspace(-0.2, 0.2, len(values))
        ax.scatter(values, y + jitter, s=8, color=COLOR["dt"], edgecolors="white", linewidths=0.4, zorder=3)
        ax.plot([table["final"].mean()] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.4, zorder=4)
        ax.annotate(f"{table['final'].mean():.2f}", (values.max(), y), xytext=(5, 0), textcoords="offset points",
                    fontsize=7.5, ha="left", va="center", color=INK)
        initial = table["initial"].dropna().astype(float)
        if len(initial) and initial.mean() > 0:
            ax.plot([initial.mean()] * 2, [y - 0.42, y + 0.42], color=INK2, lw=1.0, ls=(0, (2, 2)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    plain_log_axis(ax.xaxis, low, high)
    ax.set_ylim(len(runs) - 0.5, -0.5)  # first variant on top
    labels = [F5_RUNS[run] + (f" ({len(sparsity[run])} categories)" if len(sparsity[run]) < len(paths.TASKS) else "")
              for run in runs]
    ax.set_yticks(range(len(runs)), labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("final deleted weights (%, log scale)")
    ax.grid(axis="x", zorder=0)
    ax.set_title(panel_title(letter, f"Final sparsity by initialisation, {gpu}"))
    rows = [{"run": run + suffix, "base": run, **row}
            for run in runs for row in sparsity[run].to_dict(orient="records")]
    save_data(pd.DataFrame(rows), f"F5_final_sparsity{tag}", out)
    handles = [Line2D([], [], ls="none", marker="o", ms=np.sqrt(8) + 0.4, mfc=COLOR["dt"], mec="white", mew=0.4),
               Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=INK2, lw=1.0, ls=(0, (2, 2)))]
    names = [name for name in BANDS if name in bands]
    return (handles + [bands[name] for name in names],
            ["category", "mean of the categories", "start (mean initial)", *[BANDS[name][3] for name in names]])


# ---------------------------------------------------------------------------------------------------------- F6

def steps_accuracy(root=None, n_boot: int = stats.N_BOOT, seed: int = 0) -> pd.DataFrame | None:
    """Return dt-n0d0's macro accuracy over steps: 0 (base), 100-300 (e-dt-steps), 400 (final), with intervals."""
    points = [(0, "e-base:base"), (100, "e-dt-steps:step100"), (200, "e-dt-steps:step200"),
              (300, "e-dt-steps:step300"), (400, "dt-n0d0")]
    arms = {step: ch for step, source in points if (ch := records.scored(source, "plain", root)) is not None}
    if len([step for step in arms if step > 0]) < 2:
        return None
    boot = records.bootstrap_arms(arms, n_boot=n_boot, seed=seed)
    return pd.DataFrame([{"step": step, **boot["intervals"][step]} for step in arms])


def fig6_steps(root=None, out: Path = FIGURES_DIR, n_boot: int = stats.N_BOOT, seed: int = 0):
    """F6: dt-n0d0's sparsity over training steps (history.jsonl, and the saved hard masks) and its accuracy at the
    saved steps; two panels stack at half the text width."""
    out = Path(out)
    history = results.read_history("dt-n0d0", root)
    if history is not None and "sparsity" not in history:
        history = None
    saved = forensics.step_sparsity("dt-n0d0", root)
    accuracy = None if questions_missing() else steps_accuracy(root, n_boot, seed)
    if history is None and saved is None and accuracy is None:
        return skipped("F6", "needs dt-n0d0 history.jsonl or masks, or e-dt-steps")
    panels = (["sparsity"] if history is not None or saved is not None else []) + (
        ["accuracy"] if accuracy is not None else [])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(panels), 1, figsize=(HALF_WIDTH, 2.3 * len(panels)), layout="constrained")
        axes = np.atleast_1d(axes)
        for ax, panel, letter in zip(axes, panels, panel_letters(len(panels)), strict=True):
            if panel == "sparsity":
                _sparsity_steps_panel(ax, history, forensics.run_sparsity("dt-n0d0", root), out, saved, letter)
            else:
                _accuracy_steps_panel(ax, accuracy, out, letter)
        return save(fig, "F6_steps", out)


def fig6b_learning_curve(root=None, out: Path = FIGURES_DIR, n_boot: int = stats.N_BOOT, seed: int = 0):
    """F6b: F6's accuracy panel alone (dt-n0d0's macro accuracy at the saved steps, the base model at step 0), at F4's
    height to sit beside it in the report's Figure 2; one panel, so no title (the caption names it)."""
    out = Path(out)
    accuracy = None if questions_missing() else steps_accuracy(root, n_boot, seed)
    if accuracy is None:
        return skipped("F6b", "needs e-dt-steps, dt-n0d0 and e-base")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(F6B_WIDTH, F4_HEIGHT), layout="constrained")
        _accuracy_steps_panel(ax, accuracy, out, letter="")
        return save(fig, "F6_learning_curve", out)


def _sparsity_steps_panel(ax, history: pd.DataFrame | None, by_task: pd.DataFrame | None, out: Path,
                          saved: pd.DataFrame | None = None, letter: str = "a") -> None:
    """Draw each category's sparsity over steps (light) and their mean, the saved hard masks' mean (markers), with
    the initial sparsity as reference."""
    if history is not None:
        for _, task_history in history.groupby("task"):
            ax.plot(task_history["step"], 100 * task_history["sparsity"], color=GRID, lw=0.8, zorder=1)
        mean = history.groupby("step")["sparsity"].mean() * 100
        ax.plot(mean.index, mean.to_numpy(), color=COLOR["dt"], lw=1.5, zorder=3, label="mean (training log)")
        ax.plot([], [], color=GRID, lw=0.8, label="one category")
        save_data(history[["task", "step", "sparsity"]], "F6_sparsity_steps", out)
    if saved is not None:
        points = saved.groupby("step").agg(fraction=("fraction", "mean"), tasks=("task", "nunique")).reset_index()
        ax.scatter(points["step"], 100 * points["fraction"], s=22, marker="D", color="white", edgecolors=INK,
                   linewidths=0.9, zorder=4, label="saved hard masks, mean")
        save_data(points.assign(percent=100 * points["fraction"]), "F6_saved_masks", out)
    initial = by_task["initial"].dropna() if by_task is not None else pd.Series(dtype=float)
    if len(initial):
        start, name = initial.astype(float).mean(), "initial (measured)"
    else:
        start, name = plan.INITIAL_SPARSITY, "initial (expected)"
    reference_line(ax, start, f"{name} {start:.3f}%", axis="y")
    ax.set_xlabel("training step")
    ax.set_ylabel("deleted weights (%)")
    ax.set_ylim(0, None)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.25), borderaxespad=0.2)
    ax.set_title(panel_title(letter, "Sparsity during training (dt-n0d0)"))


def _accuracy_steps_panel(ax, accuracy: pd.DataFrame, out: Path, letter: str = "b") -> None:
    """Draw the macro accuracy (95% CI) of the base model (step 0) and of dt-n0d0's masks at the saved steps."""
    ax.plot(accuracy["step"], accuracy["estimate"], color=COLOR["dt"], lw=1.0, zorder=1)
    for row in accuracy.itertuples():
        ax.plot([row.step, row.step], [row.ci_low, row.ci_high], color=INK, lw=0.8, zorder=2)
        ax.scatter(row.step, row.estimate, s=24, color=COLOR["base"] if row.step == 0 else COLOR["dt"],
                   edgecolors="white", linewidths=0.8, zorder=3)
        ax.annotate(f"{row.estimate:.1f}", (row.step, row.ci_high), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7)
    rule = shortcut.summarize(records.question_context()[1]).loc["macro", "longest_char"]
    reference_line(ax, rule, f"longest-option rule {rule:.1f}", axis="y", where="start")
    ax.set_xticks([0, 100, 200, 300, 400], ["0\n(base)", "100", "200", "300", "400"])
    ax.set_xlim(-40, 440)
    ax.set_xlabel("training step")
    ax.set_ylabel("accuracy, mean of 14 categories (%)")
    ax.grid(axis="y", zorder=0)
    ax.set_title(panel_title(letter, "Accuracy of the saved masks (95% CI)"))
    save_data(accuracy, "F6_accuracy_steps", out)


FIGURES = {"F1": fig1_reproduction, "F2": fig2_gain_vs_longest, "F3": fig3_transfer, "F4": fig4_k_histogram,
           "F5": fig5_noise, "F6": fig6_steps, "F6b": fig6b_learning_curve}


def make(names: list[str] | None = None, root=None, out: Path = FIGURES_DIR, n_boot: int = stats.N_BOOT,
         seed: int = 0, masks_root=None) -> dict[str, list[Path] | None]:
    """Draw the named figures (default all); return the files written per figure (None when skipped)."""
    made = {}
    for name in names or list(FIGURES):
        kwargs = {"root": root, "out": Path(out)}
        if name in ("F1", "F3", "F6", "F6b"):
            kwargs.update(n_boot=n_boot, seed=seed)
        elif name == "F2":
            kwargs.update(seed=seed)
        elif name in ("F4", "F5"):
            kwargs.update(masks_root=masks_root)
        made[name] = FIGURES[name](**kwargs)
        if made[name]:
            print(f"{name}: {', '.join(str(p) for p in made[name])}")
    return made


def main(argv: list[str] | None = None) -> None:
    """CLI: draw the figures whose inputs exist."""
    parser = argparse.ArgumentParser(description="Draw the figures F1-F6 and F6b from the pulled results.")
    parser.add_argument("--only", default=None, help="Comma list of figures (default: all), e.g. F1,F4")
    parser.add_argument("--root", default=None, help="Runs root (default $DL3_RESULTS/runs)")
    parser.add_argument("--masks", default=None, help="Released masks (default $DL3_DATA/authors_masks)")
    parser.add_argument("--out", default=str(FIGURES_DIR))
    parser.add_argument("--n_boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(results.environment_note() if args.root is None else f"runs root: {args.root}")
    make(args.only.split(",") if args.only else None, args.root or runs_root(), Path(args.out), args.n_boot,
         args.seed, args.masks)


if __name__ == "__main__":
    main()
