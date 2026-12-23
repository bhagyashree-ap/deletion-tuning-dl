"""Tests for analysis.figures: every figure skips without its inputs, draws from a synthetic results tree with the
plotted numbers equal to the analyses' (F3's strip equal to report_numbers' P4), at its drawn size with no text
under 7 pt (axis and tick labels 8 pt), no mathtext and nothing outside the figure, writes PDF (no timestamp) and
200-dpi PNG; F4 with the shared-start null and F5 per GPU type from train-like runs; F4 from the real released
masks; the label placement (F2's cluster as drawn); figures/make_figures.sh's options."""

import os
import re
import subprocess
import sys
from pathlib import Path

import forensics_synthetic as fsyn
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.transforms import Bbox
from PIL import Image

from analysis import figures, forensics, records, report_numbers, results
from dmask import paths
from dmask import records as drec

REPO = Path(__file__).resolve().parents[2]

matplotlib.use("Agg")

PRINTED_WIDTH = {  # inches: each figure's drawn width (the report prints four: report/sections/results.tex)
    "F1_reproduction": figures.HALF_WIDTH, "F2_gain_vs_longest": figures.HALF_WIDTH,
    "F3_own_minus_others": figures.HALF_WIDTH, "F3_transfer_matrix": figures.TEXT_WIDTH,
    "F4_k_histogram": figures.F4_WIDTH, "F5_noise": figures.TEXT_WIDTH, "F5_noise_t4": figures.TEXT_WIDTH,
    "F6_steps": figures.HALF_WIDTH, "F6_learning_curve": figures.F6B_WIDTH,
}
PLAIN_LOG_LABELS = {"0.01", "0.1", "1", "10", "100", "1k", "10k", "100k", "1M", "10M", "100M"}


@pytest.fixture
def drawn(monkeypatch):
    """Record what each saved figure shows, by file name: panel titles, legend entries (axes and figure legends),
    the axes' texts, every drawn text, the smallest axis or tick label, tick labels, ``check_text``'s problems,
    each figure legend's rows and whether each legend inside a plot clears its data (``legend_clear``)."""
    seen = {}
    real_save = figures.save

    def save(fig, name, out):
        legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None] + list(fig.legends)
        problems = figures.check_text(fig)  # lays the figure out
        axis_texts = [text for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
                      for text in [axis.label, *axis.get_ticklabels()] if text.get_visible() and text.get_text()]
        seen[name] = {"titles": [ax.get_title(loc="left") for ax in fig.axes],
                      "legend": [text.get_text() for legend in legends for text in legend.get_texts()],
                      "texts": [text.get_text() for ax in fig.axes for text in ax.texts],
                      "all": [text.get_text() for text in figures.drawn_texts(fig)],
                      "smallest": min(text.get_fontsize() for text in figures.drawn_texts(fig)),
                      "smallest_axis": min(text.get_fontsize() for text in axis_texts),
                      "xticks": [[t.get_text() for t in ax.get_xticklabels()] for ax in fig.axes],
                      "yticks": [[t.get_text() for t in ax.get_yticklabels()] for ax in fig.axes],
                      "problems": problems,
                      "legend_rows": [-(-len(legend.get_texts()) // legend._ncols) for legend in fig.legends],
                      "legend_clear": [figures.legend_clear(ax, ax.get_legend()) for ax in fig.axes
                                       if ax.get_legend() is not None]}
        return real_save(fig, name, out)

    monkeypatch.setattr(figures, "save", save)
    return seen


def media_box(pdf: bytes) -> tuple[float, float]:
    """Return a one-page PDF's MediaBox width and height (points)."""
    found = re.search(rb"/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+) ?\]", pdf)
    return float(found[1]), float(found[2])


def check_files(made: dict, out: Path) -> None:
    """Each figure writes PDF then PNG per drawing; the PDF has no timestamp and its page is the drawn size; the
    PNG is 200 dpi at that size."""
    for name, files in made.items():
        if not files:
            continue
        stems = list(dict.fromkeys(path.stem for path in files))
        assert files == [out / f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png")], name
        for stem in stems:
            pdf = (out / f"{stem}.pdf").read_bytes()
            assert pdf.startswith(b"%PDF") and b"CreationDate" not in pdf
            width, _ = media_box(pdf)
            assert width == pytest.approx(72 * PRINTED_WIDTH[stem], abs=0.01), stem
            with Image.open(out / f"{stem}.png") as image:
                assert round(image.info["dpi"][0]) == 200
                assert abs(image.size[0] - 200 * PRINTED_WIDTH[stem]) < 1, stem


def check_drawn(drawn: dict) -> None:
    """Nothing prints badly (``check_text``): no text under 7 pt, axis and tick labels 8 pt, no mathtext, nothing
    outside the figure; "category" in every figure text, never "task"; plain log tick labels; figure legends in at
    most two rows."""
    for name, seen in drawn.items():
        assert seen["problems"] == [], name
        assert seen["smallest"] >= figures.MIN_TEXT and seen["smallest_axis"] >= 8, name
        assert not any("task" in text for text in seen["all"]), (name, [t for t in seen["all"] if "task" in t])
        assert all(rows <= 2 for rows in seen["legend_rows"]), name


def test_plain_log_labels():
    values = [0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7]
    assert [figures.plain_log_label(v) for v in values] == ["0.1", "1", "10", "100", "1k", "10k", "100k", "1M",
                                                            "10M"]
    assert figures.minus("-0.43") == "\u22120.43"
    _, labels, ncols = figures.two_rows(list("abcde"), list("abcde"))
    assert ncols == 3 and labels == ["a", "d", "b", "e", "c"]  # read row by row: a b c / d e


def test_every_figure_skips_without_inputs(tmp_path, capsys):
    empty = tmp_path / "runs"
    empty.mkdir()
    made = figures.make(None, empty, tmp_path / "out", n_boot=50, masks_root=tmp_path / "no_masks")
    assert made == dict.fromkeys(figures.FIGURES)
    assert not (tmp_path / "out").exists()
    printed = capsys.readouterr().out
    assert all(f"{name}: skipped" in printed for name in figures.FIGURES)


def test_figures_from_a_synthetic_tree(synthetic_tree, tmp_path, drawn):
    out = tmp_path / "figs"
    made = figures.make(None, synthetic_tree, out, n_boot=200, seed=0, masks_root=tmp_path / "no_masks")
    assert all(made.values())
    check_files(made, out)
    check_drawn(drawn)
    data = out / "data"
    keys = records.exclude_keys("repeats")

    # F1: the bars are the records' macro accuracies; the rules are scored like the models.
    f1 = pd.read_csv(data / "F1_reproduction.csv").set_index("label")
    assert len(f1) == len(figures.F1_ROWS)
    assert f1.loc["base, summed PMI", "macro"] == pytest.approx(
        records.bootstrap_arms({"pmi": records.scored("e-base:base", "pmi", synthetic_tree)}, n_boot=10)["intervals"][
            "pmi"]["estimate"], abs=1e-4)
    assert "released masks" in f1.index and not any("authors'" in label for label in f1.index)
    rec, _ = drec.load(str(synthetic_tree / "e-base" / "eval" / "base"), "plain")
    assert f1.loc["base", "macro"] == pytest.approx(drec.macro_mean(drec.accuracy(rec)), abs=1e-4)
    rules = records.question_context()[1]
    assert f1.loc["longest option", "macro"] == pytest.approx(100 * rules.groupby("task")["longest_char"].mean().mean(),
                                                              abs=1e-4)
    assert (f1["ci_low"] <= f1["macro"]).all() and (f1["macro"] <= f1["ci_high"]).all()
    assert drawn["F1_reproduction"]["titles"] == [""]  # one panel: the caption names it

    # F2: gains over the base model per category; without the repeats where there are any (health and law), as
    # report_numbers' repeats.gain_per_task computes them; circles and diamonds, Spearman's rho with a true minus.
    f2 = pd.read_csv(data / "F2_gain_vs_longest.csv").set_index("task")
    for arm, source in figures.F2_ARMS:
        for exclude, column in ((None, f"gain_{arm}"), (keys, f"gain_{arm}_without_repeats")):
            gain = records.gains(records.task_accuracy(records.scored(source, "plain", synthetic_tree, exclude)),
                                 records.task_accuracy(records.scored("e-base:base", "plain", synthetic_tree,
                                                                      exclude)))
            tasks = list(gain) if exclude is None else ["health", "law"]
            assert f2.loc[tasks, column].to_numpy() == pytest.approx([gain[t] for t in tasks], abs=1e-4), column
        assert f2[f"gain_{arm}_without_repeats"].notna().sum() == 2
    legend = drawn["F2_gain_vs_longest"]["legend"]
    assert legend[0].startswith("released masks, \u03c1 = ") and legend[1].startswith("our DT, \u03c1 = ")
    assert legend[2] == "without repeats (exploratory)"
    assert drawn["F2_gain_vs_longest"]["titles"] == [""]
    assert drawn["F2_gain_vs_longest"]["legend_clear"] == [True]  # the y axis makes room for it
    assert any(text.startswith("computer\nscience") for text in drawn["F2_gain_vs_longest"]["texts"])

    # F3: the matrix is summary.json's; the strip is report_numbers' P4, with and without the repeats.
    f3 = pd.read_csv(data / "F3_transfer_matrix.csv").set_index("mask")
    summary = results.read_json("e-authors-transfer", "summary.json", synthetic_tree)
    matrix = np.array(summary["results"]["authors"]["plain"]["matrix"])
    assert np.allclose(f3.to_numpy(), matrix, atol=1e-4)
    strip = pd.read_csv(data / "F3_own_minus_other.csv").set_index("eval_task")
    assert list(strip.index) == [*paths.TASKS, figures.OVERALL]
    for exclude, suffix in ((None, ""), (keys, "_without_repeats")):
        p4 = report_numbers.p4(report_numbers.Numbers(synthetic_tree, 200, 0, exclude=exclude))
        rows = {**p4["by_eval_task"], figures.OVERALL: p4["diagonal_minus_off_diagonal"]}
        for category, interval in rows.items():
            assert strip.loc[category, [f"{key}{suffix}" for key in figures.INTERVAL]].to_numpy() == pytest.approx(
                [interval[key] for key in figures.INTERVAL], abs=1e-4), (category, suffix)
    assert strip.loc[figures.OVERALL, "estimate"] == pytest.approx(strip["estimate"].iloc[:-1].mean(), abs=1e-3)
    assert drawn["F3_own_minus_others"]["titles"] == [""]
    assert drawn["F3_own_minus_others"]["legend"] == ["all questions", "without repeats (exploratory)"]
    assert [title.split("  ")[0] for title in drawn["F3_transfer_matrix"]["titles"][:2]] == ["a", "b"]

    # F4 (synthetic dt-n0d0 masks only here): counts add up to the weights; plain log tick labels.
    f4 = pd.read_csv(data / "F4_k_histogram.csv")
    assert list(f4.columns) == ["k", "observed_dt", "expected_dt"]
    assert f4["observed_dt"].sum() == pytest.approx(f4["expected_dt"].sum()) == 2 * 32 * 64
    assert drawn["F4_k_histogram"]["titles"] == [""]
    assert set(drawn["F4_k_histogram"]["yticks"][0]) <= PLAIN_LOG_LABELS
    assert drawn["F4_k_histogram"]["legend_clear"] == [True]

    # F5: the 2 x 2 cells are the forensics noise table's; the sparsity rows are run.json's.
    f5 = pd.read_csv(data / "F5_noise_table.csv").set_index("cell")
    cells = forensics.noise_table(synthetic_tree)["cells"]
    for cell, value in cells.items():
        assert f5.loc[cell, "mean_jaccard"] == pytest.approx(value["mean_jaccard"], abs=1e-4)
    sparsity = pd.read_csv(data / "F5_final_sparsity.csv")
    assert set(sparsity["run"]) == set(figures.F5_RUNS)
    run_json = results.read_json("dt-sigma0.02", "run.json", synthetic_tree)
    biology = sparsity[(sparsity["run"] == "dt-sigma0.02") & (sparsity["task"] == "biology")]
    assert biology["final"].item() == pytest.approx(100 * run_json["tasks"]["biology"]["final_sparsity"], abs=1e-4)
    shown = drawn["F5_noise"]
    assert {"\u03c3 = 0.01 (paper)", "\u03c3 = 0 (no noise)"} <= set(shown["yticks"][1])
    assert set(shown["xticks"][1]) <= PLAIN_LOG_LABELS
    assert [title.split("  ")[0] for title in shown["titles"]] == ["a", "b"]

    # F6: steps 0, 100, 200, 300, 400.
    f6 = pd.read_csv(data / "F6_accuracy_steps.csv")
    assert f6["step"].tolist() == [0, 100, 200, 300, 400]


def test_panels_skip_one_by_one(synthetic_tree, tmp_path, drawn):
    """With only dt-n0d0 pulled, F5 draws the sparsity panel alone (half width) and F6 the sparsity panel alone,
    untitled (their captions name them)."""
    root = tmp_path / "runs"
    root.mkdir()
    (root / "dt-n0d0").symlink_to(synthetic_tree / "dt-n0d0", target_is_directory=True)
    out = tmp_path / "figs"
    made = figures.make(["F1", "F3", "F5", "F6"], root, out, n_boot=50)
    assert made["F3"] is None
    assert made["F1"] is not None and made["F5"] is not None and made["F6"] is not None
    assert not (out / "data" / "F5_noise_table.csv").exists()
    assert pd.read_csv(out / "data" / "F5_final_sparsity.csv")["run"].unique().tolist() == ["dt-n0d0"]
    assert not (out / "data" / "F6_accuracy_steps.csv").exists()
    assert drawn["F5_noise"]["titles"] == drawn["F6_steps"]["titles"] == [""]
    assert media_box((out / "F5_noise.pdf").read_bytes())[0] == pytest.approx(72 * figures.HALF_WIDTH, abs=0.01)
    check_drawn(drawn)
    f1 = pd.read_csv(out / "data" / "F1_reproduction.csv")
    assert f1["label"].tolist() == ["chance", "longest option", "DT (noise 0, data 0)"]


def test_place_labels_avoids_overlaps():
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, figures.HALF_HEIGHT))
        xs = np.array([10, 11.5, 13, 14.5, 20, 30, 31])  # a cluster of four close labels, as in F2
        ys = np.array([5, 5.3, 4.8, 5.1, 8, 2, 2.3])
        ax.scatter(xs, ys)
        ax.set_xlim(5, 40)
        ax.set_ylim(0, 10)
        labels = figures.place_labels(ax, xs, ys, [f"category {i}" for i in range(len(xs))])
        renderer = fig.canvas.get_renderer()
        boxes = [figures.text_box(text, renderer) for text in ax.texts]
        assert len(boxes) == len(xs) and labels == list(ax.texts)
        assert all(label.get_fontsize() == figures.LABEL_SIZE for label in labels)
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        frame = ax.get_window_extent(renderer)
        assert all(frame.x0 <= b.x0 and b.x1 <= frame.x1 and frame.y0 <= b.y0 and b.y1 <= frame.y1 for b in boxes)
        assert labels[4].arrow_patch is None  # room next to a lone point: no leader line
        plt.close(fig)


def dot_boxes(fig, ax, points) -> list[Bbox]:
    """Return the areas the points' markers cover (``DOT_RADIUS`` around each, display space)."""
    radius = figures.DOT_RADIUS * fig.dpi / 72
    return [Bbox.from_extents(cx - radius, cy - radius, cx + radius, cy + radius)
            for cx, cy in ax.transData.transform(np.asarray(points, dtype=float).reshape(-1, 2))]


def crossing_leaders(ax, labels, boxes) -> list[tuple[str, str]]:
    """Return the pairs of labels whose leader lines (label centre to point, display space) cross."""
    lines = [(label.get_text(), np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]),
              ax.transData.transform(label.xy)) for label, box in zip(labels, boxes, strict=True)
             if label.arrow_patch is not None]
    return [(a, b) for i, (a, p, q) in enumerate(lines) for b, r, s in lines[i + 1:]
            if figures.segments_cross(p, q, r, s)]


def check_labels(fig, ax, labels, avoid=(), keep_out=()):
    """Every label LABEL_PAD clear of the other labels, the other labelled points, the points in ``avoid`` and the
    boxes in ``keep_out``, and off its own point (and any other drawn at the same place); no leader lines crossing.
    """
    renderer = fig.canvas.get_renderer()
    boxes = [figures.text_box(label, renderer) for label in labels]  # the text without its leader line
    dots = dot_boxes(fig, ax, [label.xy for label in labels] + list(avoid))
    gap = 0.99 * figures.LABEL_PAD * fig.dpi / 72
    for i, box in enumerate(boxes):
        own = [j for j, dot in enumerate(dots) if np.allclose(dot.extents, dots[i].extents)]
        assert not any(box.padded(gap).overlaps(other) for other in boxes[i + 1:]), i  # never touching
        assert not any(box.padded(gap).overlaps(dot) for j, dot in enumerate(dots) if j not in own), i
        assert not any(box.overlaps(dots[j]) for j in own), i
        assert not any(box.padded(gap).overlaps(Bbox(other)) for other in keep_out), i
    assert crossing_leaders(ax, labels, boxes) == []


def test_place_labels_keeps_a_gap_and_draws_leader_lines_when_crowded(capsys):
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, figures.HALF_HEIGHT))
        # ten points about 8 pt apart (labels are about 33 pt long), two more to keep clear, and a lone point
        xs = [16 + 1.5 * i for i in range(10)] + [35.0]
        ys = [5 + 0.4 * (i % 3) for i in range(10)] + [2.0]
        avoid = [(18.0, 4.0), (25.0, 6.4)]
        ax.set_xlim(5, 40)
        ax.set_ylim(0, 10)
        labels = figures.place_labels(ax, xs, ys, [f"category {i}" for i in range(len(xs))], avoid=avoid)
        check_labels(fig, ax, labels, avoid)
        assert sum(label.arrow_patch is not None for label in labels) >= 3  # the crowd needs leader lines
        assert labels[-1].arrow_patch is None  # the lone point keeps its label next to it
        assert "no free position" not in capsys.readouterr().out
        plt.close(fig)


def test_place_labels_keeps_out_of_boxes_and_off_lines():
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, figures.HALF_HEIGHT))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        figures.freeze_layout(fig)
        line = ax.transData.transform([(5.6, 0.5), (5.6, 9.5)])  # a vertical line just right of the point
        pt = fig.dpi / 72
        keep_out = [Bbox.from_extents(line[0, 0] - 0.5 * pt, line[0, 1], line[0, 0] + 0.5 * pt, line[1, 1]),
                    ax.transData.transform_bbox(Bbox.from_extents(0.2, 4.0, 4.6, 6.0))]  # and a box on its left
        labels = figures.place_labels(ax, [5.0], [5.0], ["a long category"], keep_out=keep_out, segments=[line])
        check_labels(fig, ax, labels, keep_out=keep_out)
        box = figures.text_box(labels[0], fig.canvas.get_renderer())
        assert box.y0 > 6.0 or box.y1 < 4.0 or box.x0 > line[0, 0]  # above, below or right of the line
        plt.close(fig)


def test_merge_overlapping():
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, figures.HALF_HEIGHT))
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 10)
        figures.freeze_layout(fig)
        xs, ys = [15.5, 14.9, 30.0], [5.2, 5.6, 5.0]  # the first two about 3 pt apart
        label_x, label_y, texts, merged = figures.merge_overlapping(ax, xs, ys, ["other", "business", "lone"])
        assert texts == ["business, other", "lone"]  # in x order
        assert label_x == pytest.approx([15.2, 30.0]) and label_y == pytest.approx([5.4, 5.0])
        assert merged == [(14.9, 5.6), (15.5, 5.2)]
        plt.close(fig)


# F2 on 2026-12-21 (longest-option rate, released masks' gain, our DT's gain; health and law also without the
# repeated questions): the cluster around (10-23, 1-15) is where labels, leader lines and connectors compete
F2_POINTS = {"biology": (43.74, 8.33, 7.78), "business": (14.88, 5.56, 7.07), "chemistry": (17.05, 3.89, 3.89),
             "computer science": (15.18, 12.62, 7.77), "economics": (21.94, 6.64, 6.16),
             "engineering": (22.12, 1.65, 1.23), "health": (11.98, 24.88, 24.88), "history": (13.69, 8.33, 9.38),
             "law": (18.48, 14.49, 15.22), "math": (10.73, 13.02, 12.43), "other": (15.54, 5.19, 6.49),
             "philosophy": (20.64, 9.6, 5.6), "physics": (16.67, 8.31, 9.23), "psychology": (37.51, 5.5, 6.5)}
F2_WITHOUT_REPEATS = {"health": (7.55, 7.55), "law": (3.04, 3.91)}


def test_f2_labels_as_drawn(capsys):
    table = pd.DataFrame([{"task": task, "longest_rate": rate, "gain_authors": released, "gain_dt": dt,
                           "gain_authors_without_repeats": F2_WITHOUT_REPEATS.get(task, (np.nan, np.nan))[0],
                           "gain_dt_without_repeats": F2_WITHOUT_REPEATS.get(task, (np.nan, np.nan))[1]}
                          for task, (rate, released, dt) in F2_POINTS.items()])
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, figures.HALF_HEIGHT), layout="constrained")
        labels = figures.draw_gains(ax, table, {"authors": -0.43, "dt": -0.54})
        assert "no free position" not in capsys.readouterr().out
        texts = [label.get_text() for label in labels]
        assert "business, other" in texts and "computer\nscience" in texts and len(texts) == 13
        renderer = fig.canvas.get_renderer()
        pt = fig.dpi / 72
        rows = table.set_index("task")
        avoid = [*zip(rows["longest_rate"], rows["gain_dt"], strict=True),
                 *[(rows.loc[t, "longest_rate"], value) for t, pair in F2_WITHOUT_REPEATS.items() for value in pair],
                 *[(rows.loc[t, "longest_rate"], rows.loc[t, "gain_authors"]) for t in ("business", "other")]]
        connectors = [ax.transData.transform([(rows.loc[t, "longest_rate"], rows.loc[t, "gain_authors"]),
                                              (rows.loc[t, "longest_rate"], pair[0])])
                      for t, pair in F2_WITHOUT_REPEATS.items()]
        keep_out = [ax.get_legend().get_window_extent(renderer)]
        keep_out += [Bbox.from_extents(a[0] - 0.5 * pt, b[1], a[0] + 0.5 * pt, a[1]) for a, b in connectors]
        check_labels(fig, ax, labels, avoid, keep_out)
        assert figures.check_text(fig) == []
        plt.close(fig)


def test_segments_cross():
    assert figures.segments_cross((0, 0), (2, 2), (0, 2), (2, 0))
    assert not figures.segments_cross((0, 0), (1, 1), (2, 0), (3, 1))  # apart
    assert not figures.segments_cross((0, 0), (1, 0), (1, 0), (1, 1))  # touching at an end
    assert not figures.segments_cross((0, 0), (1, 1), (np.nan, 0), (0, 1))  # no line
    many = figures.segments_cross(np.array([[0, 0], [0, 0]]), np.array([[2, 2], [0.5, 0.5]]), (0, 2), (2, 0))
    assert many.tolist() == [True, False]  # the second ends before the other line


def test_check_text_finds_what_prints_badly():
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(figsize=(figures.HALF_WIDTH, 2.0), layout="constrained")
        ax.set_xlabel("fine")
        assert figures.check_text(fig) == []
        fig.set_layout_engine("none")  # keeps that layout
        ax.annotate("tiny", (0.5, 0.5), fontsize=6)
        ax.set_title("$10^3$")
        ax.annotate("far away", (0.5, 0.5), xytext=(400, 0), textcoords="offset points")
        problems = figures.check_text(fig)
        assert "6 pt text 'tiny'" in problems and "mathtext '$10^3$'" in problems
        assert any(problem.endswith("reaches outside the figure") for problem in problems)
        plt.close(fig)


@pytest.mark.slow
def test_f4_from_the_released_masks(authors_masks_root, tmp_path, drawn):
    files = figures.fig4_k_histogram(root=tmp_path / "runs", out=tmp_path, masks_root=authors_masks_root)
    assert files is not None and all(path.stat().st_size > 0 for path in files)
    table = pd.read_csv(tmp_path / "data" / "F4_k_histogram.csv").set_index("k")
    assert table.loc[14, "observed_authors"] == 127_669
    assert table.loc[1, "observed_authors"] == 8_451_581
    assert table.loc[2, "observed_authors"] == 2_705_267
    assert table["observed_authors"].sum() == 16 * 8192 * 2048
    assert table.loc[1, "expected_authors"] == pytest.approx(28_588_178.5, abs=1)
    assert drawn["F4_k_histogram"]["yticks"][0] == ["1", "10", "100", "1k", "10k", "100k", "1M", "10M"]
    check_drawn(drawn)


@pytest.fixture(scope="module")
def dt_tree(tmp_path_factory):
    """Train-like DT runs (A100 and -t4, partial runs included) and 14 released masks of the same shapes."""
    return fsyn.build_tree(tmp_path_factory.mktemp("dt_tree"))


def test_f4_and_f5_with_the_nulls_and_both_gpus(dt_tree, tmp_path, drawn):
    runs, released = dt_tree
    out = tmp_path / "figs"
    made = figures.make(["F4", "F5"], runs, out, masks_root=released)
    assert made["F4"] == [out / "F4_k_histogram.pdf", out / "F4_k_histogram.png"]
    assert made["F5"] == [out / "F5_noise.pdf", out / "F5_noise.png", out / "F5_noise_t4.pdf", out / "F5_noise_t4.png"]
    check_files(made, out)
    check_drawn(drawn)
    f4 = pd.read_csv(out / "data" / "F4_k_histogram.csv")
    assert list(f4.columns) == ["k", "observed_authors", "expected_authors", "observed_dt", "expected_dt",
                                "expected_shared_start", "expected_shared_start_scaled"]
    null = forensics.cached_shared_start_null("dt-n0d0", runs, out / "data", released=released)
    assert np.allclose(f4["expected_shared_start"], null["expected"])
    assert np.allclose(f4["expected_shared_start_scaled"], null["scaled"]["expected"])
    assert f4["observed_authors"].sum() == f4["observed_dt"].sum() == pytest.approx(f4["expected_shared_start"].sum())
    # next to the released masks: the null scaled to them, named in a short legend; the k = M count names its masks
    assert drawn["F4_k_histogram"]["legend"] == ["released masks", "our DT (dt-n0d0)", "independent masks",
                                                 "shared start, scaled (exploratory)"]
    assert any(text.startswith("released masks: ") for text in drawn["F4_k_histogram"]["texts"])
    assert set(drawn["F4_k_histogram"]["yticks"][0]) <= PLAIN_LOG_LABELS
    assert drawn["F4_k_histogram"]["legend_clear"] == [True]
    t4 = drawn["F5_noise_t4"]
    assert [title.split("  ")[0] for title in t4["titles"]] == ["a", "b"]
    assert not any("logit" in entry for entry in t4["legend"])  # no predicted logit distances (crosses)
    assert {"category", "mean of the categories", "start (mean initial)", "released masks' range",
            "P5: noise-driven"} <= set(t4["legend"])
    table = pd.read_csv(out / "data" / "F5_noise_table_t4.csv").set_index("cell")
    cells = forensics.noise_table(runs, suffix="-t4", masks_root=released)["cells"]
    for cell in ("same_task_same_noise", "diff_task_same_noise", "same_task_released", "diff_task_released"):
        assert table.loc[cell, "mean_jaccard"] == pytest.approx(cells[cell]["mean_jaccard"], abs=1e-4)
    assert table.loc["same_task_same_noise", "runs"] == "dt-n0d0-t4 vs dt-n0d0-rep-t4"
    assert pd.isna(table.loc["same_task_diff_noise", "mean_jaccard"])
    assert {"same\ncategory", "different\ncategory"} == set(t4["yticks"][0])
    sparsity = pd.read_csv(out / "data" / "F5_final_sparsity_t4.csv")
    assert set(sparsity["run"]) == {"dt-n0d0-t4", "dt-sigma0.005-t4", "dt-randpos-t4", "dt-keepall-t4"}
    assert (sparsity["run"] == "dt-keepall-t4").sum() == 3
    assert "predicted_logit_distance" not in sparsity
    assert "keep-all start (3 categories)" in t4["yticks"][1]
    a100 = pd.read_csv(out / "data" / "F5_final_sparsity.csv")
    assert set(a100["run"]) == {"dt-n0d0", "dt-nonoise"}


def test_make_figures_sh_options(tmp_path):
    script = REPO / "figures" / "make_figures.sh"
    env = {**os.environ, "DL3_RESULTS": str(tmp_path / "results"), "DL3_DATA": str(tmp_path / "data"),
           "PYTHON": sys.executable}  # the interpreter running the tests, not whichever python3 the PATH finds
    env.pop("DL3_FIGURES_OUT", None)
    shown = subprocess.run([str(script), "--help"], capture_output=True, text=True, env=env, check=True)
    assert "--out" in shown.stdout and "set -euo" not in shown.stdout
    dry = subprocess.run([str(script), "--dry-run", "--out", "relative/figs"], capture_output=True, text=True,
                         env=env, cwd=tmp_path, check=True)
    assert f"--out {tmp_path}/relative/figs/data" in dry.stderr
    assert f"analysis.figures --root {tmp_path}/results/runs --out {tmp_path}/relative/figs" in dry.stderr
    assert not (tmp_path / "relative").exists()
    from_env = subprocess.run([str(script), "--dry-run"], capture_output=True, text=True, cwd=tmp_path,
                              env={**env, "DL3_FIGURES_OUT": str(tmp_path / "env_out")}, check=True)
    assert f"--out {tmp_path}/env_out/data" in from_env.stderr
    wrong = subprocess.run([str(script), "--bogus"], capture_output=True, text=True, env=env, check=False)
    assert wrong.returncode == 2 and "unknown option" in wrong.stderr
