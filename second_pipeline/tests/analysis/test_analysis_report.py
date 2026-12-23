"""Tests for analysis.report_numbers and analysis.plan: nothing is invented when runs are missing, and on a synthetic
results tree (A100 runs, their T4 copies and a partial run) every number equals the one computed directly from the
records, masks and run.json files; partial runs are flagged, GPUs are only compared in the A100-vs-T4 rows. On the
forensics tree (regenerable initial logits, released masks) the mask forensics equal ``analysis.forensics``'s and
carry their basis (pre-registered or exploratory). The numbers added in review (``analysis.review``, stored under
``review``) equal the same direct computations on both trees."""

import json
import math
import re
from statistics import NormalDist

import forensics_synthetic as fsyn
import numpy as np
import pandas as pd
import pytest

from analysis import (
    forensics,
    plan,
    questions,
    records,
    report_numbers,
    results,
    review,
    shortcut,
    stats,
)
from analysis import local_path, portable_path
from dmask import paths
from dmask import records as drec


def all_values(obj):
    """Yield every leaf of a nested dict / list."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from all_values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from all_values(value)
    else:
        yield obj


def test_plan_constants(parquet_rows):
    assert plan.PAPER_DT_FFT_GAP == 1.65
    assert plan.DT_TRAINABLE == 268_435_456
    config = {"hidden_size": 2048, "intermediate_size": 8192, "num_hidden_layers": 16, "num_attention_heads": 32,
              "num_key_value_heads": 8, "vocab_size": 128256, "tie_word_embeddings": True, "head_dim": 64}
    assert plan.llama_parameters(config) == plan.LLAMA_3_2_1B
    assert plan.llama_parameters({**config, "tie_word_embeddings": False}) == plan.LLAMA_3_2_1B + 128256 * 2048
    assert plan.in_range(0.1, (None, 0.2)) and not plan.in_range(0.3, (None, 0.2))
    assert plan.in_range(5.0, (2.0, None)) and plan.in_range(0.35, (0.3, 0.4)) and not plan.in_range(0.41, (0.3, 0.4))
    initial = plan.INITIAL_SPARSITY
    assert initial == pytest.approx(100 * ((1 / 2048) * 0.99865 + (1 - 1 / 2048) * 0.00135), abs=5e-4)
    released = plan.RELEASED_RANGE
    assert released[0] <= 0.7508 and released[1] >= 0.9822  # the released masks' measured range (forensics)


def macro_of(root, source: str, scoring: str = "plain", exclude=None) -> float:
    """The macro accuracy of a record source computed directly (records.scored, per-task means)."""
    return records.macro(records.task_accuracy(records.scored(source, scoring, root, exclude)))


def check_difference(entry: dict, root, a, b, exclude, n_questions: int) -> None:
    """A paired difference a - b equals the difference of the two macros computed directly, each arm (``source`` or
    ``(source, scoring)``) on the same questions: without the repeats (``exclude``) both arms are restricted."""
    (source_a, scoring_a), (source_b, scoring_b) = report_numbers.arm(a), report_numbers.arm(b)
    macro_a, macro_b = macro_of(root, source_a, scoring_a, exclude), macro_of(root, source_b, scoring_b, exclude)
    assert (entry["a"], entry["b"]) == (report_numbers.name(a), report_numbers.name(b))
    assert entry["a_macro"] == pytest.approx(macro_a) and entry["b_macro"] == pytest.approx(macro_b)
    assert entry["estimate"] == pytest.approx(macro_a - macro_b)
    assert entry["n_questions"] == n_questions and entry["ci_low"] < entry["ci_high"]


def markdown_tables(text: str) -> list[list[str]]:
    """The Markdown tables of a text, each as its lines."""
    tables, current = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    return tables


def test_nothing_is_invented_without_runs(tmp_path, context):
    root = tmp_path / "runs"
    root.mkdir()
    report = report_numbers.collect(root, tmp_path / "no_masks", n_boot=50, seeds=(0,))
    assert not any(entry["present"] for entry in report["status"])
    assert report["released_masks"] == {"missing": [f"released masks under {tmp_path / 'no_masks'}"]}
    assert report["accuracy"]["sources"] == {} and report["runs"] == {}
    assert report["accuracy"]["missing_sources"] == list(report_numbers.record_sources(root))
    p = report["predictions"]
    assert p["P1"]["authors_masks"] == {"missing": ["e-authors:authors"]}
    assert p["P1"]["dt_seeds"] == {"missing": ["all runs"]}
    assert p["P2"]["bos_share_of_dt_n0d0_gain"] == {"missing": ["e-base:base (bos)", "dt-n0d0", "e-base:base"]}
    assert p["P4"] == {"missing": ["e-authors-transfer:authors"]}
    assert "missing" in p["P5"]["cells"]
    assert all(value == {"missing": [run]} for run, value in p["P5"]["sparsity"].items())
    assert all("missing" in value for value in p["P6"].values())
    assert report["dt_runs"]["runs"] == {} and report["compute"]["runs"] == {}
    assert report["dt_runs"]["by_gpu"] == {} and report["dt_runs"]["gpu_comparisons"] == []
    assert "missing" in report["dt_runs"]["shared_start_null"]
    assert "missing" in p["P5"]["t4_cells"] and "missing" in p["P5"]["pattern"]
    assert all(entry == {"missing": [results.on_hardware("dt-n0d0", gpu)]}
               for gpu, per_gpu in p["P5"]["released_ratios"].items() for entry in per_gpu.values())
    assert report["compute"]["by_method"] == {} and report["compute"]["total_gpu_hours"] == {"A100": 0, "T4": 0}
    assert all("missing" in value for value in report["failure_cases"].values())
    # Every verdict is "not run" and names what it needs; the repeats are counted from the data alone.
    assert report["verdicts"] and all(row["verdict"].startswith("not run (") for row in report["verdicts"])
    # P5's sparsity rows take their basis and ranges from the plan, pulled or not: none for the runs without a
    # predicted range, dt-n0d0 checked against the released masks' range.
    sparsity_rows = {row["claim"].split(":")[0]: row for row in report["verdicts"]
                     if row["prediction"] == "P5" and "final sparsity" in row["claim"]}
    assert set(sparsity_rows) == {results.on_hardware(run, gpu) for gpu in report_numbers.GPUS
                                  for run in ("dt-n0d0", *plan.PREDICTED_SPARSITY)}
    for run, row in sparsity_rows.items():
        if results.base_name(run) == "dt-n0d0":
            assert row["basis"] == report_numbers.SPARSITY_CHECK and row["claim"].endswith("the released masks' range")
            assert row["threshold"] == "released masks' range 0.750-0.990%"
        else:
            assert row["basis"] == report_numbers.PRE_REGISTERED and row["claim"].endswith("a predicted range")
            assert row["threshold"] != "-"
        assert row["verdict"] == f"not run ({run})"
    assert all(row["without_repeats"] is None or row["without_repeats"]["verdict"].startswith("not run (")
               for row in report["verdicts"])
    assert report["repeats"]["counts"]["repeats"]["n"] == 92
    assert all("missing" in value for value in report["repeats"]["accuracy_on_repeats"].values())
    assert report["repeats"]["gain_per_task"] == {}
    assert all("missing" in value for value in all_dicts(report["variants"]))
    assert set(report["variants"]["seed_runs"]) == {"A100"}  # the run list's seed runs; no T4 copy is planned
    assert set(report["variants"]["seed_runs"]["A100"]) == set(report_numbers.SEED_RUNS)
    # The review items computed from records name what they miss; nothing is counted without records.
    rv = report["review"]
    for key in ("dt_seeds", "fft_seeds"):
        for which in review.WHICH:
            assert rv[key][which]["spread"] == {"missing": ["all runs"]}
            assert rv[key][which]["not_in_spread"] == rv[key]["runs"]
            assert all(value == {"missing": [run]} for run, value in rv[key][which]["accuracy"].items())
            assert all("missing" in value for value in rv[key][which]["minus_reference"].values())
    for which in review.WHICH:
        assert all("missing" in value for value in rv["dt_minus_fft_by_data_seed"][which].values())
        assert rv["other_masks"][which] == {"missing": ["e-authors-transfer:authors", "e-base:base"]}
    assert "missing" in rv["other_masks"]["decomposition"]
    assert all("missing" in value for value in all_dicts(rv["scorings"]["models"]))
    assert rv["repeats_by_run"]["sources"] == {} and rv["repeats_by_run"]["partial"] == []
    assert rv["repeats_by_run"]["n_repeats"] == 92
    assert all("missing" in value for value in all_dicts(report["steps"]))
    # Model numbers are missing; what is left comes from the data (rules) and the plan (thresholds, parameters).
    rules = report["rules"]["seeds"][0]["macro"]
    assert rules["longest_char_index"] == pytest.approx(19.97, abs=0.005)
    assert rules["chance"] == pytest.approx(11.28, abs=0.005)
    written = report_numbers.write(report, tmp_path / "out")
    text = written[1].read_text()
    assert not re.search(r"\bnan\b", text.lower())
    assert text.count("missing") > 30
    # Record sources of runs that are not pulled are "not run" in the accuracy table, not "missing".
    not_run = {line.split(" | ")[0][2:] for line in text.splitlines() if line.endswith(" | - | - | not run | - |")}
    assert set(report["accuracy"]["missing_sources"]) <= not_run
    assert json.loads(written[0].read_text())["accuracy"]["sources"] == {}


def all_dicts(obj):
    """Yield the innermost dicts (those without dict values) of a nested dict."""
    if isinstance(obj, dict) and not any(isinstance(value, dict) for value in obj.values()):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from all_dicts(value)


@pytest.fixture(scope="module")
def synthetic_report(synthetic_tree_t4, tmp_path_factory):
    """report_numbers on the synthetic tree with T4 runs (released masks skipped; they have their own slow tests)."""
    return report_numbers.collect(synthetic_tree_t4, tmp_path_factory.mktemp("none"), n_boot=300, seed=0,
                                  seeds=(0,))


def own_scores(root, source: str, scoring: str = "plain") -> pd.DataFrame:
    """The own-block choices of a record source, as records.scored returns them."""
    return records.own(records.scored(source, scoring, root))


def test_accuracy_section_equals_dmask(synthetic_report, synthetic_tree_t4):
    synthetic_tree = synthetic_tree_t4
    acc = synthetic_report["accuracy"]
    assert acc["missing_sources"] == []
    for source, run, setting in (("e-base:base", "e-base", "base"), ("dt-n0d0", "dt-n0d0", None)):
        folder = synthetic_tree / run / "eval" / (setting or "")
        for variant in ("plain", "bos"):
            rec, _ = drec.load(str(folder), variant)
            value = acc["sources"][source]["scorings"][variant]
            assert value["macro"] == pytest.approx(drec.macro_mean(drec.accuracy(rec)), abs=1e-9)
            assert value["ci_low"] < value["macro"] < value["ci_high"]
        plain, _ = drec.load(str(folder), "plain")
        null, _ = drec.load(str(folder), "null")
        pmi = acc["sources"][source]["scorings"]["pmi"]["macro"]
        assert pmi == pytest.approx(drec.macro_mean(drec.pmi_accuracy(plain, null)), abs=1e-9)
    rule = acc["rules"]["longest_char"]
    assert rule["estimate"] == pytest.approx(shortcut.summarize(records.question_context()[1]).loc["macro",
                                                                                                  "longest_char"])
    # The exploratory scorings are flagged; the pre-registered ones are not.
    scorings = acc["sources"]["e-base:base"]["scorings"]
    assert set(scorings) == set(records.SCORINGS)
    assert {s for s, v in scorings.items() if v["exploratory"]} == {"plain_sum", "pmi_token", "bos_pmi_token"}
    assert scorings["plain_sum"]["macro"] == pytest.approx(macro_of(synthetic_tree, "e-base:base", "plain_sum"))
    assert acc["sources"]["e-base-t4:base"]["hardware"] == "T4" and acc["sources"]["e-base:base"]["hardware"] == "A100"


def test_predictions_equal_direct_computations(synthetic_report, synthetic_tree_t4):
    synthetic_tree = synthetic_tree_t4
    p = synthetic_report["predictions"]
    macro = {source: synthetic_report["accuracy"]["sources"][source]["scorings"]["plain"]["macro"]
             for source in ("e-base:base", "e-authors:authors", "dt-n0d0", "dt-shufq", "fft-lr3e-6-d0")}
    bos = synthetic_report["accuracy"]["sources"]["e-base:base"]["scorings"]["bos"]["macro"]

    authors = p["P1"]["authors_masks"]
    assert authors["minus_target"] == pytest.approx(macro["e-authors:authors"] - 18.62)
    assert authors["within_tolerance"] == (abs(macro["e-authors:authors"] - 18.62) <= 0.5)
    seeds = [synthetic_report["accuracy"]["sources"][run]["scorings"]["plain"]["macro"]
             for run in report_numbers.DT_SEEDS]
    assert p["P1"]["dt_seeds"]["mean"] == pytest.approx(np.mean(seeds))
    assert p["P1"]["dt_seeds"]["sd"] == pytest.approx(np.std(seeds, ddof=1))

    share = p["P2"]["bos_share_of_dt_n0d0_gain"]
    expected = (bos - macro["e-base:base"]) / (macro["dt-n0d0"] - macro["e-base:base"])
    assert share["fraction"] == pytest.approx(expected)
    assert share["meets_threshold"] == (expected >= 0.5)
    assert share["ci_low"] <= share["fraction"] <= share["ci_high"]

    shufq = p["P3"]["shufq_share_of_dt_gain"]
    assert shufq["fraction"] == pytest.approx((macro["dt-shufq"] - macro["e-base:base"])
                                              / (macro["dt-n0d0"] - macro["e-base:base"]))

    # The strictly-shorter subset: per-category accuracy difference on those questions, averaged over categories.
    rules = records.question_context()[1]
    shorter = rules[rules["rel_char"] == "shorter"].rename(columns={"task_index": "eval_task"})[["eval_task",
                                                                                                "test_idx"]]
    per_task = []
    for source in ("dt-n0d0", "e-base:base"):
        table = own_scores(synthetic_tree, source).merge(shorter, on=["eval_task", "test_idx"])
        per_task.append(100 * table.groupby("eval_task")["correct"].mean())
    gain = p["P3"]["dt_n0d0"]
    assert gain["shorter_char"]["estimate"] == pytest.approx((per_task[0] - per_task[1]).mean())
    assert gain["overall"]["estimate"] == pytest.approx(macro["dt-n0d0"] - macro["e-base:base"])
    ratio = gain["shorter_char"]["estimate"] / gain["overall"]["estimate"]
    assert gain["shorter_share_of_gain_char"] == {"ratio": pytest.approx(ratio), "meets_threshold": ratio < 1 / 3}
    assert gain["spearman_gain_vs_longest_rate"]["n"] == 14

    transfer = records.transfer_summary(records.scored("e-authors-transfer:authors", "plain", synthetic_tree),
                                        n_boot=300, seed=0)
    assert p["P4"]["diagonal_minus_off_diagonal"]["estimate"] == pytest.approx(transfer["overall"]["estimate"])

    cells = forensics.noise_table(synthetic_tree)["cells"]
    for cell, value in p["P5"]["cells"].items():
        assert value["mean_jaccard"] == pytest.approx(cells[cell]["mean_jaccard"])
    nonoise = p["P5"]["sparsity"]["dt-nonoise"]
    final = forensics.run_sparsity("dt-nonoise", synthetic_tree)["final"].mean()
    assert nonoise["final_mean"] == pytest.approx(final)
    assert nonoise["noise-driven"]["mean_in_range"] == (final <= 0.2)

    core = p["P6"]["core_only_minus_base"]
    assert core["within_tolerance"] == (abs(core["estimate"]) <= 1)
    gap = p["P7"]["dt_minus_fft_lr3e-6"]
    assert gap["estimate"] == pytest.approx(macro["dt-n0d0"] - macro["fft-lr3e-6-d0"])
    assert set(p["P7"]["dt_minus_each_fft_run"]) == set(report_numbers.FFT_RUNS)
    for run, entry in p["P7"]["dt_minus_each_fft_run"].items():
        assert entry["estimate"] == pytest.approx(macro["dt-n0d0"] - macro_of(synthetic_tree, run))
    fft = [macro_of(synthetic_tree, run) for run in report_numbers.FFT_SEEDS]
    assert p["P7"]["fft_lr3e-6_seeds"]["mean"] == pytest.approx(np.mean(fft))
    assert p["P7"]["fft_lr3e-6_seeds"]["sd"] == pytest.approx(np.std(fft, ddof=1))
    assert p["P7"]["fft_lr1e-5"]["macro"] == pytest.approx(macro_of(synthetic_tree, "fft-lr1e-5-d0"))

    # P2 and P3 for FFT too; P3's gains under every other scoring, the exploratory ones flagged.
    fft_share = p["P2"]["bos_share_of_fft_lr3e-6_d0_gain"]
    assert fft_share["fraction"] == pytest.approx((bos - macro["e-base:base"])
                                                  / (macro["fft-lr3e-6-d0"] - macro["e-base:base"]))
    for scoring, spec in records.SCORINGS.items():
        if scoring != "plain":
            entry = gain[f"gain_{scoring}"]
            assert entry["exploratory"] == spec.exploratory
            assert entry["estimate"] == pytest.approx(macro_of(synthetic_tree, "dt-n0d0", scoring)
                                                      - macro_of(synthetic_tree, "e-base:base", scoring))
    longest = p["P3"]["chose_longest"]["dt_n0d0"]["pmi_token"]
    assert longest == records.longest_agreement(records.scored("dt-n0d0", "pmi_token", synthetic_tree), "char")

    # P6: every part of the released masks against the base model and against the full masks.
    for transform in report_numbers.TRANSFORMS:
        part = macro_of(synthetic_tree, f"e-authors-parts:authors/{transform}")
        assert p["P6"][f"{transform}_minus_base"]["estimate"] == pytest.approx(part - macro["e-base:base"])
        assert p["P6"][f"{transform}_minus_authors_masks"]["estimate"] == pytest.approx(
            part - macro["e-authors:authors"])


def test_t4_runs_and_variants(synthetic_report, synthetic_tree_t4):
    """T4 runs are compared with T4 runs (gains over e-base-t4, variants minus dt-n0d0-t4), A100 with A100, and the
    two GPUs only in the A100-vs-T4 rows."""
    root = synthetic_tree_t4
    m = {source: macro_of(root, source) for source in
         ("e-base:base", "e-authors:authors", "dt-n0d0", "dt-n0d0-rep", "e-base-t4:base", "e-authors-t4:authors",
          "dt-n0d0-t4", "dt-n0d0-rep-t4", "dt-nonoise-t4", "e-base-oldpq-t4:base", "e-authors-oldpq-t4:authors")}
    runs = synthetic_report["runs"]
    assert runs["dt-n0d0-t4"]["baseline"] == "e-base-t4:base" and runs["dt-n0d0"]["baseline"] == "e-base:base"
    assert runs["dt-n0d0-t4"]["gain"]["estimate"] == pytest.approx(m["dt-n0d0-t4"] - m["e-base-t4:base"])
    assert runs["e-authors-oldpq-t4:authors"]["baseline"] == "e-base-oldpq-t4:base"
    assert runs["e-authors-oldpq-t4:authors"]["gain"]["estimate"] == pytest.approx(
        m["e-authors-oldpq-t4:authors"] - m["e-base-oldpq-t4:base"])
    assert "gain" not in runs["e-base:base"] and "gain" not in runs["e-base-t4:base"]
    assert runs["dt-n0d0-t4"]["hardware"] == "T4" and runs["dt-n0d0"]["hardware"] == "A100"

    variants = synthetic_report["variants"]
    nonoise = variants["init_variants"]["T4"]["dt-nonoise-t4"]
    assert nonoise["accuracy"]["macro"] == pytest.approx(m["dt-nonoise-t4"])
    assert nonoise["minus_dt_n0d0"]["estimate"] == pytest.approx(m["dt-nonoise-t4"] - m["dt-n0d0-t4"])
    assert set(variants["init_variants"]["A100"]) == set(report_numbers.INIT_VARIANTS)
    assert variants["repeat_floor"]["T4"]["estimate"] == pytest.approx(m["dt-n0d0-rep-t4"] - m["dt-n0d0-t4"])
    # the gain over the T4 base model, and the option-only scoring (accuracy, minus dt-n0d0-t4)
    assert nonoise["gain_over_base"]["estimate"] == pytest.approx(m["dt-nonoise-t4"] - m["e-base-t4:base"])
    option = {run: macro_of(root, run, "option_only") for run in ("dt-nonoise-t4", "dt-n0d0-t4")}
    assert nonoise["option_only"]["macro"] == pytest.approx(option["dt-nonoise-t4"])
    assert nonoise["option_only_minus_dt_n0d0"]["estimate"] == pytest.approx(option["dt-nonoise-t4"]
                                                                             - option["dt-n0d0-t4"])
    reference = variants["reference"]["T4"]
    assert reference["run"] == "dt-n0d0-t4" and reference["base"] == "e-base-t4:base"
    assert reference["gain_over_base"]["estimate"] == pytest.approx(m["dt-n0d0-t4"] - m["e-base-t4:base"])
    assert "minus_dt_n0d0" not in reference
    assert variants["repeat"]["T4"]["minus_dt_n0d0"]["estimate"] == pytest.approx(
        variants["repeat_floor"]["T4"]["estimate"])
    assert variants["repeat_floor"]["A100"]["estimate"] == pytest.approx(m["dt-n0d0-rep"] - m["dt-n0d0"])
    for label, source in (("base", "e-base:base"), ("authors_masks", "e-authors:authors"), ("dt_n0d0", "dt-n0d0")):
        t4 = results.on_hardware(source, "T4")
        assert variants["a100_minus_t4"][label]["estimate"] == pytest.approx(m[source] - m[t4])

    p = synthetic_report["predictions"]
    assert p["P1"]["dt_n0d0_t4"]["minus_target"] == pytest.approx(m["dt-n0d0-t4"] - 18.62)
    assert p["P6"]["paper_init_minus_sigma0_t4"]["estimate"] == pytest.approx(m["dt-n0d0-t4"] - m["dt-nonoise-t4"])
    sparsity = forensics.run_sparsity("dt-nonoise-t4", root)["final"].mean()
    assert p["P5"]["sparsity"]["dt-nonoise-t4"]["final_mean"] == pytest.approx(sparsity)
    assert set(p["P5"]["sparsity"]["dt-nonoise-t4"]) == set(p["P5"]["sparsity"]["dt-nonoise"])

    steps = synthetic_report["steps"]
    for step in report_numbers.STEPS:
        step_macro = macro_of(root, f"e-dt-steps:step{step}")
        assert steps[f"step{step}"]["accuracy"]["macro"] == pytest.approx(step_macro)
        assert steps[f"step{step}"]["minus_final"]["estimate"] == pytest.approx(step_macro - m["dt-n0d0"])
        assert steps[f"step{step}"]["minus_base"]["estimate"] == pytest.approx(step_macro - m["e-base:base"])


def test_partial_run_is_flagged_everywhere(synthetic_report, synthetic_tree_t4):
    """dt-math-t4 covers math only: flagged in status, accuracy, runs, DT runs and the Markdown, never a macro, and
    any comparison that needs it says it is missing."""
    root = synthetic_tree_t4
    status = {row["run"]: row for row in synthetic_report["status"]}
    assert status["dt-math-t4"]["partial"] and status["dt-math-t4"]["n_tasks"] == 1
    assert not status["dt-n0d0-t4"]["partial"] and status["dt-n0d0-t4"]["hardware"] == "T4"
    assert not status["dt-n0d0-t4"]["done"] and status["dt-n0d0"]["done"]

    entry = synthetic_report["accuracy"]["sources"]["dt-math-t4"]
    assert entry["partial"] and entry["n_tasks"] == 1
    plain = entry["scorings"]["plain"]
    assert "macro" not in plain and plain["partial"] and plain["tasks"] == ["math"]
    math_acc = records.task_accuracy(records.scored("dt-math-t4", "plain", root))
    assert list(math_acc) == ["math"] and plain["mean_over_tasks"] == pytest.approx(math_acc["math"])

    gain = synthetic_report["runs"]["dt-math-t4"]["gain"]
    base = records.task_accuracy(records.scored("e-base-t4:base", "plain", root))
    assert gain["partial"] and gain["tasks"] == ["math"]
    assert gain["estimate"] == pytest.approx(math_acc["math"] - base["math"])

    dt = synthetic_report["dt_runs"]["runs"]["dt-math-t4"]
    assert dt["partial"] and dt["n_tasks"] == 1 and "predicted" not in dt

    n = report_numbers.Numbers(root, n_boot=50)
    assert n.missing("dt-math-t4", "dt-n0d0-t4") == {"missing": ["dt-math-t4 (1 of 14 tasks)"]}
    assert n.difference("dt-math-t4", "e-base-t4:base") == {"missing": ["dt-math-t4 (1 of 14 tasks)"]}
    assert n.macro("dt-math-t4") == {"missing": ["dt-math-t4 (1 of 14 tasks)"]}

    text = report_numbers.markdown(synthetic_report)
    assert "dt-math-t4 (PARTIAL, 1 of 14 tasks)" in text and "1 of 14 PARTIAL" in text
    assert "PARTIAL (1 of 14 tasks: math)" in text


def test_repeats_section(synthetic_report, synthetic_tree_t4):
    """The 92 repeats are counted from the data, and P1-P7 without them equal the numbers on the other questions."""
    root = synthetic_tree_t4
    rep = synthetic_report["repeats"]
    assert rep["counts"]["repeats"] == {"n": 92, "per_task": {"health": 46, "law": 46}}
    assert rep["counts"]["repeated_questions"]["n"] == 128
    keys = records.exclude_keys("repeats")
    assert len(keys) == 92

    on = rep["accuracy_on_repeats"]["authors_masks"]
    table = records.own(records.scored("e-authors:authors", "plain", root))
    index = pd.MultiIndex.from_arrays([table["eval_task"], table["test_idx"]])
    assert on["n_questions"] == 92
    assert on["pooled"] == pytest.approx(100 * table[index.isin(keys)]["correct"].mean())

    without = rep["without"]
    authors = macro_of(root, "e-authors:authors", exclude=keys)
    base = macro_of(root, "e-base:base", exclude=keys)
    dt = macro_of(root, "dt-n0d0", exclude=keys)
    fft = macro_of(root, "fft-lr3e-6-d0", exclude=keys)
    assert without["P1"]["authors_masks"]["macro"] == pytest.approx(authors)
    assert "target" not in without["P1"]["authors_masks"]  # no comparison with the paper without the repeats
    assert without["P1"]["authors_masks"]["n_questions"] == 3014 - 92
    assert without["P3"]["dt_n0d0"]["overall"]["estimate"] == pytest.approx(dt - base)
    assert without["P7"]["dt_minus_fft_lr3e-6"]["estimate"] == pytest.approx(dt - fft)
    assert without["P3"]["authors_masks"]["gain_pmi"]["estimate"] == pytest.approx(
        macro_of(root, "e-authors:authors", "pmi", keys) - macro_of(root, "e-base:base", "pmi", keys))
    health = rep["gain_per_task"]["authors_masks"]
    acc = records.task_accuracy(records.scored("e-authors:authors", "plain", root, keys))
    base_acc = records.task_accuracy(records.scored("e-base:base", "plain", root, keys))
    assert health["without_repeats"]["health"] == pytest.approx(acc["health"] - base_acc["health"])


def test_verdicts(synthetic_report):
    """One verdict per prediction row, each with its threshold's basis; the without-repeats copies line up."""
    rows = synthetic_report["verdicts"]
    p = synthetic_report["predictions"]
    assert {row["prediction"] for row in rows} == {f"P{i}" for i in range(1, 8)}
    allowed = re.compile(r"^(holds|fails|reported|task-agnostic|subject-specific|neither \(own mask worse\)|"
                         r"in: .+|in no predicted range|outside the released masks' range|not run \(.+\))$")
    assert all(allowed.match(row["verdict"]) for row in rows)
    by_claim = {row["claim"]: row for row in rows}
    authors = by_claim["released masks reproduce the paper's DT (18.62)"]
    assert authors["verdict"] == ("holds" if p["P1"]["authors_masks"]["within_tolerance"] else "fails")
    assert authors["basis"] == report_numbers.PRE_REGISTERED and authors["without_repeats"] is None
    fft = by_claim["BOS closes >= 1/2 of the FFT (lr 3e-6) gain (-> mostly format repair)"]
    assert fft["basis"] == report_numbers.ANALOGY and not fft["pre_registered"]
    assert fft["without_repeats"] is not None
    pmi = by_claim["our DT (dt-n0d0): gain gone under summed PMI (-> in the answer prior)"]
    assert pmi["basis"] == report_numbers.READING
    assert pmi["verdict"] == ("fails" if p["P3"]["dt_n0d0"]["gain_pmi"]["ci_low"] > 0 else "holds")
    gap = by_claim["DT beats FFT at the paper's lr 3e-6 (paper: +1.65)"]
    assert gap["verdict"] == ("holds" if p["P7"]["dt_minus_fft_lr3e-6"]["ci_low"] > 0 else "fails")
    without = synthetic_report["repeats"]["without"]["P7"]["dt_minus_fft_lr3e-6"]
    assert gap["without_repeats"]["value"]["estimate"] == pytest.approx(without["estimate"])
    # dt-n0d0's sparsity is checked against the released masks' range: not a P5 prediction.
    assert by_claim["dt-n0d0: final sparsity in the released masks' range"]["basis"] == report_numbers.SPARSITY_CHECK
    assert by_claim["dt-nonoise-t4: final sparsity in a predicted range"]["basis"] == report_numbers.PRE_REGISTERED


def test_results_helpers(synthetic_tree_t4):
    assert results.hardware("dt-n0d0-t4") == "T4" and results.hardware("e-base-t4:base") == "T4"
    assert results.hardware("dt-n0d0") == results.hardware("e-dt-steps:step100") == "A100"
    assert results.base_name("dt-n0d0-rep-t4") == "dt-n0d0-rep"
    assert results.on_hardware("e-base:base", "T4") == "e-base-t4:base"
    assert results.on_hardware("dt-n0d0-t4", "A100") == "dt-n0d0"
    assert results.baseline_for("dt-math-t4") == "e-base-t4:base"
    assert results.baseline_for("e-authors-oldpq-t4:authors") == "e-base-oldpq-t4:base"
    assert results.baseline_for("e-authors-parts:authors/half") == "e-base:base"
    present = results.present_runs(synthetic_tree_t4)
    assert present[:4] == ["smoke", "e-base", "e-authors", "dt-n0d0"] and "dt-math-t4" in present
    assert results.present_runs(synthetic_tree_t4 / "nowhere") == []
    assert set(results.dt_runs(synthetic_tree_t4)) == {run for run in present if run.startswith("dt-")}


def test_portable_path_names_the_roots_by_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("DL3_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("DL3_DATA", str(tmp_path / "data"))
    (tmp_path / "results" / "runs").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "results")
    assert portable_path(tmp_path / "results" / "runs") == "$DL3_RESULTS/runs"
    assert portable_path(tmp_path / "link" / "runs") == "$DL3_RESULTS/runs"  # through a symbolic link
    assert portable_path(str(tmp_path / "data" / "authors_masks")) == "$DL3_DATA/authors_masks"
    assert portable_path(tmp_path / "elsewhere") == str(tmp_path / "elsewhere")  # other paths unchanged
    monkeypatch.setenv("DL3_DATA", str(tmp_path / "results" / "data"))  # nested roots: the deeper one names it
    assert portable_path(tmp_path / "results" / "data" / "model") == "$DL3_DATA/model"
    monkeypatch.setenv("DL3_DATA", str(tmp_path / "data"))
    assert local_path("$DL3_RESULTS/runs") == str(tmp_path / "results" / "runs")
    assert local_path("$DL3_DATA/authors_masks") == str(tmp_path / "data" / "authors_masks")
    assert local_path("/elsewhere/runs") == "/elsewhere/runs"


def test_dt_runs_compute_and_failures(synthetic_report, synthetic_tree_t4):
    synthetic_tree = synthetic_tree_t4
    dt = synthetic_report["dt_runs"]["runs"]
    assert set(dt) == {run for run in results.present_runs(synthetic_tree) if run.startswith("dt-")}
    assert dt["dt-n0d0-t4"]["hardware"] == "T4" and dt["dt-n0d0"]["hardware"] == "A100"
    assert dt["dt-n0d0-t4"]["predicted"]["released masks' range"]["range"] == list(plan.RELEASED_RANGE)
    trans = forensics.run_transitions("dt-n0d0", synthetic_tree).drop(columns="task").sum()
    assert dt["dt-n0d0"]["transitions"]["kept"] == trans["kept"]
    assert dt["dt-n0d0"]["transitions"]["kept_share_of_initial"] == pytest.approx(trans["kept"] / trans["initial"])
    assert dt["dt-n0d0"]["predicted"]["released masks' range"]["range"] == list(plan.RELEASED_RANGE)

    compute = synthetic_report["compute"]
    assert compute["trainable_parameters"]["dt_mask_logits"] == plan.DT_TRAINABLE
    by_method = compute["by_method"]
    assert by_method["dt"]["A100"]["runs"] == 12 and by_method["fft"]["A100"]["runs"] == 5
    assert by_method["dt"]["T4"]["runs"] == 9 and "T4" not in by_method["fft"]  # the T4 DT runs and dt-math-t4
    run_json = results.read_json("dt-n0d0", "run.json", synthetic_tree)
    seconds = sum(t["train_seconds"] + t["eval_seconds"] for t in run_json["tasks"].values())
    assert compute["runs"]["dt-n0d0"]["gpu_hours"] == pytest.approx(seconds / 3600)
    for gpu in report_numbers.GPUS:
        expected = sum(r["gpu_hours"] for r in compute["runs"].values() if r["hardware"] == gpu)
        assert compute["total_gpu_hours"][gpu] == pytest.approx(expected) and expected > 0

    for source in ("e-authors:authors", "dt-n0d0"):
        cases = synthetic_report["failure_cases"][source]
        base, run = own_scores(synthetic_tree, "e-base:base"), own_scores(synthetic_tree, source)
        assert cases["fixed"] - cases["broken"] == int(run["correct"].sum()) - int(base["correct"].sum())


def test_markdown_and_json(synthetic_report, tmp_path):
    json_path, md_path = report_numbers.write(synthetic_report, tmp_path)
    loaded = json.loads(json_path.read_text())
    assert loaded["predictions"]["P1"]["authors_masks"]["target"] == 18.62
    text = md_path.read_text()
    for heading in ("## Runs", "## Answer-length rules", "## Accuracy", "## Runs: accuracy and gain",
                    "## Verdicts", "## Pre-registered predictions", "## Repeated test questions",
                    "## Initialisation variants", "## dt-n0d0 over training", "## DT runs", "## Compute",
                    "## Failure cases"):
        assert heading in text
    rows = [line for line in text.splitlines() if line.startswith("| P")]
    assert {row.split("|")[1].strip() for row in rows} == {f"P{i}" for i in range(1, 8)}
    for lines in markdown_tables(text):  # no stray pipes inside cells
        assert all(line.count("|") == lines[0].count("|") for line in lines), lines[0]
    assert "(exploratory)" in text and "not pre-registered (FFT, by analogy)" in text
    for value in all_values(loaded["predictions"]):
        assert not (isinstance(value, float) and math.isinf(value))
    assert paths.TASKS[0] in json.dumps(loaded["accuracy"]["sources"]["e-base:base"])


@pytest.mark.slow
def test_released_masks_section(authors_masks_root, tmp_path):
    rm = report_numbers.released_masks_section(authors_masks_root, tmp_path / "no_runs")
    assert rm["n_masks"] == 14 and rm["total_weights"] == 268_435_456
    assert 0.750 < rm["percent_min"] < 0.752 and 0.981 < rm["percent_max"] < 0.983
    assert plan.RELEASED_RANGE[0] <= rm["percent_min"] and rm["percent_max"] <= plan.RELEASED_RANGE[1]
    assert rm["core"] == 127_669 and rm["union"] == 14_687_521
    assert [rm["k_observed"][k] for k in (1, 2, 3, 4)] == [8_451_581, 2_705_267, 1_294_430, 733_979]
    # without our Wanda sets: 16 layers x 8,191 Wanda deletions x Phi(3)
    assert rm["wanda_initially_deleted_expected"] == pytest.approx(16 * 8191 * NormalDist().cdf(3)) == pytest.approx(
        130_879, abs=1)
    assert "no Wanda set" in rm["wanda_initially_deleted_expected_detail"]["source"]
    # The mean pairwise intersection equals sum_k C(k, 2) n_k over the 91 pairs.
    shared = sum(math.comb(k, 2) * n for k, n in rm["k_observed"].items()) / math.comb(14, 2)
    assert rm["pairwise_mean_intersection"] == pytest.approx(shared)
    assert round(rm["pairwise_mean_intersection"]) == 587_130
    assert rm["pairwise_ratio_of_means"] == pytest.approx(30.3, abs=0.05)


@pytest.fixture(scope="module")
def forensics_report(tmp_path_factory, context):
    """report_numbers on the forensics tree (records missing; masks, run.json and the released masks present)."""
    runs, released = fsyn.build_tree(tmp_path_factory.mktemp("forensics_tree"))
    report = report_numbers.collect(runs, released, n_boot=50, seed=0, seeds=(0,))
    return report, runs, released


def test_released_masks_wiring(forensics_report):
    """The released-mask section equals forensics.set_summary, with the core / tail dispersion and the shared-start
    null (exploratory) next to the pre-registered independence null."""
    report, runs, released = forensics_report
    rm = report["released_masks"]
    summary = forensics.set_summary(forensics.mask_set(released))
    for part in ("whole", "core", "tail"):
        assert rm["dispersion"][part]["col"] == pytest.approx(summary["dispersion"][part]["col"])
        assert rm["dispersion"][part]["row"] == pytest.approx(summary["dispersion"][part]["row"])
    assert rm["dispersion"]["reading"].startswith("reading (exploratory)")
    assert rm["pairwise_ratio_of_means_outside_core"] == pytest.approx(
        summary["pairwise"]["ratio_of_means_outside_core"])
    null = forensics.usable_null(runs, None)
    entry = rm["shared_start_null"]
    assert entry["basis"] == report_numbers.EXPLORATORY and entry["run"] == "dt-n0d0"
    assert list(entry["k_expected"].values()) == pytest.approx(null["expected"])
    assert entry["pairwise_expected"]["outside_wanda"]["ratio_of_means"] == pytest.approx(
        null["pairwise"]["outside_wanda"]["ratio_of_means"])
    wanda = [forensics.wanda_stand_in(mask.label, "dt-n0d0", runs)[0] for mask in forensics.mask_set(released)]
    outside = forensics.pairwise(forensics.mask_set(released), exclude=wanda)
    assert entry["observed_ratio_of_means_outside_wanda"] == pytest.approx(
        outside["intersection"].mean() / outside["chance"].mean())
    # the null scaled to the released masks, observed / expected per k (unscaled and scaled)
    scaled = forensics.usable_null(runs, None, released=released)["scaled"]
    assert entry["scaled"]["basis"] == report_numbers.EXPLORATORY
    assert list(entry["scaled"]["k_expected"].values()) == pytest.approx(scaled["expected"])
    for k in (1, 14):
        assert entry["scaled"]["k_observed_over_expected"][k] == pytest.approx(rm["k_observed"][k]
                                                                              / scaled["expected"][k])
        assert entry["k_observed_over_expected"][k] == pytest.approx(rm["k_observed"][k] / null["expected"][k])
    assert entry["scaled"]["pairwise_expected"]["outside_wanda"]["ratio_of_means"] == pytest.approx(
        scaled["pairwise"]["outside_wanda"]["ratio_of_means"])
    assert entry["scaled"]["factor_min"] == pytest.approx(min(scaled["factors"].values()))
    # the core against dt-n0d0's Wanda sets: |W_t| x Phi(3), mean over tasks
    core = rm["wanda_initially_deleted_expected_detail"]
    sizes = [sum(int(w.sum()) for w in fsyn.deleted_arrays(runs / "dt-n0d0" / "masks_wanda" / paths.task_folder(t)))
             for t in paths.TASKS]
    assert core["run"] == "dt-n0d0" and core["n_tasks"] == 14
    assert rm["wanda_initially_deleted_expected"] == pytest.approx(np.mean(sizes) * NormalDist().cdf(3))
    assert core["min"] == pytest.approx(min(sizes) * NormalDist().cdf(3))
    text = "\n".join(report_numbers.released_lines(rm))
    assert "observed / scaled" in text and "shared-start null scaled to the released masks, all deletions" in text
    assert "dt-n0d0's Wanda sets (14 tasks)" in text


def test_dt_runs_wiring(forensics_report):
    """P5's tables for both GPU types (released cells and ratios included, each with its basis), the variant tables,
    our masks vs the released ones, the cross-GPU pairs and the shared-start null equal forensics' own."""
    report, runs, released = forensics_report
    dt = report["dt_runs"]
    assert set(dt["by_gpu"]) == {"A100", "T4"}
    null = forensics.usable_null(runs, None)
    for gpu, suffix in (("A100", ""), ("T4", "-t4")):
        block = dt["by_gpu"][gpu]
        for key, outside in (("noise_table", True), ("noise_table_all_deletions", False)):
            direct = forensics.noise_table(runs, outside, suffix, released)
            assert set(block[key]["cells"]) == set(direct["cells"])
            for cell, value in direct["cells"].items():
                got = block[key]["cells"][cell]
                assert (got is None) == (value is None)
                if value is not None:
                    assert got["mean_jaccard"] == pytest.approx(value["mean_jaccard"])
                    assert got["basis"] == report_numbers.cell_basis(cell, gpu)
            assert [r["ratio"] for r in block[key]["ratios"]] == pytest.approx([r["ratio"] for r in direct["ratios"]])
        cells = block["noise_table"]["cells"]
        assert cells["same_task_released"]["basis"] == report_numbers.EXPLORATORY
        assert cells["diff_task_same_noise"]["basis"] == (report_numbers.PRE_REGISTERED if gpu == "A100"
                                                          else "pre-registered (T4 copy)")
        assert all(r["basis"] == report_numbers.EXPLORATORY for r in block["noise_table"]["ratios"]
                   if "released" in r["comparison"])
        rows = forensics.variant_table(runs, suffix, None, null["logit_distance_predictions"])
        assert [row["run"] for row in block["variants"]] == [row["run"] for row in rows]
        for got, row in zip(block["variants"], rows, strict=True):
            assert got["present"] == row["present"]
            if row["present"]:
                assert got["final_mean"] == pytest.approx(row["final_mean"])
                assert got.get("jaccard_vs_reference") == pytest.approx(row.get("jaccard_vs_reference"))
    # The A100 cells P5 uses are the A100 block's, without the released cells.
    assert set(dt["noise_table"]) == set(forensics.NOISE_CELLS)
    direct = forensics.released_vs_run("dt-n0d0", runs, released, True)
    assert dt["released_vs_runs"]["dt-n0d0"]["outside_wanda"]["same_task"]["mean_jaccard"] == pytest.approx(
        direct["same_task"]["mean_jaccard"])
    assert set(dt["released_vs_runs"]) == {"dt-n0d0", "dt-n0d0-t4", "dt-math-t4"}
    pairs = [(c["runs"][0], c["runs"][1]) for c in dt["gpu_comparisons"]]
    assert pairs == [("dt-n0d0", "dt-n0d0-t4"), ("dt-n0d0", "dt-math-t4"), ("dt-n0d0-t4", "dt-math-t4")]
    comparison = forensics.gpu_comparison("dt-n0d0", "dt-n0d0-t4", runs)
    assert dt["gpu_comparisons"][0]["final_outside_wanda"]["mean_jaccard"] == pytest.approx(
        comparison["final_outside_wanda"]["mean_jaccard"])
    assert all(c["basis"] == report_numbers.EXPLORATORY for c in dt["gpu_comparisons"])
    # Each run: init, prior, the prior's share and the dispersion of its mask parts (exploratory).
    randpos = dt["runs"]["dt-randpos-t4"]
    assert randpos["init"] == "random_pos" and randpos["prior"] == "random positions"
    trans = forensics.run_transitions("dt-randpos-t4", runs).drop(columns="task").sum()
    assert randpos["transitions"]["prior_deleted_at_end_share"] == pytest.approx(trans["prior_kept"] / trans["prior"])
    disp = forensics.run_dispersion("dt-n0d0", runs)
    assert dt["runs"]["dt-n0d0"]["dispersion"]["basis"] == report_numbers.EXPLORATORY
    assert dt["runs"]["dt-n0d0"]["dispersion"]["final_outside_wanda"]["col"] == pytest.approx(
        disp["final_outside_wanda"]["col"])
    assert dt["runs"]["dt-math-t4"]["partial"] and dt["runs"]["dt-keepall-t4"]["partial"]
    # The shared-start null: the run's own masks against it, and the logit-distance predictions.
    entry = dt["shared_start_null"]
    hist = forensics.k_histogram(forensics.mask_set(results.mask_root("dt-n0d0", "masks", runs)))
    assert list(entry["observed"]["k"].values()) == hist["observed"]
    assert list(entry["k_expected"].values()) == pytest.approx(null["expected"])
    sigma = entry["logit_distance_predictions"]["dt-sigma0.005"]
    assert sigma["predicted_percent"] == pytest.approx(null["logit_distance_predictions"]["dt-sigma0.005"])
    assert sigma["observed_final_mean"] == {"A100": None, "T4": pytest.approx(dt["runs"]["dt-sigma0.005-t4"][
        "final_mean"])}
    assert "missing" in entry["logit_distance_predictions"]["dt-nonoise"]["observed_final_mean"]["A100"]


def test_p5_exploratory_rows(forensics_report, tmp_path):
    """P5's released-mask contrast is reported as exploratory next to the pre-registered rows; the Markdown shows
    every new table without stray pipes or NaN."""
    report = forensics_report[0]
    p5 = report["predictions"]["P5"]
    cells = report["dt_runs"]["by_gpu"]["A100"]["noise_table"]["cells"]
    claim = report_numbers.RELEASED_RATIOS[0][2]
    assert p5["released_ratios"]["A100"][claim]["ratio"] == pytest.approx(
        cells["same_task_released"]["mean_jaccard"] / cells["diff_task_released"]["mean_jaccard"])
    assert p5["pattern"] == {"missing": ["dt-n1d0"]}  # no second noise seed in the tree
    # Cells without a value name the runs that are not run (on the T4 the repeat exists, the second seed does not).
    assert p5["missing_cells"]["A100"] == {"same_task_same_noise": ["dt-n0d0-rep"],
                                           "same_task_diff_noise": ["dt-n1d0"], "diff_task_diff_noise": ["dt-n1d0"],
                                           "same_task_same_noise_diff_data": ["dt-n0d1"]}
    assert p5["missing_cells"]["T4"]["same_task_diff_noise"] == ["dt-n1d0-t4"]
    assert "same_task_same_noise" not in p5["missing_cells"]["T4"]
    rows = [row for row in report["verdicts"] if row["prediction"] == "P5"]
    exploratory = [row for row in rows if row["basis"] == report_numbers.EXPLORATORY]
    assert len(exploratory) == 2 * len(report_numbers.RELEASED_RATIOS)
    assert all(row["verdict"] == "reported" and not row["pre_registered"] for row in exploratory)
    assert rows[0]["verdict"] == "not run (dt-n1d0)" and rows[0]["basis"] == report_numbers.REPORTED
    text = report_numbers.write(report, tmp_path)[1].read_text()
    for heading in ("### P5 overlaps of the final deletions, A100 runs",
                    "### P5 overlaps of the final deletions, T4 runs", "### Initialisation variants, T4 runs (P5)",
                    "### Dispersion of the mask parts (exploratory)",
                    "### Our final masks vs the released masks (exploratory)",
                    "### The same settings run twice (exploratory)", "### Shared-start null (exploratory)",
                    "expected under a shared start (dt-n0d0; exploratory)",
                    "### Initialisation variants, T4 runs: summary"):
        assert heading in text
    for lines in markdown_tables(text):
        assert all(line.count("|") == lines[0].count("|") for line in lines), lines[0]
    assert not re.search(r"\bnan\b", text.lower())
    assert "dt-keepall-t4 | keep_all | 3 PARTIAL" in text
    assert "| dt-sigma0.02-t4 | not run |" in text  # in the summary: no masks, no records
    assert "| same task diff noise | pre-registered | not run (dt-n1d0) |" in text
    assert "| P5 | Jaccard outside Wanda: same task same noise | missing: dt-n0d0-rep |" in text


def test_kept_pct_marks_a_share_just_below_one():
    from analysis.report_numbers import kept_pct

    assert kept_pct(None) == "-"
    assert kept_pct(1.0) == "100.0"
    assert kept_pct(0.999967) == ">99.9"
    assert kept_pct(0.9994) == "99.9"
    assert kept_pct(0.7261) == "72.6"


# ------------------------------------------------------------------------------------- numbers added in review

def test_review_helpers():
    """The exact McNemar p, the numeric-option rule and the shared-start ratios on small cases."""
    assert review.mcnemar_exact(10, 1) == pytest.approx(24 / 2048)  # 2 (C(11, 0) + C(11, 1)) / 2^11
    assert review.mcnemar_exact(1, 10) == review.mcnemar_exact(10, 1)
    assert review.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert review.mcnemar_exact(0, 0) == 1.0 and review.mcnemar_exact(5, 5) == 1.0
    numeric = ["83%", "$1,234.50", "-4.2 kJ", "\u22121.5 V", "- 4.92 \u00d7 10^-3 g/mole", ".5", "2.5e-3",
               "3.67 x 10^-2 M", "1.2 \u00d7 10^5 m/s", "9.8 m/s^2", "10^-3 m"]
    other = ["0.1256 A, 0.2 A", "1/2", "$\\frac{1}{2}$", "5 and 6", "x = 3", "twenty", "None of these", ""]
    assert [option for option in numeric if not review.numeric_option(option)] == []
    assert [option for option in other if review.numeric_option(option)] == []
    observed = {"0": 50, "1": 96, "2": 200, "3": 105, "4": 8}  # string keys, as in the JSON cache
    expected = {"0": 40.0, "1": 100.0, "2": 200.0, "3": 100.0, "4": 10.0}
    ratios = report_numbers.null_k_ratios(observed, expected, bulk_k=2)
    assert ratios["ratios"] == pytest.approx({1: 0.96, 2: 1.0, 3: 1.05, 4: 0.8})
    assert ratios["bulk_largest_deviation_k"] == 1 and ratios["bulk_largest_deviation"] == pytest.approx(0.04)
    assert ratios["tail_k"] == [3, 3] and ratios["tail_min"] == ratios["tail_max"] == pytest.approx(1.05)
    assert ratios["core_k"] == 4 and ratios["core"] == pytest.approx(0.8)
    assert report_numbers.null_ratio_text(ratios) == (
        "Observed / expected under the shared start (exploratory): 0.960 at k = 1; largest |observed / expected - 1| "
        "for k <= 2: 0.040 (k = 1, ratio 0.960); k = 3-3: 1.050-1.050; k = 4 (every mask): 0.800.")
    # A permutation p at its floor (no permutation as extreme) reads as an upper bound, any other p as itself.
    assert review.p_bound(100_000) == "1e-4" and review.p_bound(1_000) == "1e-2" and review.p_bound(10) == "1"
    floor = stats.spearman_test(list(range(14)), list(range(14)), n_perm=100_000, seed=0)
    assert floor["p_perm"] == 1 / 100_001
    assert review.rho_text(floor) == "+1.00 (p < 1e-4; 0 of 100,000 permutations as extreme)"
    assert review.rho_text({"rho": -0.5, "p_perm": 5 / 100_001, "n_perm": 100_000}) == "-0.50 (p = 5.0e-05)"
    assert review.rho_text({"rho": 0.2, "p_perm": 0.4321, "n_perm": 100_000}) == "+0.20 (p = 0.432)"
    # A difference that is 0 up to floating-point noise prints as 0, not -0.00.
    assert review.noise_free(-1.8e-15) == 0.0 and review.noise_free(-0.004) == -0.004
    assert report_numbers.fmt(review.noise_free(-1.8e-15), signed=True) == "+0.00"


def test_review_numeric_questions(context):
    """The numeric subset is every question whose options all pass the rule; the rest has a non-numeric option."""
    numeric, rest = review.numeric_keys()
    options = context[0]
    flags = options["option"].map(review.numeric_option).groupby([options["task_index"], options["test_idx"]]).all()
    assert len(numeric) + len(rest) == len(flags) and not set(numeric) & set(rest)
    assert all(flags.loc[key] for key in numeric) and not any(flags.loc[key] for key in rest)
    motor = options[options["question"].str.startswith(review.MOTOR_QUESTION)]
    assert (int(motor["task_index"].iloc[0]), int(motor["test_idx"].iloc[0])) in set(numeric)


def test_review_bos_chance_pmi(synthetic_report, synthetic_tree_t4):
    """BOS effects, the base model minus chance and the PMI gains equal the direct differences of macros."""
    root, rv = synthetic_tree_t4, synthetic_report["review"]
    effects = rv["bos_effects"]["effects"]
    for key, source in review.BOS_ARMS:
        assert effects[key]["estimate"] == pytest.approx(macro_of(root, source, "bos") - macro_of(root, source))
        assert effects[key]["gpu"] == results.hardware(source)
    p2 = synthetic_report["predictions"]["P2"]["bos_effect_on_base"]
    assert {k: effects["base"][k] for k in ("estimate", "ci_low", "ci_high")} == {
        k: p2[k] for k in ("estimate", "ci_low", "ci_high")}
    assert effects["base"]["basis"] == report_numbers.PRE_REGISTERED
    assert effects["base_t4"]["basis"] == f"{report_numbers.PRE_REGISTERED} (T4 copy)"
    assert {effects[key]["basis"] for key in ("authors_masks", "dt_n0d0", "fft_lr3e-6_d0", "authors_masks_t4")} == {
        report_numbers.EXPLORATORY}
    for key, a, b in review.BOS_BETWEEN:
        assert rv["bos_effects"]["between"][key]["estimate"] == pytest.approx(
            macro_of(root, a, "bos") - macro_of(root, b, "bos"))
    chance = records.rule_table("chance_authors")
    chance_macro = 100 * float(np.mean([block["score"].mean() for _, block in chance.groupby("eval_task")]))
    for key, spec in review.CHANCE_ARMS:
        entry = rv["minus_chance"]["models"][key]
        source, scoring = report_numbers.arm(spec)
        assert entry["b_macro"] == pytest.approx(chance_macro) and entry["b"] == review.CHANCE_NAME
        assert entry["estimate"] == pytest.approx(macro_of(root, source, scoring) - chance_macro)
    keys = records.exclude_keys("repeats")
    for key, source in review.TRAINED:
        for scoring in ("pmi", "pmi_token"):
            entry = rv["pmi"]["models"][key][scoring]
            assert entry["all"] == synthetic_report["predictions"]["P3"][key][f"gain_{scoring}"]
            assert entry["without_repeats"]["estimate"] == pytest.approx(
                macro_of(root, source, scoring, keys) - macro_of(root, "e-base:base", scoring, keys))


def test_review_repeats_and_spearman(synthetic_report, synthetic_tree_t4):
    """Correct counts on the 92 repeats, the discordant pairs with their exact McNemar p, and Spearman's rho of the
    gain without the repeats against the rule's accuracy without them, from the records directly."""
    root, rv = synthetic_tree_t4, synthetic_report["review"]
    keys = records.exclude_keys("repeats")
    correct = {}
    for key, source in report_numbers.REPEAT_ARMS:
        on = report_numbers.restrict(own_scores(root, source), keys)
        correct[key] = on.set_index(["eval_task", "test_idx"])["correct"].astype(bool)
        entry = rv["repeats"]["counts"][key]
        assert entry["correct"] == int(on["correct"].sum()) and entry["n_questions"] == len(keys) == 92
        assert set(entry["per_task"]) == {"health", "law"}
        assert sum(v["correct"] for v in entry["per_task"].values()) == entry["correct"]
    for a, b in review.MCNEMAR_PAIRS:
        pair = rv["repeats"]["pairs"][f"{a}_vs_{b}"]
        x, y = correct[a].align(correct[b], join="inner")
        assert (pair["a_only"], pair["b_only"]) == (int((x & ~y).sum()), int((~x & y).sum()))
        assert pair["a_only"] + pair["b_only"] + pair["both_right"] + pair["both_wrong"] == 92
        assert sum(v["a_only"] for v in pair["per_task"].values()) == pair["a_only"]
        assert pair["p_exact"] == review.mcnemar_exact(pair["a_only"], pair["b_only"])
    rules = records.question_context()[1]
    index = pd.MultiIndex.from_arrays([rules["task_index"].astype(int), rules["test_idx"].astype(int)])
    rate = shortcut.longest_option_rate(rules[~index.isin(keys)], "char")
    sp = rv["spearman"]
    assert sp["longest_rate_without_repeats"] == pytest.approx(rate)
    for key, source in review.TRAINED:
        entry = sp["models"][key]
        assert entry["all_questions"] == synthetic_report["predictions"]["P3"][key]["spearman_gain_vs_longest_rate"]
        assert entry["gain_without_repeats"] == synthetic_report["repeats"]["without"]["P3"][key][
            "spearman_gain_vs_longest_rate"]
        gain = records.gains(records.task_accuracy(records.scored(source, "plain", root, keys)),
                             records.task_accuracy(records.scored("e-base:base", "plain", root, keys)))
        tasks = list(paths.TASKS)
        direct = stats.spearman_test([gain[t] for t in tasks], [rate[t] for t in tasks], seed=0)
        got = entry["gain_and_rate_without_repeats"]
        assert got["rho"] == pytest.approx(direct["rho"]) and got["p_perm"] == pytest.approx(direct["p_perm"])
        assert got["n_perm"] == 100_000 and got["tasks"] == tasks


def test_review_failure_cases(synthetic_report, synthetic_tree_t4):
    """Overlaps of the fixed and broken sets, per-category counts, longest picks, the 7-hp motor question and the
    numeric subset equal the direct computations from the records."""
    root, fl = synthetic_tree_t4, synthetic_report["review"]["failures"]
    base = own_scores(root, "e-base:base")
    repeats = {(int(t), int(i)) for t, i in records.exclude_keys("repeats")}
    every = {(int(t), int(i)) for t, i in zip(base["eval_task"], base["test_idx"], strict=True)}
    right = {(int(t), int(i)) for t, i, c in zip(base["eval_task"], base["test_idx"], base["correct"], strict=True)
             if c}
    sets = {}
    for key, source in review.TRAINED:
        cases = records.failure_cases(base, own_scores(root, source))
        sets[key] = {case: {(paths.task_index(t), int(i)) for t, i, c in zip(cases["task"], cases["test_idx"],
                                                                              cases["case"], strict=True) if c == case}
                     for case in review.CASES}
        summary = synthetic_report["failure_cases"][source]
        assert fl["counts"][key] == {"fixed": summary["fixed"], "broken": summary["broken"]}
        assert sum(v[key]["fixed"] for v in fl["per_task"].values()) == summary["fixed"]
        assert sum(v[key]["broken"] for v in fl["per_task"].values()) == summary["broken"]
        longest = fl["longest"][key]
        assert longest["fixed_longest"] == summary["fixed_by_choosing_a_longest_option"]
        assert longest["fixed_longest_share"] == pytest.approx(100 * longest["fixed_longest"] / summary["fixed"])
        table = records.with_options(own_scores(root, source))
        assert longest["chose_longest_pooled"] == pytest.approx(100 * table["chose_longest_char"].mean())
    for a, b in review.OVERLAP_PAIRS:
        entry = fl["overlaps"][f"{a}_vs_{b}"]
        for which, drop in (("all", set()), ("without_repeats", repeats)):
            for case, universe in (("fixed", every - right), ("broken", right)):
                x, y, o = sets[a][case] - drop, sets[b][case] - drop, entry[which][case]
                assert (o["a"], o["b"], o["both"], o["either"]) == (len(x), len(y), len(x & y), len(x | y))
                assert o["jaccard"] == pytest.approx(len(x & y) / len(x | y))
                assert o["universe"] == len(universe - drop)
                assert o["expected_both_if_independent"] == pytest.approx(len(x) * len(y) / len(universe - drop))
    motor = fl["motor"]
    assert motor["task"] == "engineering" and motor["answer"] == "83%" and motor["correct_options"] == ["83%"]
    assert motor["question"].startswith(review.MOTOR_QUESTION) and len(motor["options"]) == 10
    for key, source in (("base", "e-base:base"), *review.TRAINED):
        own = own_scores(root, source)
        row = own[(own["eval_task"] == paths.task_index("engineering")) & (own["test_idx"] == motor["test_idx"])]
        pick = motor["picks"][key]
        assert pick["opt_idx"] == int(row["opt_idx"].iloc[0]) and pick["option"] == motor["options"][pick["opt_idx"]]
        assert pick["correct"] == bool(row["correct"].iloc[0]) == (pick["option"] == "83%")
    numeric, rest = review.numeric_keys()
    num = fl["numeric"]
    assert num["subsets"]["numeric"]["n_questions"] == len(numeric) and num["subsets"]["rest"]["n_questions"] == len(
        rest)
    assert len(numeric) + len(rest) == len(base) and num["rule"] == review.NUMERIC_RULE
    for key, source in review.TRAINED:
        for which, subset in (("numeric", numeric), ("rest", rest)):
            run, ref = (report_numbers.restrict(own_scores(root, s), subset) for s in (source, "e-base:base"))
            entry = num["models"][key][which]
            assert entry["macro"]["estimate"] == pytest.approx(
                records.macro(records.task_accuracy(run)) - records.macro(records.task_accuracy(ref)))
            assert entry["pooled"]["estimate"] == pytest.approx(100 * (run["correct"].mean() - ref["correct"].mean()))
            assert entry["pooled"]["n_questions"] == len(subset) and entry["pooled"]["n_boot"] == 300


def test_review_masks_on_the_synthetic_tree(synthetic_report, synthetic_tree_t4):
    """Per-category final sparsity (Spearman with the training questions), the Wanda sets deleted at the end and the
    counts against P5's ranges equal forensics' own numbers; without released masks their rows are missing."""
    root, rv = synthetic_tree_t4, synthetic_report["review"]
    train = {task: sizes[1] for task, sizes in questions.split_sizes(questions.read_rows(), 0).items()}
    tasks = list(paths.TASKS)
    for run in ("dt-n0d0", "dt-n0d0-t4", "dt-nonoise-t4", "dt-sigma0.005-t4", "dt-sigma0.02-t4"):
        final = forensics.run_sparsity(run, root).set_index("task")["final"]
        entry = rv["sparsity"]["masks"][run]
        assert entry["per_task"] == pytest.approx({t: final[t] for t in tasks})
        assert entry["mean"] == pytest.approx(final.mean())
        direct = stats.spearman_test([final[t] for t in tasks], [train[t] for t in tasks], seed=0)
        assert entry["spearman_vs_train"]["rho"] == pytest.approx(direct["rho"])
        assert entry["spearman_vs_train"]["p_perm"] == pytest.approx(direct["p_perm"])
    assert rv["sparsity"]["masks"]["authors_masks"] == {"missing": synthetic_report["released_masks"]["missing"]}
    assert all("missing" in value for value in rv["sparsity"]["versus_released"].values())
    transitions = forensics.run_transitions("dt-n0d0", root)
    ours = rv["wanda"]["sets"]["dt-n0d0"]
    assert ours["per_task"] == pytest.approx(dict(zip(transitions["task"], 100 * transitions["wanda_kept"]
                                                      / transitions["wanda"], strict=True)))
    assert ours["pooled"] == pytest.approx(100 * transitions["wanda_kept"].sum() / transitions["wanda"].sum())
    assert "missing" in rv["wanda"]["sets"]["authors_masks"]
    verdicts = {row["claim"].split(":")[0]: row["verdict"] for row in synthetic_report["verdicts"]
                if row["prediction"] == "P5" and "final sparsity" in row["claim"]}
    expected_runs = {results.on_hardware(run, gpu) for gpu in report_numbers.GPUS
                     for run in report_numbers.SPARSITY_RUNS
                     if report_numbers.sparsity_ranges(results.on_hardware(run, gpu))}
    assert set(rv["ranges"]["runs"]) == expected_runs
    for run, entry in rv["ranges"]["runs"].items():
        final = forensics.run_sparsity(run, root)["final"]
        for hypothesis, (low, high) in report_numbers.sparsity_ranges(run).items():
            counts = entry["ranges"][hypothesis]
            below = 0 if low is None else int((final < low).sum())
            above = 0 if high is None else int((final > high).sum())
            assert (counts["below"], counts["inside"], counts["above"]) == (below, len(final) - below - above, above)
        assert entry["mean_verdict"] == verdicts[run]


def test_review_masks_on_the_forensics_tree(forensics_report):
    """With released masks and the shared-start null: dt-n0d0 against the released masks category by category, the
    share of each Wanda set the released masks delete (forensics' null), partial runs missing, and the k-histogram
    against the shared start."""
    report, runs, released = forensics_report
    rv = report["review"]
    ours = forensics.run_sparsity("dt-n0d0", runs).set_index("task")["final"]
    theirs = report["released_masks"]["per_mask_percent"]
    versus = rv["sparsity"]["versus_released"]["dt-n0d0"]
    tasks = list(paths.TASKS)
    assert versus["n_tasks"] == 14 and versus["released_mean"] == pytest.approx(np.mean([theirs[t] for t in tasks]))
    assert versus["n_larger"] == sum(ours[t] > theirs[t] for t in tasks)
    assert versus["spearman"]["rho"] == pytest.approx(
        stats.spearman_test([ours[t] for t in tasks], [theirs[t] for t in tasks], seed=0)["rho"])
    assert rv["sparsity"]["masks"]["dt-keepall-t4"] == {"missing": ["dt-keepall-t4 (3 of 14 tasks)"]}
    assert rv["sparsity"]["masks"]["dt-nonoise"] == {"missing": ["dt-nonoise (2 of 14 tasks)"]}
    assert rv["ranges"]["runs"]["dt-nonoise"] == {"missing": ["dt-nonoise (2 of 14 tasks)"]}
    null = forensics.usable_null(runs, None, released=released)
    scaled = null["scaled"]
    deleted = rv["wanda"]["sets"]["authors_masks"]
    assert deleted["wanda_sets_of"] == null["run"] == "dt-n0d0" and rv["wanda"]["same_wanda_sets"]
    assert deleted["per_task"] == pytest.approx(
        {t: 100 * scaled["released_inside_wanda"][t] / scaled["wanda_size"][t] for t in tasks})
    assert deleted["min"] <= deleted["mean"] <= deleted["max"]
    entry = report["dt_runs"]["shared_start_null"]
    vs_null = entry["observed"]["vs_null"]
    assert vs_null == report_numbers.null_k_ratios(entry["observed"]["k"], entry["k_expected"])
    observed = {int(k): v for k, v in entry["observed"]["k"].items()}
    assert vs_null["k1"] == pytest.approx(observed[1] / entry["k_expected"][1])


def without(exclude) -> int:
    """The number of questions left out by ``exclude`` (the 92 repeats, or none)."""
    return 0 if exclude is None else len(exclude)


def test_review_seed_runs(synthetic_report, synthetic_tree_t4):
    """R1, R2: each seed run's accuracy and its paired difference to the reference run (without the repeats: both
    runs without them), and the mean and sample sd (n - 1) of the seeds, equal direct computations; dt-n0d0-rep is
    listed with its difference but kept out of the spread; the spreads are P1's and P7's."""
    root, rv = synthetic_tree_t4, synthetic_report["review"]
    keys, n_all = records.exclude_keys("repeats"), len(own_scores(root, "e-base:base"))
    for key, runs, reference, extra in (("dt_seeds", report_numbers.DT_SEEDS, "dt-n0d0", ["dt-n0d0-rep"]),
                                         ("fft_seeds", report_numbers.FFT_SEEDS, "fft-lr3e-6-d0", [])):
        group = rv[key]
        assert (group["runs"], group["reference"], group["extra"]) == (runs, reference, extra)
        assert group["basis"] == report_numbers.EXPLORATORY and set(group["roles"]) == {*runs, *extra}
        for which, exclude in (("all", None), ("without_repeats", keys)):
            block = group[which]
            macros = {run: macro_of(root, run, exclude=exclude) for run in (*runs, *extra)}
            for run in (*runs, *extra):
                assert block["accuracy"][run]["macro"] == pytest.approx(macros[run])
                assert block["accuracy"][run]["n_questions"] == n_all - without(exclude)
            values = np.array([macros[run] for run in runs])
            spread = block["spread"]
            assert spread["n"] == len(runs) and list(spread["runs"]) == runs and block["not_in_spread"] == []
            assert spread["mean"] == pytest.approx(values.mean())
            assert spread["sd"] == pytest.approx(values.std(ddof=1)) and spread["sd"] != pytest.approx(values.std())
            assert set(block["minus_reference"]) == {*runs, *extra} - {reference}
            for run, entry in block["minus_reference"].items():
                check_difference(entry, root, run, reference, exclude, n_all - without(exclude))
    p, without_p = synthetic_report["predictions"], synthetic_report["repeats"]["without"]
    assert rv["dt_seeds"]["all"]["spread"] == p["P1"]["dt_seeds"] == p["P7"]["dt_seeds"]
    assert rv["dt_seeds"]["without_repeats"]["spread"] == without_p["P7"]["dt_seeds"]
    assert rv["fft_seeds"]["all"]["spread"] == p["P7"]["fft_lr3e-6_seeds"]
    assert rv["fft_seeds"]["without_repeats"]["spread"] == without_p["P7"]["fft_lr3e-6_seeds"]
    assert rv["dt_seeds"]["all"]["minus_reference"]["dt-n0d0-rep"] == p["P1"]["repeat_minus_original"]


def test_review_dt_minus_fft_by_data_seed(synthetic_report, synthetic_tree_t4):
    """R3: DT minus FFT per data seed equals the difference of the macros (both runs without the repeats in the
    without-repeats rows); the mean of the three and its interval equal the six runs resampled together."""
    root, df = synthetic_tree_t4, synthetic_report["review"]["dt_minus_fft_by_data_seed"]
    keys, n_all = records.exclude_keys("repeats"), len(own_scores(root, "e-base:base"))
    assert df["pairs"] == {"data seed 0": ["dt-n0d0", "fft-lr3e-6-d0"], "data seed 1": ["dt-n0d1", "fft-lr3e-6-d1"],
                           "data seed 2": ["dt-n2d2", "fft-lr3e-6-d2"]}
    for which, exclude in (("all", None), ("without_repeats", keys)):
        for label, (dt, fft) in df["pairs"].items():
            check_difference(df[which][label], root, dt, fft, exclude, n_all - without(exclude))
        mean = df[which]["mean"]
        assert mean["estimate"] == pytest.approx(np.mean([df[which][label]["estimate"] for label in df["pairs"]]))
        arms = [run for pair in df["pairs"].values() for run in pair]
        scores = {run: records.question_scores(records.own(records.scored(run, "plain", root, exclude)))
                  for run in arms}
        matrices = {t: np.stack([scores[run][t].to_numpy() for run in arms]) for t in scores[arms[0]]}
        boot = stats.bootstrap_macro(matrices, n_boot=300, seed=0)
        direct = stats.interval(mean["estimate"], np.mean([boot[:, 2 * i] - boot[:, 2 * i + 1] for i in range(3)],
                                                          axis=0))
        assert (mean["ci_low"], mean["ci_high"], mean["se"]) == pytest.approx(
            (direct["ci_low"], direct["ci_high"], direct["se"]))
        assert mean["n_questions"] == n_all - without(exclude) and mean["n_boot"] == 300


def test_review_other_masks(synthetic_report, synthetic_tree_t4):
    """R4: per category, the 13 other masks' mean accuracy, the own mask's and the base model's equal the transfer
    records (both runs without the repeats in the without-repeats rows); the macros are P4's diagonal and
    off-diagonal means, own minus others is P4's number with its interval (the same resample), and the
    decomposition of the released masks' gain adds up."""
    root, om = synthetic_tree_t4, synthetic_report["review"]["other_masks"]
    keys = records.exclude_keys("repeats")
    for which, exclude, p4 in (("all", None, synthetic_report["predictions"]["P4"]),
                               ("without_repeats", keys, synthetic_report["repeats"]["without"]["P4"])):
        entry, transfer = om[which], records.scored(review.TRANSFER, "plain", root, exclude)
        base = records.task_accuracy(records.scored("e-base:base", "plain", root, exclude))
        assert entry["tasks"] == list(paths.TASKS)
        for task in paths.TASKS:
            t = paths.task_index(task)
            accuracy = 100 * transfer[transfer["eval_task"] == t].groupby("mask_task")["correct"].mean()
            assert len(accuracy) == 14
            got = entry["per_task"][task]
            assert got["own"] == pytest.approx(accuracy[t]) and got["base"] == pytest.approx(base[task])
            assert got["others"] == pytest.approx(accuracy.drop(t).mean())
            assert got["others_minus_base"] == pytest.approx(accuracy.drop(t).mean() - base[task])
        assert entry["others"]["estimate"] == pytest.approx(p4["off_diagonal_mean"])
        assert entry["own"]["estimate"] == pytest.approx(p4["diagonal_mean"])
        assert entry["base"]["estimate"] == pytest.approx(macro_of(root, "e-base:base", exclude=exclude))
        assert entry["others_minus_base"]["estimate"] == pytest.approx(
            p4["off_diagonal_mean"] - macro_of(root, "e-base:base", exclude=exclude))
        overall = p4["diagonal_minus_off_diagonal"]
        assert {k: entry["own_minus_others"][k] for k in ("estimate", "ci_low", "ci_high", "se")} == pytest.approx(
            {k: overall[k] for k in ("estimate", "ci_low", "ci_high", "se")})
        assert entry["n_questions"] == len(own_scores(root, "e-base:base")) - without(exclude)
    d = om["decomposition"]
    gain = macro_of(root, "e-authors:authors") - macro_of(root, "e-base:base")
    gain_without = macro_of(root, "e-authors:authors", exclude=keys) - macro_of(root, "e-base:base", exclude=keys)
    assert d["gain"] == pytest.approx(gain) and d["gain_without_repeats"] == pytest.approx(gain_without)
    assert d["repeats"] == pytest.approx(gain - gain_without)
    assert d["other_masks_minus_base"] == om["without_repeats"]["others_minus_base"]["estimate"]
    assert d["own_minus_other_masks"] == om["without_repeats"]["own_minus_others"]["estimate"]
    assert d["residual"] == pytest.approx(macro_of(root, "e-authors:authors", exclude=keys)
                                          - om["without_repeats"]["own"]["estimate"])
    assert abs(d["residual"]) > 0.01  # the synthetic transfer run is not e-authors:authors (other record seeds)
    assert d["repeats"] + d["other_masks_minus_base"] + d["own_minus_other_masks"] + d["residual"] == pytest.approx(
        d["gain"])
    text = "\n".join(review.other_masks_lines(om))
    fmt = report_numbers.fmt
    assert (f"{fmt(d['gain'], 3)} = {fmt(d['repeats'], 3, signed=True)} (the 92 repeats" in text
            and f") {fmt(d['own_minus_other_masks'], 3, signed=True)} (the category's own mask" in text)
    assert "Other masks minus base per category (without the repeats): biology " in text


def test_review_scorings(synthetic_report, synthetic_tree_t4):
    """R5: the shuffled runs and FFT at lr 1e-5 under every scoring, and minus the base model under the same scoring,
    equal direct computations (both runs without the repeats in the without-repeats rows)."""
    root, sc = synthetic_tree_t4, synthetic_report["review"]["scorings"]
    keys, n_all = records.exclude_keys("repeats"), len(own_scores(root, "e-base:base"))
    assert list(sc["models"]) == list(review.SCORED_RUNS) == ["dt-shufq", "fft-shufq", "fft-lr1e-5-d0"]
    assert {scoring: value["exploratory"] for scoring, value in sc["scorings"].items()} == {
        "plain": False, "option_only": False, "pmi": False, "pmi_token": True}
    for run, per_scoring in sc["models"].items():
        assert list(per_scoring) == list(review.RUN_SCORINGS)
        for scoring, entry in per_scoring.items():
            for which, exclude in (("all", None), ("without_repeats", keys)):
                assert entry[which]["accuracy"]["macro"] == pytest.approx(macro_of(root, run, scoring, exclude))
                check_difference(entry[which]["minus_base"], root, (run, scoring), ("e-base:base", scoring), exclude,
                                 n_all - without(exclude))


def test_review_repeats_by_run(synthetic_report, synthetic_tree_t4):
    """R6: every record source with plain records on the 14 categories (A100 first, then T4), counted on the 92
    repeats from its records directly, option-only where it has those records, with the DT runs' mean final
    sparsity; the partial run is named, not counted."""
    root, rb = synthetic_tree_t4, synthetic_report["review"]["repeats_by_run"]
    keys = records.exclude_keys("repeats")
    complete = [source for source in report_numbers.record_sources(root)
                if (ch := records.scored(source, "plain", root)) is not None and not records.is_partial(ch)]
    assert set(rb["sources"]) == set(complete) and rb["n_repeats"] == 92 and rb["basis"] == report_numbers.EXPLORATORY
    gpus = [entry["gpu"] for entry in rb["sources"].values()]
    assert gpus == sorted(gpus, key=lambda gpu: gpu != "A100") and "T4" in gpus
    assert rb["partial"] == ["dt-math-t4 (1 of 14 tasks)"]
    assert {"dt-n1d0", "dt-n0d1", "dt-n2d2", "dt-keepall", "dt-sharp1000", "fft-shufq", "e-base-t4:base"} <= set(
        rb["sources"])
    for source, entry in rb["sources"].items():
        assert entry["gpu"] == results.hardware(source)
        for scoring in ("plain", "option_only"):
            ch = records.scored(source, scoring, root)
            if scoring not in entry:
                assert scoring == "option_only" and (ch is None or records.is_partial(ch))
                continue
            on = report_numbers.restrict(ch, keys)
            assert entry[scoring]["correct"] == int(on["correct"].sum()) and entry[scoring]["n_questions"] == 92
            assert set(entry[scoring]["per_task"]) == {"health", "law"}
            assert sum(v["correct"] for v in entry[scoring]["per_task"].values()) == entry[scoring]["correct"]
        if source.startswith("dt-"):
            assert entry["final_sparsity_mean"] == pytest.approx(forensics.run_sparsity(source, root)["final"].mean())
        else:
            assert "final_sparsity_mean" not in entry
    assert "option_only" not in rb["sources"]["e-base-oldpq-t4:base"]  # plain records only
    counts = synthetic_report["review"]["repeats"]["counts"]
    for key, source in report_numbers.REPEAT_ARMS:
        assert rb["sources"][source]["plain"]["correct"] == counts[key]["correct"]


def section(text: str, heading: str) -> str:
    """The Markdown from ``heading`` to the next heading."""
    start = text.index(heading)
    end = text.find("\n#", start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def test_variant_summary_seed_rows(synthetic_report, synthetic_tree_t4):
    """R7: dt-n0d0's other seeds get the init-variant columns (accuracies from the records, the mask rows of
    forensics.variant_table) as rows marked "seed run" in the A100 summary; none on the T4 (no T4 copy)."""
    root, variants = synthetic_tree_t4, synthetic_report["variants"]
    assert set(variants["seed_runs"]) == {"A100"} and list(variants["seed_runs"]["A100"]) == report_numbers.SEED_RUNS
    reference, base = macro_of(root, "dt-n0d0"), macro_of(root, "e-base:base")
    for run, entry in variants["seed_runs"]["A100"].items():
        assert entry["accuracy"]["macro"] == pytest.approx(macro_of(root, run))
        assert entry["minus_dt_n0d0"]["estimate"] == pytest.approx(macro_of(root, run) - reference)
        assert entry["gain_over_base"]["estimate"] == pytest.approx(macro_of(root, run) - base)
        assert entry["option_only"]["macro"] == pytest.approx(macro_of(root, run, "option_only"))
        assert entry["option_only_minus_dt_n0d0"]["estimate"] == pytest.approx(
            macro_of(root, run, "option_only") - macro_of(root, "dt-n0d0", "option_only"))
    by_gpu = synthetic_report["dt_runs"]["by_gpu"]
    rows = by_gpu["A100"]["seed_runs"]
    assert [row["run"] for row in rows] == report_numbers.SEED_RUNS and by_gpu["T4"]["seed_runs"] == []
    assert dumps(rows) == dumps(forensics.variant_table(root, "", runs=report_numbers.SEED_RUNS))
    for row in rows:
        assert row["present"] and row["n_tasks"] == 14 and row["jaccard_vs_reference"] is not None
        assert row["final_mean"] == pytest.approx(forensics.run_sparsity(row["run"], root)["final"].mean())
    text = report_numbers.markdown(synthetic_report)
    a100 = section(text, "### Initialisation variants, A100 runs: summary")
    for row in rows:
        accuracy = report_numbers.ci(variants["seed_runs"]["A100"][row["run"]]["accuracy"])
        assert f"| {row['run']} (seed run) | 14 | {report_numbers.fmt(row['final_mean'], 3)} [" in a100
        assert f"| {accuracy} |" in a100
    assert "Rows marked 'seed run'" in a100 and "| dt-keepall | 14 |" in a100
    t4 = section(text, "### Initialisation variants, T4 runs: summary")
    assert "seed run" not in t4


@pytest.fixture(scope="module")
def pruned_report(synthetic_tree_t4, tmp_path_factory):
    """report_numbers on a copy of the synthetic tree without the A100 runs still being pulled (dt-keepall,
    dt-sharp1000) and without one seed run (dt-n2d2), with the synthetic report's resamples."""
    import shutil

    root = tmp_path_factory.mktemp("pruned") / "runs"
    shutil.copytree(synthetic_tree_t4, root, symlinks=True)
    for run in ("dt-keepall", "dt-sharp1000", "dt-n2d2"):
        shutil.rmtree(root / run)
    return report_numbers.collect(root, tmp_path_factory.mktemp("none"), n_boot=300, seed=0, seeds=(0,))


def dumps(value) -> str:
    """A report entry as JSON text (NaN included), to compare nested entries whole."""
    return json.dumps(value, default=records._json_default)


def test_review_without_the_optional_runs(synthetic_report, pruned_report):
    """Without dt-keepall and dt-sharp1000 nothing else changes: they read "not run" in the variant summary and are
    not counted on the repeats; without dt-n2d2 the DT spread is over the three other seeds (n - 1), its rows and
    the data-seed-2 difference (and so the mean of the three) read missing."""
    report = pruned_report
    rv, full = report["review"], synthetic_report["review"]
    for key in ("fft_seeds", "other_masks", "scorings"):
        assert dumps(rv[key]) == dumps(full[key])
    for which in review.WHICH:
        block, full_block = rv["dt_seeds"][which], full["dt_seeds"][which]
        assert block["accuracy"]["dt-n2d2"] == {"missing": ["dt-n2d2"]} and block["not_in_spread"] == ["dt-n2d2"]
        values = np.array([full_block["accuracy"][run]["macro"] for run in ("dt-n0d0", "dt-n1d0", "dt-n0d1")])
        assert block["spread"]["n"] == 3 and block["spread"]["mean"] == pytest.approx(values.mean())
        assert block["spread"]["sd"] == pytest.approx(values.std(ddof=1))
        assert block["minus_reference"]["dt-n2d2"] == {"missing": ["dt-n2d2"]}
        for run in ("dt-n1d0", "dt-n0d1", "dt-n0d0-rep"):
            assert block["minus_reference"][run] == full_block["minus_reference"][run]
        df, full_df = rv["dt_minus_fft_by_data_seed"][which], full["dt_minus_fft_by_data_seed"][which]
        assert df["data seed 2"] == {"missing": ["dt-n2d2"]} and df["mean"] == {"missing": ["dt-n2d2"]}
        assert df["data seed 0"] == full_df["data seed 0"] and df["data seed 1"] == full_df["data seed 1"]
    gone = {"dt-keepall", "dt-sharp1000", "dt-n2d2"}
    assert rv["repeats_by_run"]["sources"] == {source: entry for source, entry in
                                               full["repeats_by_run"]["sources"].items() if source not in gone}
    assert report["variants"]["seed_runs"]["A100"]["dt-n2d2"]["accuracy"] == {"missing": ["dt-n2d2"]}
    a100 = section(report_numbers.markdown(report), "### Initialisation variants, A100 runs: summary")
    assert "| dt-keepall | not run |" in a100 and "| dt-sharp1000 | not run |" in a100
    assert "| dt-n2d2 (seed run) | not run |" in a100 and "| dt-n1d0 (seed run) | 14 |" in a100


def test_review_markdown(synthetic_report, forensics_report, tmp_path):
    """The review section and the GiB labels are in the Markdown; files are replaced whole (no temporary left)."""
    for report, folder in ((synthetic_report, tmp_path / "synthetic"), (forensics_report[0], tmp_path / "forensics")):
        text = report_numbers.write(report, folder)[1].read_text()
        assert sorted(p.name for p in folder.iterdir()) == ["report_numbers.json", "report_numbers.md"]
        assert "## Numbers added in review" in text
        for heading in review_headings():
            assert heading in text, heading
        assert "| range | range basis | range % |" in text and "| range | basis |" not in text
        assert "peak GiB (train or eval run)" in text and "peak GB" not in text
        assert not re.search(r"\bnan\b", text.lower())
        for lines in markdown_tables(text):
            assert all(line.count("|") == lines[0].count("|") for line in lines), lines[0]
    assert "| FFT (lr 3e-6) vs our DT (dt-n0d0) | 92 |" in report_numbers.markdown(synthetic_report)
    assert "observed / shared start" in report_numbers.markdown(forensics_report[0])


def review_headings() -> list[str]:
    """The subsection headings of ``review.review_lines``."""
    return ["### BOS: each model with minus without",
            "### The 92 repeated test questions: correct answers and McNemar tests",
            "### Spearman: per-category gain vs the longest-option rule's accuracy",
            "### The base model minus chance", "### PMI gains over the base model, with and without the repeats",
            "### Failure cases: overlaps, categories, longest picks, examples (A100)",
            "### Per-category final sparsity", "### The Wanda sets deleted at the end",
            "### Per-category final sparsity against P5's ranges",
            "### Seed runs: accuracy, spread and differences to the reference run",
            "### DT minus FFT (lr 3e-6) per data seed", "### P4's other masks against the base model",
            "### Question-shuffled training and FFT at lr 1e-5 under other scorings",
            "### Correct answers on the 92 repeats, every run"]
