"""Tests for analysis.records on synthetic records with known answers (and the real seed-0 option table)."""

import numpy as np
import pandas as pd
import pytest

from analysis import records, results, shortcut
from dmask import paths
from dmask import records as drec


def make_records(questions: list[list[tuple[bool, float, int]]], mask_task: int = 3, eval_task: int = 3):
    """Records from questions given as [(correct, loss, n_tok), ...] per option."""
    rows = {name: [] for name in drec.COLUMNS}
    for test_idx, options in enumerate(questions):
        for opt_idx, (correct, loss, n_tok) in enumerate(options):
            for name, value in (("mask_task", mask_task), ("eval_task", eval_task), ("test_idx", test_idx),
                                ("opt_idx", opt_idx), ("correct", correct), ("loss", loss), ("n_tok", n_tok)):
                rows[name].append(value)
    return drec.from_rows(rows)


def save_source(root, run: str, setting: str, variants: dict) -> str:
    """Write records under ``<root>/<run>/eval/<setting>`` and return the record source name."""
    for variant, rec in variants.items():
        drec.save(rec, str(root / run / "eval" / setting), variant, {"label": setting})
    return f"{run}:{setting}"


def policy_records(options: pd.DataFrame, loss: np.ndarray, mask_task: int | None = None) -> dict:
    """Records over the real option table with the given per-option losses (mask_task None: own task)."""
    labels = options["task_index"].to_numpy() if mask_task is None else np.full(len(options), mask_task)
    columns = {"mask_task": labels, "eval_task": options["task_index"], "test_idx": options["test_idx"],
               "opt_idx": options["opt_idx"], "correct": options["correct"], "loss": loss, "n_tok": options["n_tok"]}
    return drec.from_rows({name: np.array(values) for name, values in columns.items()})  # writable copies


def test_tie_rule_and_duplicates():
    rec = make_records([[(False, 1.0, 1), (True, 1.0, 1), (True, 0.5, 1)],  # first strict minimum: option 2
                        [(True, 2.0, 1), (False, 2.0, 1)],  # tie: the first option wins
                        [(True, 0.3, 1), (True, 0.3, 1), (False, 0.9, 1)]])  # duplicate correct options
    ch = records.choices(rec)
    assert ch["opt_idx"].tolist() == [2, 0, 0]
    assert ch["correct"].tolist() == [True, True, True]
    assert records.accuracy_by_pair(ch) == drec.accuracy(rec) == {(3, 3): 100.0}


def test_pmi_and_option_only(tmp_path):
    # plain mean losses [2.0, 2.5] -> option 0; null mean losses [0.5, 2.0] -> option 0;
    # PMI score = loss * n_tok - null loss * n_tok = [4 - 1, 7.5 - 6] = [3, 1.5] -> option 1
    plain = make_records([[(False, 2.0, 2), (True, 2.5, 3)]])
    null = make_records([[(False, 0.5, 2), (True, 2.0, 3)]])
    source = save_source(tmp_path, "e-x", "x", {"plain": plain, "null": null})
    assert records.scored(source, "plain", tmp_path)["opt_idx"].tolist() == [0]
    assert records.scored(source, "option_only", tmp_path)["opt_idx"].tolist() == [0]
    pmi = records.scored(source, "pmi", tmp_path)
    assert pmi["opt_idx"].tolist() == [1] and pmi["correct"].tolist() == [True]
    assert records.scored(source, "bos", tmp_path) is None  # missing variants: None, never invented


def test_task_accuracy_and_macro_equal_dmask():
    rng = np.random.default_rng(0)
    parts = []
    for t in range(4):
        questions = [[(bool(rng.random() < 0.3), float(rng.integers(0, 3)), 1) for _ in range(4)] for _ in range(25)]
        parts.append(make_records(questions, mask_task=t, eval_task=t))
    rec = drec.concat(parts)
    acc = records.task_accuracy(records.choices(rec))
    assert list(acc) == list(paths.TASKS[:4])
    assert acc == drec.per_task(drec.accuracy(rec))
    assert records.macro(acc) == drec.macro_mean(drec.accuracy(rec))


def test_longest_picker_matches_the_shortcut_and_the_subsets(context):
    """Records that always choose the first longest option score the shortcut's first-index rule exactly, 0% on
    questions whose answer is strictly shorter, 100% where it is the unique longest."""
    options, rules = context
    ch = records.choices(policy_records(options, -options["n_char"].to_numpy(dtype=np.float32)))
    acc = records.task_accuracy(ch)
    expected = 100 * rules.groupby("task")["longest_first_char"].mean()
    for task in paths.TASKS:
        assert acc[task] == pytest.approx(expected[task])
    subsets = records.subset_accuracy(ch, "char")
    assert subsets["shorter"]["macro"] == 0.0
    assert subsets["unique_longest"]["macro"] == 100.0
    n = {rel: subsets[rel]["n_questions"] for rel in shortcut.RELATIONS}
    assert sum(n.values()) == 3014
    assert n["shorter"] == (rules["rel_char"] == "shorter").sum()
    agreement = records.longest_agreement(ch, "char")
    assert agreement["macro"] == 100.0
    assert 0 < agreement["expected_random_macro"] < 100


def test_alignment_check(context):
    options = context[0]
    rec = policy_records(options, np.zeros(len(options), dtype=np.float32))
    assert records.check_alignment(rec) == {"rows": len(options), "missing": 0, "correct_mismatch": 0,
                                            "n_tok_mismatch": 0}
    rec["correct"][5] = ~rec["correct"][5]
    rec["n_tok"][7] += 1
    assert records.check_alignment(rec)["correct_mismatch"] == 1
    assert records.check_alignment(rec)["n_tok_mismatch"] == 1


def test_paired_bootstrap(context):
    options = context[0]
    rng = np.random.default_rng(0)
    a = records.choices(policy_records(options, rng.random(len(options)).astype(np.float32)))
    b = records.choices(policy_records(options, -options["n_char"].to_numpy(dtype=np.float32)))
    d1 = records.paired_difference(a, b, n_boot=2000, seed=0)
    assert d1 == records.paired_difference(a, b, n_boot=2000, seed=0)  # seeded
    assert d1["estimate"] == pytest.approx(records.macro(records.task_accuracy(a)) -
                                           records.macro(records.task_accuracy(b)))
    assert d1["ci_low"] < d1["estimate"] < d1["ci_high"]
    assert d1["mde"] == pytest.approx(2.8016 * d1["se"], rel=1e-4)
    assert d1["n_questions"] == 3014
    same = records.paired_difference(a, a, n_boot=500, seed=0)
    assert (same["estimate"], same["ci_low"], same["ci_high"], same["se"]) == (0.0, 0.0, 0.0, 0.0)
    # the longest-option rule as an arm: the first-longest picker beats random tie-breaking by the first-index gap
    rule = records.rule_table("longest", "char")
    d2 = records.paired_difference(b, rule, n_boot=500, seed=0)
    assert d2["estimate"] == pytest.approx(shortcut.summarize(context[1]).loc["macro", "longest_first_char"]
                                           - shortcut.summarize(context[1]).loc["macro", "longest_char"])


def test_gain_correlation(context):
    rate = shortcut.longest_option_rate(context[1])
    out = records.gain_correlation({task: 2 * r for task, r in rate.items()}, seed=0)
    assert out["rho"] == pytest.approx(1.0) and out["p_perm"] < 0.001
    assert records.gains({"biology": 30.0, "law": 20.0}, {"biology": 10.0, "math": 1.0}) == {"biology": 20.0}


def test_transfer_summary_known_matrix(context):
    """Own mask always right; every other mask always picks the first option (accuracy a_t on task t)."""
    options = context[0]
    parts = []
    for m in range(len(paths.TASKS)):
        loss = np.where(options["task_index"] == m, np.where(options["correct"], 0.0, 1.0), 0.0)
        parts.append(policy_records(options, loss.astype(np.float32), mask_task=m))
    ch = records.choices(drec.concat(parts))
    assert records.is_transfer(ch)
    out = records.transfer_summary(ch, n_boot=300, seed=0)
    first_right = 100 * options[options["opt_idx"] == 0].groupby("task_index")["correct"].mean()
    a = first_right.sort_index().to_numpy()
    matrix = np.array(out["matrix"])
    assert np.allclose(np.diagonal(matrix), 100.0)
    assert np.allclose(matrix[~np.eye(14, dtype=bool)], np.repeat(a[None, :], 14, axis=0)[~np.eye(14, dtype=bool)])
    for j, task in enumerate(paths.TASKS):
        assert out["by_eval_task"][task]["estimate"] == pytest.approx(100 - a[j])
        assert out["by_mask"][task]["estimate"] == pytest.approx(100 - np.delete(a, j).mean())
        ci = out["by_eval_task"][task]
        assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    assert out["overall"]["estimate"] == pytest.approx(100 - a.mean())
    assert out["overall"] == records.transfer_summary(ch, n_boot=300, seed=0)["overall"]


def test_failure_cases(context):
    options = context[0]
    base = records.choices(policy_records(options, np.zeros(len(options), dtype=np.float32), mask_task=-1))
    oracle = records.choices(policy_records(options, np.where(options["correct"], 0.0, 1.0).astype(np.float32)))
    cases = records.failure_cases(base, oracle)
    assert set(cases["case"]) == {"fixed"}
    assert len(cases) == (~base["correct"]).sum()
    longest = records.choices(policy_records(options, -options["n_char"].to_numpy(dtype=np.float32)))
    cases = records.failure_cases(base, longest)
    wrong_longest = cases[cases["case"] == "longest_wrong"]
    assert len(wrong_longest) > 0 and wrong_longest["chose_longest_char_run"].all()
    row = cases.iloc[0]
    assert row["run_pick"] in options[(options["task"] == row["task"]) &
                                      (options["test_idx"] == row["test_idx"])]["option"].tolist()


def test_report_on_the_synthetic_tree(synthetic_tree):
    out = records.report("dt-n0d0", "e-base:base", n_boot=300, root=synthetic_tree)
    assert out["alignment"]["missing"] == out["alignment"]["correct_mismatch"] == 0
    assert set(out["scorings"]) == set(records.SCORINGS)
    run_json = results.read_json("dt-n0d0", "run.json", synthetic_tree)
    assert out["scorings"]["plain"]["macro"] == pytest.approx(run_json["mean_accuracy"]["plain"])
    assert "difference_pmi" in out["baseline"] and "gain_vs_longest_rate" in out["baseline"]
    transfer = records.report("e-authors-transfer:authors", None, n_boot=200, root=synthetic_tree)
    summary = results.read_json("e-authors-transfer", "summary.json", synthetic_tree)["results"]["authors"]["plain"]
    assert np.allclose(transfer["transfer"]["matrix"], summary["matrix"])
    assert transfer["scorings"]["plain"]["macro"] == pytest.approx(summary["mean"])
    assert records.report("dt-missing", None, root=synthetic_tree) is None


def test_exploratory_scorings_known_choices(tmp_path):
    """plain_sum (summed CE) and pmi_token (mean CE with minus without the question) on hand-computed questions."""
    # question 0: plain [2.0, 2.5] n_tok [2, 3] -> sums [4, 7.5]; null [0.5, 2.0] -> per-token PMI [1.5, 0.5]
    # question 1: plain [2.0, 1.2] n_tok [1, 4] -> sums [2, 4.8]; null [1.5, 1.0] -> summed PMI [0.5, 0.8],
    #             per-token PMI [0.5, 0.2]
    plain = make_records([[(False, 2.0, 2), (True, 2.5, 3)], [(False, 2.0, 1), (True, 1.2, 4)]])
    null = make_records([[(False, 0.5, 2), (True, 2.0, 3)], [(False, 1.5, 1), (True, 1.0, 4)]])
    source = save_source(tmp_path, "e-x", "x", {"plain": plain, "null": null})
    picks = {scoring: records.scored(source, scoring, tmp_path)["opt_idx"].tolist()
             for scoring in ("plain", "plain_sum", "option_only", "pmi", "pmi_token")}
    assert picks == {"plain": [0, 1], "plain_sum": [0, 0], "option_only": [0, 1], "pmi": [1, 0], "pmi_token": [1, 1]}
    assert {s for s, spec in records.SCORINGS.items() if spec.exploratory} == {"plain_sum", "pmi_token",
                                                                               "bos_pmi_token"}
    assert records.SCORINGS["pmi"] == records.Scoring("plain", "null", "pmi")  # the pre-registered summed PMI


def test_pmi_needs_the_same_answer_tokens(tmp_path):
    plain = make_records([[(False, 2.0, 2), (True, 2.5, 3)]])
    null = make_records([[(False, 0.5, 2), (True, 2.0, 4)]])  # one option counted with another token number
    source = save_source(tmp_path, "e-x", "x", {"plain": plain, "null": null})
    for scoring in ("pmi", "pmi_token"):
        with pytest.raises(ValueError, match="n_tok"):
            records.scored(source, scoring, tmp_path)
    assert records.scored(source, "plain_sum", tmp_path)["opt_idx"].tolist() == [0]  # needs no null records


def test_exclude_the_repeated_questions(context):
    options = context[0]
    keys = records.exclude_keys("repeats")
    assert records.exclude_keys(None) is None and records.exclude_keys("none") is None
    assert len(keys) == 92 and keys.names == ["eval_task", "test_idx"]
    with pytest.raises(ValueError):
        records.exclude_keys("no_such_subset")
    ch = records.choices(policy_records(options, np.zeros(len(options), dtype=np.float32)))
    kept = records.drop_questions(ch, keys)
    assert len(kept) == 3014 - 92
    index = pd.MultiIndex.from_arrays([kept["eval_task"], kept["test_idx"]])
    assert not index.isin(keys).any()
    summary = records.exclusion_summary("repeats", keys)
    assert summary["n_questions"] == 92 and summary["per_task"] == {"health": 46, "law": 46}
    # a transfer table loses every mask's copy of the 92 questions
    parts = [policy_records(options, np.zeros(len(options), dtype=np.float32), mask_task=m) for m in range(2)]
    both = records.drop_questions(records.choices(drec.concat(parts)), keys)
    assert len(both) == 2 * (3014 - 92)
    # the bootstrap and every statistic then run on the remaining questions; the macro still has 14 categories
    boot = records.bootstrap_arms({"x": kept}, n_boot=200, seed=0)
    assert boot["n_questions"] == 3014 - 92 and len(records.task_accuracy(kept)) == 14


def test_partial_records(context):
    options = context[0]
    ch = records.choices(policy_records(options, np.zeros(len(options), dtype=np.float32)))
    math = ch[ch["eval_task"] == paths.TASKS.index("math")]
    assert not records.is_partial(ch) and records.covered_tasks(ch) == list(paths.TASKS)
    assert records.is_partial(math) and records.covered_tasks(math) == ["math"]
    assert "PARTIAL: 1 of 14" in records.partial_note(["math"])
    # a comparison on the categories both have: the other categories are skipped, not counted as 0
    d = records.paired_difference(math, ch, n_boot=200, seed=0)
    assert d["estimate"] == 0.0 and d["n_questions"] == len(math)
    empty = records.bootstrap_arms({"a": math, "b": ch[ch["eval_task"] == 0]}, n_boot=50, seed=0)
    assert empty["tasks"] == [] and np.isnan(empty["observed"]["a"])  # nothing in common: NaN, no crash


def test_report_flags_hardware_partial_and_exclusion(synthetic_tree_t4):
    root = synthetic_tree_t4
    out = records.report("dt-n0d0-t4", n_boot=200, root=root)  # baseline "auto": the base model on the T4
    assert out["hardware"] == "T4" and out["baseline"]["source"] == "e-base-t4:base"
    assert out["baseline"]["same_hardware"] and not out["partial"] and out["n_tasks"] == 14
    assert out["scorings"]["pmi_token"]["exploratory"] and not out["scorings"]["pmi"]["exploratory"]
    assert {f"difference_{s}" for s in ("plain_sum", "option_only", "pmi", "pmi_token")} <= set(out["baseline"])
    partial = records.report("dt-math-t4", n_boot=200, root=root)
    assert partial["partial"] and partial["tasks"] == ["math"] and partial["n_questions"] == 338
    assert set(partial["baseline"]["gain_per_task"]) == {"math"}
    assert records.report("e-base:base", n_boot=100, root=root).get("baseline") is None  # no baseline for itself
    without = records.report("dt-n0d0", n_boot=200, root=root, exclude="repeats")
    assert without["exclude"]["n_questions"] == 92 and without["n_questions"] == 3014 - 92
    assert without["baseline"]["difference"]["n_questions"] == 3014 - 92
