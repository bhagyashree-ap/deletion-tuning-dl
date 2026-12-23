"""Every number the report quotes, in one JSON and one Markdown table, from the data and the pulled results.

    python -m analysis.report_numbers [--root RUNS] [--masks DIR] [--n_boot 10000] [--seed 0] [--out figures/data]

writes ``report_numbers.json`` and ``report_numbers.md`` (docs/analysis.md describes each number). Sections:

- ``status``: every run of the run list (A100, then Kaggle T4), then any other run folder: GPU, pulled, finished
  (DONE), complete, and how many of the 14 categories its records cover;
- ``rules``: chance and the answer-length rules on the test split (seeds 0, 1, 2; no model);
- ``released_masks``: forensics of the authors' 14 masks: sparsity, core, union, the k-histogram against independence
  (pre-registered), pairwise overlaps (all deletions, outside the k = 14 core), dispersion; exploratory: the
  dispersion of the core and of each mask outside it, and the shared-start null (expected k-histogram and overlaps,
  and the overlaps outside our Wanda sets);
- ``accuracy``: macro accuracy (95% bootstrap interval) of every record source under every scoring found (the
  exploratory scorings marked), and of the rules on the same questions;
- ``runs``: each record source's plain accuracy and its gain over the base model on the same GPU and data;
- ``verdicts``: each pre-registered prediction's verdict (holds / fails / not run, or the outcome it names) against
  its threshold in ``analysis.plan``, on all questions and without the 92 repeated test questions;
- ``predictions``: the quantities behind P1-P7 (docs/plan.md), each with its threshold and a mechanical check;
- ``repeats``: the test questions that repeat a training question (``questions.REPEAT_SUBSETS``): counts, accuracy
  on them, and P1, P2, P3, P4 and P7 recomputed without the 92 repeats;
- ``variants``: the initialisation variants and dt-n0d0's other seeds (``seed_runs``) minus dt-n0d0 on the same
  GPU, the repeat floors (nondeterminism), and A100 minus T4 for the same evaluation;
- ``steps``: dt-n0d0's masks at steps 100, 200 and 300 (e-dt-steps);
- ``dt_runs``: initial and final sparsity, mask transitions and P5's overlap table of the pulled DT runs; per GPU
  type (``by_gpu``) P5's tables with the released-mask cells and ratios (each cell and ratio with its basis) and the
  init-variant table; exploratory: the dispersion of the mask parts, our masks vs the released ones, the same
  settings on two GPUs, and the shared-start null (cached by ``analysis.forensics`` under ``--out``);
- ``compute``: trainable parameters, GPU time and peak memory per run, and per method and GPU type;
- ``failure_cases``: how many questions the main runs fix or break relative to the base model;
- ``review``: the numbers reviewers of the report asked for (``analysis.review``; exploratory unless marked).

Labels: a threshold's basis is pre-registered (docs/plan.md), a reading added after results, an analogy (FFT), a
number reported without a threshold, or exploratory (not pre-registered: analyses added after the plan).

A number whose inputs are missing is reported as ``{"missing": [...]}`` naming what it needs; nothing is filled in
from elsewhere. Records covering fewer than the 14 categories (a cut run, or dt-math-t4) are *partial*: every
prediction and comparison names them as missing (``"<source> (k of 14 tasks)"``), and the accuracy and runs tables
show them with their categories, never as a 14-category macro. Runs on different GPUs (A100 on NYU HPC, T4 on
Kaggle) are only compared in the A100-vs-T4 rows; every other comparison stays on one GPU type.
"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from analysis import (
    FIGURE_DATA_DIR,
    forensics,
    local_path,
    plan,
    portable_path,
    questions,
    records,
    results,
    runs_root,
    shortcut,
    stats,
)
from dmask import paths

EVAL_SOURCES = {
    "e-base:base": "base model",
    "e-authors:authors": "authors' released masks, own category",
    "e-authors-transfer:authors": "authors' released masks, own category (transfer run)",
    "e-authors-parts:authors/core_only": "released masks: the k = 14 core only",
    "e-authors-parts:authors/tail_only": "released masks without the k = 14 core",
    "e-authors-parts:authors/half": "released masks: a random half of each mask",
    "e-authors-parts:authors/random_count": "random positions, each mask's per-layer count",
    "e-dt-steps:step100": "dt-n0d0's masks at step 100",
    "e-dt-steps:step200": "dt-n0d0's masks at step 200",
    "e-dt-steps:step300": "dt-n0d0's masks at step 300",
    "e-base-t4:base": "base model (T4)",
    "e-authors-t4:authors": "authors' released masks, own category (T4)",
    "e-base-oldpq-t4:base": "base model, older parquet revision 95f42cf8 (T4)",
    "e-authors-oldpq-t4:authors": "authors' released masks, older parquet revision 95f42cf8 (T4)",
}
RULES = {  # (rule, unit) -> description; scored with the authors' correctness rule, as the models are
    ("chance_authors", "char"): "rule: uniform random guess",
    ("longest", "char"): "rule: longest option in characters (random tie-break)",
    ("longest_first", "char"): "rule: longest option in characters (first on ties)",
    ("shortest", "char"): "rule: shortest option in characters",
    ("longest", "tok"): "rule: longest option in tokens (random tie-break)",
}
DT_SEEDS = ["dt-n0d0", "dt-n1d0", "dt-n0d1", "dt-n2d2"]
SEED_RUNS = DT_SEEDS[1:]  # dt-n0d0's other noise and data seeds: rows of the variant summary, marked as seed runs
FFT_SEEDS = ["fft-lr3e-6-d0", "fft-lr3e-6-d1", "fft-lr3e-6-d2"]
FFT_RUNS = [*FFT_SEEDS, "fft-lr1e-5-d0"]
BASE, AUTHORS, DT, FFT = "e-base:base", "e-authors:authors", "dt-n0d0", "fft-lr3e-6-d0"
INIT_VARIANTS = ["dt-nonoise", "dt-randpos", "dt-sigma0.005", "dt-sigma0.02", "dt-keepall", "dt-sharp1000"]
SPARSITY_RUNS = ["dt-n0d0", *plan.PREDICTED_SPARSITY, "dt-randpos", "dt-keepall"]  # P5's sparsity rows
TRANSFORMS = ["core_only", "tail_only", "half", "random_count"]
STEPS = (100, 200, 300)
GPUS = ("A100", "T4")
LONGEST_SCORINGS = ("plain", "plain_sum", "option_only", "pmi", "pmi_token")  # "chose a longest option" per scoring
N_TASKS = records.N_TASKS


def record_sources(root=None) -> dict[str, str]:
    """Return every record source the report uses and what it is.

    The eval settings above, the training runs of the run list (A100, then T4), then the record sources of any other
    run folder found under the runs root (``root``, default ``$DL3_RESULTS/runs``), so new runs are never skipped.
    """
    out = {**EVAL_SOURCES, **{run: what for run, what in results.KNOWN_RUNS.items()
                              if run.startswith(("dt-", "fft-"))}}
    for run in results.present_runs(root):
        if run.startswith("e-"):
            for setting in results.eval_settings(run, root):
                out.setdefault(f"{run}:{setting}",
                               f"{results.KNOWN_RUNS.get(run, 'not in the run list')} ({setting})")
        elif run.startswith(("dt-", "fft-")):
            out.setdefault(run, results.KNOWN_RUNS.get(run, "not in the run list"))
    return out


def arm(spec) -> tuple[str, str]:
    """Return ``(record source, scoring)``; a bare source means the paper's scoring, ``plain``."""
    return spec if isinstance(spec, tuple) else (spec, "plain")


def name(spec) -> str:
    """Return a readable name of an arm: ``source`` or ``source (scoring)``."""
    source, scoring = arm(spec)
    return source if scoring == "plain" else f"{source} ({scoring})"


def sign(interval: dict) -> str:
    """Return where a 95% interval lies relative to 0: ``above 0``, ``below 0`` or ``includes 0``."""
    if interval["ci_low"] > 0:
        return "above 0"
    return "below 0" if interval["ci_high"] < 0 else "includes 0"


class Numbers:
    """The scored records of the pulled runs (cached) and the bootstrap comparisons built on them.

    ``exclude`` ((eval_task, test_idx) keys, e.g. ``records.exclude_keys("repeats")``) leaves those questions out of
    every number. ``choices`` treats a partial record set (fewer than 14 categories) as missing, so no prediction or
    comparison is computed from it; ``records`` and the ``*_any`` methods accept it, for the flagged tables.
    """

    def __init__(self, root=None, n_boot: int = stats.N_BOOT, seed: int = 0, exclude: pd.MultiIndex | None = None):
        self.root, self.n_boot, self.seed, self.exclude = root, n_boot, seed, exclude
        self._cache: dict = {}

    def records(self, spec) -> pd.DataFrame | None:
        """Return the per-question choices of an arm (``records.scored``), partial or not; None if missing."""
        key = arm(spec)
        if key not in self._cache:
            self._cache[key] = records.scored(key[0], key[1], self.root, self.exclude)
        return self._cache[key]

    def tasks(self, spec) -> list[str] | None:
        """Return the categories an arm's records cover (None if missing)."""
        ch = self.records(spec)
        return None if ch is None else records.covered_tasks(ch)

    def choices(self, spec) -> pd.DataFrame | None:
        """Return the per-question choices of an arm, or None if its records are missing or partial."""
        ch = self.records(spec)
        return None if ch is None or records.is_partial(ch) else ch

    def missing(self, *specs) -> dict | None:
        """Return ``{"missing": [...]}`` naming the arms without records or with partial ones, or None."""
        gone = []
        for spec in specs:
            tasks = self.tasks(spec)
            if tasks is None:
                gone.append(name(spec))
            elif len(tasks) < N_TASKS:
                gone.append(f"{name(spec)} ({len(tasks)} of {N_TASKS} tasks)")
        return {"missing": gone} if gone else None

    def macro(self, spec, per_task: bool = False) -> dict:
        """Return an arm's macro accuracy with its bootstrap interval (and the per-task accuracies)."""
        if gone := self.missing(spec):
            return gone
        ch = self.choices(spec)
        acc = records.task_accuracy(ch)
        boot = records.bootstrap_arms({"x": ch}, n_boot=self.n_boot, seed=self.seed)
        out = {"macro": records.macro(acc), **boot["intervals"]["x"], "n_questions": boot["n_questions"]}
        return {**out, "per_task": acc} if per_task else out

    def macro_any(self, spec, per_task: bool = False) -> dict:
        """Return ``macro`` for a complete arm; for a partial one, the mean over its categories (``mean_over_tasks``,
        with ``partial``, ``n_tasks`` and ``tasks``), never under the name ``macro``."""
        ch = self.records(spec)
        if ch is None:
            return {"missing": [name(spec)]}
        if not records.is_partial(ch):
            return self.macro(spec, per_task)
        acc = records.task_accuracy(ch)
        boot = records.bootstrap_arms({"x": ch}, n_boot=self.n_boot, seed=self.seed)
        interval = {key: value for key, value in boot["intervals"]["x"].items() if key != "estimate"}
        out = {"partial": True, "n_tasks": len(acc), "tasks": list(acc), "mean_over_tasks": records.macro(acc),
               **interval, "n_questions": boot["n_questions"]}
        return {**out, "per_task": acc} if per_task else out

    def difference(self, a, b, subset: pd.MultiIndex | None = None) -> dict:
        """Return the paired macro difference a - b (points), with interval and MDE; optionally on a question subset."""
        if gone := self.missing(a, b):
            return gone
        ta, tb = self.choices(a), self.choices(b)
        if subset is not None:
            ta, tb = restrict(ta, subset), restrict(tb, subset)
        return named(a, b, records.paired_difference(ta, tb, n_boot=self.n_boot, seed=self.seed))

    def difference_any(self, a, b) -> dict:
        """Return ``difference``, or for a partial arm the paired difference on the categories both have (flagged)."""
        ta, tb = self.records(a), self.records(b)
        if ta is None or tb is None:
            return {"missing": [name(spec) for spec, t in ((a, ta), (b, tb)) if t is None]}
        if not (records.is_partial(ta) or records.is_partial(tb)):
            return self.difference(a, b)
        out = named(a, b, records.paired_difference(ta, tb, n_boot=self.n_boot, seed=self.seed))
        tasks = sorted(set(records.covered_tasks(ta)) & set(records.covered_tasks(tb)), key=paths.TASKS.index)
        return {**out, "partial": True, "n_tasks": len(tasks), "tasks": tasks}

    def gain_fraction(self, part, full, base) -> dict:
        """Return the share of ``full``'s gain over ``base`` that ``part`` reaches: (part - base) / (full - base).

        The interval is the percentile interval of the ratio over the same resamples (all three arms resampled
        together); it is unreliable when the full gain's own interval includes 0 (``full_gain_sign``).
        """
        if gone := self.missing(part, full, base):
            return gone
        boot = records.bootstrap_arms({"base": self.choices(base), "part": self.choices(part),
                                       "full": self.choices(full)}, n_boot=self.n_boot, seed=self.seed)
        obs, draws = boot["observed"], boot["boot"]
        part_gain, full_gain = obs["part"] - obs["base"], obs["full"] - obs["base"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (draws[:, 1] - draws[:, 0]) / (draws[:, 2] - draws[:, 0])
        ratios = ratios[np.isfinite(ratios)]
        full_interval = stats.interval(full_gain, draws[:, 2] - draws[:, 0])
        return {"part": name(part), "full": name(full), "base": name(base), "part_gain": part_gain,
                "full_gain": full_gain, "full_gain_ci": [full_interval["ci_low"], full_interval["ci_high"]],
                "full_gain_sign": sign(full_interval),
                "fraction": part_gain / full_gain if full_gain else float("nan"),
                "ci_low": float(np.percentile(ratios, 2.5)) if len(ratios) else float("nan"),
                "ci_high": float(np.percentile(ratios, 97.5)) if len(ratios) else float("nan"),
                "n_questions": boot["n_questions"], "n_boot": self.n_boot}


def named(a, b, difference: dict) -> dict:
    """Return a ``records.paired_difference`` result with the arms' names in ``a`` / ``b`` and their macro accuracies
    in ``a_macro`` / ``b_macro``."""
    return {**difference, "a": name(a), "b": name(b), "a_macro": difference["a"], "b_macro": difference["b"]}


def subset_keys(relation: str, unit: str = "char") -> pd.MultiIndex | None:
    """Return the (task index, test_idx) keys of the questions whose answer has a length relation (``shortcut``)."""
    rules = records.question_context()[1]
    if f"rel_{unit}" not in rules:
        return None
    chosen = rules[rules[f"rel_{unit}"] == relation]
    return pd.MultiIndex.from_arrays([chosen["task_index"].astype(int), chosen["test_idx"].astype(int)])


def restrict(ch: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    """Keep the own-block choices of the questions in ``keys``."""
    blocks = records.own(ch)
    index = pd.MultiIndex.from_arrays([blocks["eval_task"].astype(int), blocks["test_idx"].astype(int)])
    return blocks[index.isin(keys)]


def within(value: dict, target: float, tolerance: float | None) -> dict:
    """Add the distance of a macro accuracy from a target (and whether it is within the tolerance)."""
    if "missing" in value:
        return value
    out = {**value, "target": target, "minus_target": value["macro"] - target,
           "target_in_ci": bool(value["ci_low"] <= target <= value["ci_high"])}
    if tolerance is not None:
        out.update(tolerance=tolerance, within_tolerance=bool(abs(value["macro"] - target) <= tolerance))
    return out


def spread(values: dict[str, float]) -> dict:
    """Return the mean, standard deviation (n - 1) and range of a few runs' macro accuracies."""
    if not values:
        return {"missing": ["all runs"]}
    array = np.array(list(values.values()))
    return {"runs": values, "n": len(array), "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if len(array) > 1 else float("nan"),
            "min": float(array.min()), "max": float(array.max())}


def seed_macros(n: Numbers, runs: list[str]) -> dict[str, float]:
    """Return the macro accuracy of each complete run among ``runs`` (missing and partial runs left out)."""
    return {run: n.macro(run)["macro"] for run in runs if n.choices(run) is not None}


def seed_runs_on(gpu: str, root=None) -> list[str]:
    """Return the seed runs (``SEED_RUNS``, A100 names) shown on a GPU type: those of the run list (the A100 runs, not
    run yet or not) and any pulled copy (no T4 copy is planned)."""
    present = set(results.present_runs(root))
    return [base for base in SEED_RUNS if (run := results.on_hardware(base, gpu)) in results.KNOWN_RUNS
            or run in present]


# ---------------------------------------------------------------------------------------------- data, no model

def rules_section(seeds=(0, 1, 2)) -> dict:
    """Return chance and the answer-length rules (macro and pooled, %), per split seed; per category for seed 0."""
    rows = questions.read_rows()
    tokenizer = questions.load_length_tokenizer()
    columns = ["n_questions", "chance", "chance_authors", "longest_char", "longest_char_index", "longest_first_char",
               "longest_first_char_index", "shortest_char", "share_shorter_char", "share_tied_longest_char",
               "share_unique_longest_char", "longest_tok", "longest_first_tok", "share_shorter_tok",
               "share_unique_longest_tok"]
    out = {"tokens": tokenizer is not None, "seeds": {}}
    for seed in seeds:
        summary = shortcut.seed_summary(seed, rows, tokenizer)
        keep = [c for c in columns if c in summary.columns]
        out["seeds"][seed] = {row: summary.loc[row, keep].to_dict() for row in ("macro", "pooled")}
        if seed == 0:
            per_task = summary.drop(index=["macro", "pooled"])
            out["per_category_seed0"] = per_task[[c for c in ("n_questions", "chance", "longest_char",
                                                              "longest_char_index", "longest_tok",
                                                              "share_shorter_char") if c in per_task]].to_dict(
                orient="index")
    return out


WANDA_CORE_RUNS = ("dt-n0d0", "dt-n0d0-t4")  # whose saved Wanda sets give the expected core (the first pulled)
WANDA_PER_LAYER = 8191  # Wanda deletions per layer in our runs' sets: the fallback when no Wanda set is pulled


def expected_wanda_core(tasks: list[str], root=None, n_layers: int = 16) -> dict:
    """Return the number of a task's Wanda weights the paper init deletes at the start, expected: |W_t| x Phi(s).

    A Wanda weight starts deleted unless its noise exceeds s = prior_strength (3) noise standard deviations, so the
    expected count is |W_t| Phi(s); the k = 14 core of the released masks is compared with it. |W_t| is counted on
    dt-n0d0's saved Wanda sets of ``tasks`` (dt-n0d0-t4's when dt-n0d0 is not pulled; ``WANDA_CORE_RUNS``): the mean
    over the tasks found and its range. Without them: ``n_layers`` x ``WANDA_PER_LAYER`` x Phi(3). ``source`` says
    which.
    """
    for run in WANDA_CORE_RUNS:
        sizes = {}
        for task in tasks:
            folder = results.mask_dir(run, task, "masks_wanda", root)
            if (folder / "config.json").is_file():
                wanda = forensics.MaskFile(folder, label=task)
                sizes[task] = sum(forensics.popcount(wanda.deleted(layer)) for layer in wanda.layers)
        if sizes:
            strength = float(forensics.run_args(run, root).get("prior_strength", 3.0))
            values = np.array(list(sizes.values()), dtype=float) * NormalDist().cdf(strength)
            return {"value": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                    "run": run, "n_tasks": len(sizes), "prior_strength": strength, "wanda_size": sizes,
                    "source": f"{run}'s Wanda sets ({len(sizes)} tasks): |W_t| x Phi({strength:g}), mean over tasks"}
    value = n_layers * WANDA_PER_LAYER * NormalDist().cdf(3.0)
    return {"value": value, "min": value, "max": value, "run": None, "n_tasks": 0, "prior_strength": 3.0,
            "source": f"{n_layers} layers x {WANDA_PER_LAYER:,} Wanda deletions x Phi(3) (no Wanda set of "
                      f"{' or '.join(WANDA_CORE_RUNS)} pulled)"}


def k_ratios(observed: dict, expected: dict) -> dict:
    """Return observed / expected per k >= 1 (None where the expectation is 0)."""
    return {k: observed[k] / expected[k] if expected[k] > 0 else None for k in observed if k > 0}


def scaled_null_entry(null: dict, hist: dict) -> dict:
    """Return the shared-start null scaled to the released masks (exploratory; ``forensics.shared_start_null``'s
    ``scaled``): its expected k-histogram, observed / expected per k, the scaling factors and the expected pairwise
    overlaps; ``missing`` without it."""
    scaled = null.get("scaled")
    if scaled is None or len(scaled["k"]) != len(hist["k"]):
        return {"missing": [null.get("scaled_missing") or "the null scaled to the released masks (computed with "
                                                          "the released masks of the null run's tasks)"]}
    expected = dict(zip(scaled["k"], scaled["expected"], strict=True))
    factors = list(scaled["factors"].values())
    return {"basis": EXPLORATORY, "description": scaled["description"], "tail_set": scaled["tail_set"],
            "factor_mean": float(np.mean(factors)), "factor_min": float(min(factors)),
            "factor_max": float(max(factors)), "factors": scaled["factors"], "unreachable": scaled["unreachable"],
            "released_outside_wanda": scaled["released_outside_wanda"],
            "released_inside_wanda": scaled["released_inside_wanda"],
            "expected_percent_mean": float(100 * np.mean(scaled["expected_deleted"]) / hist["total"]),
            "k_expected": expected,
            "k_observed_over_expected": k_ratios(dict(zip(hist["k"], hist["observed"], strict=True)), expected),
            "pairwise_expected": scaled["pairwise"]}


def released_masks_section(masks_root, root=None, null: dict | None = None, null_missing: str | None = None) -> dict:
    """Return the forensics of the released masks: sparsity, k-histogram, core, union, pairwise overlaps, neurons.

    The k-histogram against independence is pre-registered (F4); sparsity, core, union, the overlaps (all
    deletions and outside the k = 14 core) and the whole masks' dispersion are descriptive; the core is compared
    with the Wanda weights the paper init deletes at the start (``expected_wanda_core``). Exploratory (marked
    ``basis``): ``dispersion``'s split into the core and each mask outside it, and ``shared_start_null``: with a
    usable null (``null``, from ``shared_start``; measured on our run under ``root``) its expected k-histogram and
    pairwise overlaps, unscaled and scaled to the released masks (``scaled_null_entry``), observed / expected per
    k, and the released masks' overlaps outside our Wanda sets, which stand in for the authors'.
    """
    tasks = results.tasks_with_masks(masks_root)
    if len(tasks) < 2:
        return {"missing": [f"released masks under {masks_root}"]}
    masks = forensics.mask_set(masks_root, tasks)
    summary = forensics.set_summary(masks)
    hist = summary["k_histogram"]
    pairs = pd.DataFrame(summary["pairs"])
    total = hist["total"]
    core_expected = expected_wanda_core(tasks, root, len(masks[0].layers))
    disp = summary["dispersion"]
    if null is None:
        null_entry = {"missing": [null_missing or "the shared-start null (not computed)"]}
    else:
        same_k = len(null["k"]) == len(hist["k"])
        k_expected = dict(zip(null["k"], null["expected"], strict=True)) if same_k else None
        null_entry = {"basis": EXPLORATORY, "run": null["run"], "gpu": null["gpu"],
                      "description": null["description"],
                      "run_final_percent_mean": null["observed_final_percent_mean"],
                      "k_expected": k_expected,
                      "k_observed_over_expected": k_ratios(dict(zip(hist["k"], hist["observed"], strict=True)),
                                                           k_expected) if same_k else None,
                      "pairwise_expected": null["pairwise"], "scaled": scaled_null_entry(null, hist)}
        wanda = [forensics.wanda_stand_in(task, null["run"], root)[0] for task in tasks]
        if all(w is not None for w in wanda) and wanda[0].shapes == masks[0].shapes:
            outside = forensics.pairwise(masks, exclude=wanda)
            null_entry.update(wanda_sets_from=null["run"],
                              observed_mean_intersection_outside_wanda=float(outside["intersection"].mean()),
                              observed_ratio_of_means_outside_wanda=float(outside["intersection"].mean()
                                                                          / outside["chance"].mean()),
                              observed_mean_of_ratios_outside_wanda=float(outside["vs_chance"].mean()),
                              observed_mean_jaccard_outside_wanda=float(outside["jaccard"].mean()))
    return {
        "n_masks": len(tasks), "total_weights": total,
        "percent_min": 100 * summary["fraction_min"], "percent_max": 100 * summary["fraction_max"],
        "percent_mean": 100 * summary["fraction_mean"],
        "per_mask_percent": {m["label"]: 100 * m["fraction"] for m in summary["masks"]},
        "k_observed": dict(zip(hist["k"], hist["observed"], strict=True)),
        "k_expected_independent": dict(zip(hist["k"], hist["expected"], strict=True)),
        "core": hist["core"], "union": hist["union"], "union_percent": 100 * hist["union_fraction"],
        "wanda_initially_deleted_expected": core_expected["value"],
        "wanda_initially_deleted_expected_detail": core_expected,
        "pairwise_mean_intersection": float(pairs["intersection"].mean()),
        "pairwise_mean_chance": float(pairs["chance"].mean()),
        "pairwise_ratio_of_means": float(pairs["intersection"].mean() / pairs["chance"].mean()),
        "pairwise_mean_of_ratios": summary["pairwise"]["mean_vs_chance"],
        "pairwise_mean_jaccard": summary["pairwise"]["mean_jaccard"],
        "pairwise_mean_intersection_outside_core": summary["pairwise"]["mean_intersection_outside_core"],
        "pairwise_mean_of_ratios_outside_core": summary["pairwise"]["mean_vs_chance_outside_core"],
        "pairwise_ratio_of_means_outside_core": summary["pairwise"]["ratio_of_means_outside_core"],
        "pairwise_mean_jaccard_outside_core": summary["pairwise"]["mean_jaccard_outside_core"],
        "row_dispersion_mean": summary["neurons"]["row_dispersion_mean"],
        "col_dispersion_mean": summary["neurons"]["col_dispersion_mean"],
        "dispersion": {
            "basis": "whole masks: descriptive; the core / rest split: " + EXPLORATORY,
            "whole": disp["whole"], "core": disp["core"], "tail": disp["tail"],
            "tail_per_mask": {label: {"row": value["row"], "col": value["col"]}
                              for label, value in disp["tail_per_mask"].items()},
            "reading": forensics.dispersion_reading(disp["whole"], disp["core"], disp["tail"], "core",
                                                    "each mask outside the core")},
        "shared_start_null": null_entry,
    }


# ------------------------------------------------------------------------------------------------- accuracies

def accuracy_section(n: Numbers) -> dict:
    """Return the accuracy of every record source and scoring found (partial sources flagged, never as a macro),
    and of the rules on all test questions (or the questions ``n`` keeps)."""
    out = {"sources": {}, "rules": {}, "missing_sources": []}
    for source, what in record_sources(n.root).items():
        found = {scoring: {**n.macro_any((source, scoring), per_task=True), "exploratory": spec.exploratory}
                 for scoring, spec in records.SCORINGS.items() if n.records((source, scoring)) is not None}
        if found:
            tasks = n.tasks(source) or []
            out["sources"][source] = {"what": what, "hardware": results.hardware(source), "n_tasks": len(tasks),
                                      "partial": len(tasks) < N_TASKS, "scorings": found}
        else:
            out["missing_sources"].append(source)
    context = records.question_context()[1]
    for (rule, unit), what in RULES.items():
        column = rule if rule.startswith("chance") else f"{rule}_{unit}"
        if column not in context:
            continue
        table = records.rule_table(rule, unit, exclude=n.exclude)
        boot = records.bootstrap_arms({"x": table}, n_boot=n.n_boot, seed=n.seed)
        out["rules"][column] = {"what": what, **boot["intervals"]["x"], "n_questions": boot["n_questions"]}
    return out


def runs_section(n: Numbers) -> dict:
    """Return each record source's plain accuracy [95% CI] and its paired gain over the base model on the same GPU
    and data (``results.baseline_for``); a partial source on its own categories only, flagged."""
    out = {}
    for source, what in record_sources(n.root).items():
        if n.records(source) is None:
            continue
        base = results.baseline_for(source)
        entry = {"what": what, "hardware": results.hardware(source), "accuracy": n.macro_any(source)}
        if base != source:
            entry.update(baseline=base, gain=n.difference_any(source, base))
        out[source] = entry
    return out


# ------------------------------------------------------------------------------------------------ predictions

def p1(n: Numbers, paper: bool = True) -> dict:
    """P1 reproduction: released masks at 18.62 +- 0.5; our DT (noise 0, data 0) within +-1.5; seeds, repeat.

    The A100 dt-n0d0 is the pre-registered run; its T4 copy is listed next to it. ``paper=False`` gives the
    accuracies without the comparison with the paper's numbers (used without the repeated questions).
    """
    table5 = plan.PAPER_TABLE5

    def target(value: dict, key: str, tolerance: float | None) -> dict:
        return within(value, table5[key], tolerance) if paper else value

    return {
        "authors_masks": target(n.macro(AUTHORS), "dt", plan.P1_AUTHORS_TOLERANCE),
        "dt_n0d0": target(n.macro(DT), "dt", plan.P1_DT_TOLERANCE),
        "dt_n0d0_t4": target(n.macro(results.on_hardware(DT, "T4")), "dt", plan.P1_DT_TOLERANCE),
        "base": target(n.macro(BASE), "base", None),
        "fft_lr3e-6_d0": target(n.macro(FFT), "fft", None),
        "dt_seeds": spread(seed_macros(n, DT_SEEDS)),
        "repeat_minus_original": n.difference("dt-n0d0-rep", DT),
        "dt_n0d0_minus_authors_masks": n.difference(DT, AUTHORS),
        "transfer_run_own_minus_authors": n.difference("e-authors-transfer:authors", AUTHORS),
    }


P2_FULL = (("authors_masks", AUTHORS), ("dt_n0d0", DT), ("fft_lr3e-6_d0", FFT))


def p2(n: Numbers) -> dict:
    """P2 format repair: the share of each trained arm's gain over base that adding BOS to the base model reaches."""
    out = {"threshold": plan.P2_FORMAT_FRACTION, "bos_effect_on_base": n.difference((BASE, "bos"), BASE)}
    for label, full in P2_FULL:
        fraction = n.gain_fraction((BASE, "bos"), full, BASE)
        if "missing" not in fraction:
            fraction["meets_threshold"] = bool(fraction["fraction"] >= plan.P2_FORMAT_FRACTION)
        out[f"bos_share_of_{label}_gain"] = fraction
        out[f"{label}_gain_with_bos"] = n.difference((full, "bos"), (BASE, "bos"))
    return out


P3_FULL = (("authors_masks", AUTHORS), ("dt_n0d0", DT), ("fft_lr3e-6_d0", FFT))


def p3(n: Numbers, seed: int = 0) -> dict:
    """P3 answer prior: question-shuffled training, the strictly-shorter subset, the gain under every other scoring
    (summed PMI pre-registered; summed CE and per-token PMI exploratory), Spearman of the per-category gain with the
    longest-option rule, and how often each scoring picks a longest option."""
    out = {"shufq_threshold": plan.P3_SHUFQ_FRACTION, "shorter_threshold": plan.P3_SHORTER_FRACTION}
    for label, part, full in (("dt", "dt-shufq", DT), ("fft", "fft-shufq", FFT)):
        fraction = n.gain_fraction(part, full, BASE)
        if "missing" not in fraction:
            fraction["meets_threshold"] = bool(fraction["fraction"] >= plan.P3_SHUFQ_FRACTION)
        out[f"shufq_share_of_{label}_gain"] = fraction
    units = shortcut.units(records.question_context()[0])
    for label, full in P3_FULL:
        entry: dict = {"overall": n.difference(full, BASE)}
        for unit in units:
            for relation in shortcut.RELATIONS:
                keys = subset_keys(relation, unit)
                if keys is not None:
                    entry[f"{relation}_{unit}"] = n.difference(full, BASE, subset=keys)
            overall, shorter = entry["overall"], entry.get(f"shorter_{unit}", {"missing": []})
            if "missing" not in overall and "missing" not in shorter and overall["estimate"]:
                ratio = shorter["estimate"] / overall["estimate"]
                entry[f"shorter_share_of_gain_{unit}"] = {"ratio": ratio,
                                                         "meets_threshold": bool(ratio < plan.P3_SHORTER_FRACTION)}
        for scoring, spec in records.SCORINGS.items():
            if scoring != "plain":
                entry[f"gain_{scoring}"] = {**n.difference((full, scoring), (BASE, scoring)),
                                            "exploratory": spec.exploratory}
        if not n.missing(full, BASE):
            gain = records.gains(records.task_accuracy(n.choices(full)), records.task_accuracy(n.choices(BASE)))
            entry["spearman_gain_vs_longest_rate"] = records.gain_correlation(gain, "char", seed)
        out[label] = entry
    out["chose_longest"] = {
        label: {scoring: n.missing((source, scoring)) or records.longest_agreement(n.choices((source, scoring)), "char")
                for scoring in LONGEST_SCORINGS}
        for label, source in (("base", BASE), *P3_FULL)}
    return out


def p4(n: Numbers) -> dict:
    """P4 subject: the transfer matrix's diagonal minus off-diagonal (paired bootstrap), overall and per task."""
    if gone := n.missing("e-authors-transfer:authors"):
        return gone
    try:
        summary = records.transfer_summary(n.choices("e-authors-transfer:authors"), n_boot=n.n_boot, seed=n.seed)
    except ValueError as error:  # an incomplete matrix
        return {"missing": [f"e-authors-transfer:authors ({error})"]}
    return {
        "diagonal_mean": summary["diagonal_mean"], "off_diagonal_mean": summary["off_diagonal_mean"],
        "diagonal_minus_off_diagonal": {**summary["overall"], "sign": sign(summary["overall"])},
        "eval_tasks_above_0": [t for t, i in summary["by_eval_task"].items() if sign(i) == "above 0"],
        "eval_tasks_below_0": [t for t, i in summary["by_eval_task"].items() if sign(i) == "below 0"],
        "masks_above_0": [t for t, i in summary["by_mask"].items() if sign(i) == "above 0"],
        "masks_below_0": [t for t, i in summary["by_mask"].items() if sign(i) == "below 0"],
        "by_eval_task": summary["by_eval_task"],
    }


P5_PATTERN = ("same_task_diff_noise", "diff_task_diff_noise", "diff_task_same_noise")  # the cells P5's pattern compares
RELEASED_RATIOS = (  # exploratory: the released masks as the other noise draw (numerator, denominator, reading)
    ("same_task_released", "diff_task_released",
     "J(same task) / J(different task), another noise draw: ~1 if noise-driven, large if signal-driven"),
    ("diff_task_same_noise", "same_task_released",
     "J(different task, same noise) / J(same task, another noise draw): large if noise-driven, < 1 if signal-driven"),
)


def cell_missing(cell: str, gpu: str, runs) -> list[str]:
    """Name what a P5 overlap cell without a value lacks: its runs on ``gpu`` that have no final masks (not in
    ``runs``), else the released masks (released-mask cells) or pairs of common tasks."""
    names = forensics.NOISE_CELLS[cell][:2] if cell in forensics.NOISE_CELLS else (DT,)
    gone = [run for run in dict.fromkeys(results.on_hardware(name, gpu) for name in names) if run not in runs]
    return gone or ["the released masks" if cell in forensics.RELEASED_CELLS else "pairs of common tasks"]


def missing_text(names: list[str]) -> str:
    """Return 'not run (<runs>)' when every name is a DT run, else 'missing (<what>)'."""
    return f"{'not run' if all(name.startswith('dt-') for name in names) else 'missing'} ({', '.join(names)})"


def p5(dt_runs: dict) -> dict:
    """P5 noise: the overlap cells outside the Wanda sets, and the final sparsity of dt-n0d0 and the variants (A100
    and T4) against the predicted ranges; partial runs are named as missing.

    ``cells`` and ``jaccard_ratios`` are the pre-registered A100 table; ``t4_cells`` the same cells on the T4
    copies (no T4 run has a second noise seed). Exploratory: ``released_cells`` (dt-n0d0 and dt-n0d0-t4 against
    the released masks, which come from another noise draw) and the ratios that use them (``noise_ratios``, every
    ratio with its basis). ``missing_cells`` names, per GPU type, what each cell without a value lacks
    (``cell_missing``: the runs not run, else the released masks or pairs of tasks)."""
    cells = dt_runs.get("noise_table")
    out: dict = {"cells": cells if cells else {"missing": ["dt-n0d0 and dt-n0d0-rep / dt-n1d0 / dt-n0d1 masks"]}}
    out["pattern"] = out["cells"]
    if cells:
        jaccard = {cell: (value or {}).get("mean_jaccard") for cell, value in cells.items()}
        ratios = {}
        for a, b in (("same_task_diff_noise", "diff_task_same_noise"),
                     ("same_task_diff_noise", "diff_task_diff_noise"),
                     ("diff_task_same_noise", "diff_task_diff_noise"),
                     ("same_task_diff_noise", "same_task_same_noise")):
            if jaccard.get(a) is not None and jaccard.get(b):
                ratios[f"{a}/{b}"] = jaccard[a] / jaccard[b]
        out["jaccard_ratios"] = ratios
        need = []  # the pattern needs its three cells: name the runs (or cells) that are missing
        for cell in [c for c in P5_PATTERN if cells.get(c) is None]:
            absent = [run for run in forensics.NOISE_CELLS[cell][:2] if run not in dt_runs["runs"]]
            need += [item for item in absent or [f"{cell} (no common tasks)"] if item not in need]
        out["pattern"] = {"missing": need} if need else {
            cell: jaccard[cell] for cell in (*P5_PATTERN, "same_task_same_noise")}
    by_gpu = dt_runs.get("by_gpu") or {}
    t4 = (by_gpu.get("T4") or {}).get("noise_table")
    out["t4_cells"] = {"missing": ["T4 DT runs (dt-n0d0-t4, dt-n0d0-rep-t4)"]} if t4 is None else {
        cell: t4["cells"][cell] for cell in forensics.NOISE_CELLS}
    out["released_cells"], out["released_ratios"], out["noise_ratios"], out["missing_cells"] = {}, {}, {}, {}
    for gpu in GPUS:
        table = (by_gpu.get(gpu) or {}).get("noise_table")
        run = results.on_hardware(DT, gpu)
        if table is None:
            out["released_cells"][gpu] = {"missing": [f"{gpu} DT runs"]}
        else:
            out["released_cells"][gpu] = {cell: table["cells"].get(cell) for cell in forensics.RELEASED_CELLS}
            out["noise_ratios"][gpu] = table["ratios"]
            out["missing_cells"][gpu] = {cell: cell_missing(cell, gpu, dt_runs["runs"])
                                         for cell, value in table["cells"].items() if value is None}
        found = {} if table is None else table["cells"]
        out["released_ratios"][gpu] = {}
        for num, den, claim in RELEASED_RATIOS:
            a, b = ((found.get(cell) or {}).get("mean_jaccard") for cell in (num, den))
            if a is not None and b:
                out["released_ratios"][gpu][claim] = {"ratio": a / b, "numerator": num, "denominator": den}
            else:  # name what is missing: the DT run, else the released masks or the cells' pairs
                out["released_ratios"][gpu][claim] = {"missing": [run] if run not in dt_runs["runs"] else [
                    "the released masks" if all(found.get(cell) is None for cell in forensics.RELEASED_CELLS)
                    else f"pairs for {num} / {den}"]}
    out["sparsity"] = {}
    for gpu in GPUS:
        for base_run in SPARSITY_RUNS:
            run = results.on_hardware(base_run, gpu)
            entry = dt_runs["runs"].get(run)
            if entry is None:
                out["sparsity"][run] = {"missing": [run]}
            elif entry["partial"]:
                out["sparsity"][run] = {"missing": [f"{run} ({entry['n_tasks']} of {N_TASKS} tasks)"]}
            else:
                out["sparsity"][run] = entry.get("predicted") or {"final_mean": entry["final_mean"]}
    return out


def p6(n: Numbers) -> dict:
    """P6 prior: the k = 14 core alone vs base (+-1); every part of the released masks vs base and vs the full masks;
    Wanda vs random positions and the other sigma-0 starts, on each GPU type."""
    core = n.difference("e-authors-parts:authors/core_only", BASE)
    if "missing" not in core:
        core["within_tolerance"] = bool(abs(core["estimate"]) <= plan.P6_CORE_TOLERANCE)
        core["tolerance"] = plan.P6_CORE_TOLERANCE
    out = {"core_only_minus_base": core}
    for transform in TRANSFORMS:
        source = f"e-authors-parts:authors/{transform}"
        if transform != "core_only":
            out[f"{transform}_minus_base"] = n.difference(source, BASE)
        out[f"{transform}_minus_authors_masks"] = n.difference(source, AUTHORS)
    for gpu in GPUS:
        suffix = "" if gpu == "A100" else "_t4"
        dt, nonoise, randpos, keepall = (results.on_hardware(run, gpu)
                                         for run in (DT, "dt-nonoise", "dt-randpos", "dt-keepall"))
        out[f"wanda_minus_random_positions_sigma0{suffix}"] = n.difference(nonoise, randpos)
        out[f"paper_init_minus_random_positions{suffix}"] = n.difference(dt, randpos)
        out[f"paper_init_minus_sigma0{suffix}"] = n.difference(dt, nonoise)
        out[f"sigma0_minus_keep_all{suffix}"] = n.difference(nonoise, keepall)
    return out


def p7(n: Numbers) -> dict:
    """P7 DT vs FFT: dt-n0d0 minus each FFT run, the effect of lr 1e-5, and the seed spreads (A100 only: FFT does
    not fit on a T4)."""
    fft_seeds, dt_seeds = seed_macros(n, FFT_SEEDS), seed_macros(n, DT_SEEDS)
    out = {"paper_gap": plan.PAPER_DT_FFT_GAP, "dt_minus_fft_lr3e-6": n.difference(DT, FFT),
           "fft_lr1e-5_minus_lr3e-6": n.difference("fft-lr1e-5-d0", FFT),
           "dt_minus_fft_lr1e-5": n.difference(DT, "fft-lr1e-5-d0"),
           "fft_lr1e-5": n.macro("fft-lr1e-5-d0"),
           "dt_minus_each_fft_run": {run: n.difference(DT, run) for run in FFT_RUNS},
           "fft_lr3e-6_seeds": spread(fft_seeds), "dt_seeds": spread(dt_seeds)}
    gap = out["dt_minus_fft_lr3e-6"]
    if "missing" not in gap:
        gap["paper_gap_in_ci"] = bool(gap["ci_low"] <= plan.PAPER_DT_FFT_GAP <= gap["ci_high"])
    if fft_seeds and dt_seeds:
        out["dt_seed_mean_minus_fft_seed_mean"] = float(np.mean(list(dt_seeds.values()))
                                                        - np.mean(list(fft_seeds.values())))
    return out


# ------------------------------------------------------------------------- repeats, variants, steps, verdicts

REPEAT_ARMS = (("base", BASE), ("authors_masks", AUTHORS), ("dt_n0d0", DT), ("fft_lr3e-6_d0", FFT),
               ("base_t4", "e-base-t4:base"), ("authors_masks_t4", "e-authors-t4:authors"),
               ("dt_n0d0_t4", "dt-n0d0-t4"))


def repeats_section(n: Numbers, n_without: Numbers, seed: int = 0) -> dict:
    """Return the repeated test questions: counts per subset, each main arm's accuracy on the 92 repeats, the
    per-category gains with and without them, and P1, P2, P3, P4 and P7 recomputed without them (``n_without``).

    P1's comparisons with the paper's numbers stay on all questions (the paper's split has the repeats).
    """
    keys = n_without.exclude
    out: dict = {"definition": ("a test question repeats a training question of the same category when the "
                                "question texts are equal after stripping surrounding whitespace; 'repeats' are "
                                "those whose answer text is also the same"),
                 "counts": questions.repeat_counts(), "accuracy_on_repeats": {}, "gain_per_task": {}}
    repeat_tasks = list(out["counts"]["repeats"]["per_task"])
    for label, source in REPEAT_ARMS:
        if gone := n.missing(source):
            out["accuracy_on_repeats"][label] = gone
            continue
        on = restrict(n.choices(source), keys)
        per_task = 100 * on.groupby("eval_task")["correct"].mean()
        out["accuracy_on_repeats"][label] = {"source": source, "n_questions": len(on),
                                             "pooled": float(100 * on["correct"].mean()),
                                             "per_task": {paths.TASKS[t]: float(per_task[t]) for t in per_task.index}}
    for label, source in REPEAT_ARMS:
        base = results.baseline_for(source)
        if base == source or n.missing(source, base):
            continue
        entry = {}
        for which, numbers in (("all", n), ("without_repeats", n_without)):
            gain = records.gains(records.task_accuracy(numbers.choices(source)),
                                 records.task_accuracy(numbers.choices(base)))
            entry[which] = {task: gain[task] for task in repeat_tasks}
        out["gain_per_task"][label] = entry
    out["without"] = {"P1": p1(n_without, paper=False), "P2": p2(n_without), "P3": p3(n_without, seed),
                      "P4": p4(n_without), "P7": p7(n_without)}
    return out


def variant_numbers(n: Numbers, run: str, reference: str | None, base: str) -> dict:
    """Return a DT run's accuracy under the plain and option-only scorings, its gain over ``base`` (plain) and, with
    a ``reference`` run, the paired differences to it under both scorings (95% intervals)."""
    out = {"accuracy": n.macro(run), "option_only": n.macro((run, "option_only")),
           "gain_over_base": n.difference(run, base)}
    if reference is not None:
        out["minus_dt_n0d0"] = n.difference(run, reference)
        out["option_only_minus_dt_n0d0"] = n.difference((run, "option_only"), (reference, "option_only"))
    return out


def variants_section(n: Numbers) -> dict:
    """Return, per GPU type, dt-n0d0 (``reference``), its repeat (``repeat``), each initialisation variant and
    dt-n0d0's other seeds (``seed_runs``: ``seed_runs_on``, the A100 runs; exploratory): the accuracy under the plain
    and option-only scorings, the gain over the base model on the same GPU (``results.baseline_for``) and the paired
    differences to dt-n0d0 on the same GPU under both scorings (``variant_numbers``); the repeat floors (dt-n0d0-rep
    minus dt-n0d0: GPU nondeterminism); and A100 minus T4 for the same evaluation (base, released masks, dt-n0d0)."""
    out: dict = {"reference": {}, "repeat": {}, "init_variants": {}, "seed_runs": {}, "repeat_floor": {},
                 "a100_minus_t4": {}}
    for gpu in GPUS:
        reference = results.on_hardware(DT, gpu)
        base = results.baseline_for(reference)
        out["reference"][gpu] = {"run": reference, "base": base, **variant_numbers(n, reference, None, base)}
        repeat = results.on_hardware("dt-n0d0-rep", gpu)
        out["repeat"][gpu] = {"run": repeat, **variant_numbers(n, repeat, reference, base)}
        out["init_variants"][gpu] = {
            run: variant_numbers(n, run, reference, base)
            for run in (results.on_hardware(variant, gpu) for variant in INIT_VARIANTS)}
        if seeds := seed_runs_on(gpu, n.root):  # A100 only unless a T4 copy is pulled
            out["seed_runs"][gpu] = {run: variant_numbers(n, run, reference, base)
                                     for run in (results.on_hardware(seed, gpu) for seed in seeds)}
        out["repeat_floor"][gpu] = n.difference(results.on_hardware("dt-n0d0-rep", gpu), reference)
    for label, source in (("base", BASE), ("authors_masks", AUTHORS), ("dt_n0d0", DT)):
        out["a100_minus_t4"][label] = n.difference(source, results.on_hardware(source, "T4"))
    return out


def steps_section(n: Numbers) -> dict:
    """Return the accuracy of dt-n0d0's masks over training: the base model (step 0), the step masks of e-dt-steps
    (100, 200, 300) and dt-n0d0's final masks (step 400), with the steps' paired differences to both ends."""
    out: dict = {"step0_base": n.macro(BASE)}
    for step in STEPS:
        source = f"e-dt-steps:step{step}"
        out[f"step{step}"] = {"accuracy": n.macro(source), "minus_final": n.difference(source, DT),
                              "minus_base": n.difference(source, BASE)}
    out["step400_final"] = n.macro(DT)
    return out


PRE_REGISTERED = "pre-registered"  # the threshold is in docs/plan.md (analysis.plan)
READING = "reading added after results"  # plan.READINGS_AFTER_RESULTS: a numeric reading of the plan's words
ANALOGY = "not pre-registered (FFT, by analogy)"  # the plan states the prediction for DT only
REPORTED = "reported (no threshold)"
SPARSITY_CHECK = "check against the released masks' range"  # dt-n0d0's final sparsity (not a P5 prediction)
EXPLORATORY = "exploratory (not pre-registered)"  # an analysis added after the plan (e.g. the released-mask cells)


def verdict(prediction: str, claim: str, threshold: str, entry, outcome: str, basis: str, note: str = "") -> dict:
    """Return one verdict row: what was predicted, the threshold, the value, the outcome and the threshold's basis
    (``PRE_REGISTERED``, ``READING``, ``ANALOGY``, ``REPORTED``, ``SPARSITY_CHECK`` or ``EXPLORATORY``)."""
    return {"prediction": prediction, "claim": claim, "threshold": threshold, "value": entry, "verdict": outcome,
            "basis": basis, "pre_registered": basis == PRE_REGISTERED, "note": note}


def holds(flag: bool) -> str:
    """Return ``holds`` or ``fails``."""
    return "holds" if flag else "fails"


def not_run(entry: dict) -> str:
    """Return the verdict of a missing quantity: ``not run (<what is missing>)``."""
    return "not run (" + ", ".join(entry["missing"]) + ")"


def verdicts(p: dict, paper: bool = True) -> list[dict]:
    """Return a verdict for each pre-registered prediction (P1-P7) of a ``predictions`` dict.

    Each row says what its threshold rests on (``basis``): the plan's thresholds (``analysis.plan``); the readings
    added after the first results (``plan.READINGS_AFTER_RESULTS``: P3's PMI reading, P4, P7); FFT rows that apply
    a DT prediction by analogy; a number reported without a threshold; or an exploratory number (P5's contrast with
    the released masks as another noise draw). A row whose inputs are missing or partial reads ``not run (...)``.
    ``paper=False`` leaves out the comparisons with the paper's numbers (used without the repeats, whose removal the
    paper's split does not share).
    """
    out = []

    def add(prediction, claim, threshold, entry, check, basis=PRE_REGISTERED, note=""):
        missing = isinstance(entry, dict) and "missing" in entry
        out.append(verdict(prediction, claim, threshold, entry, not_run(entry) if missing else check(entry), basis,
                           note))

    def reported(entry) -> str:
        return "reported"

    if "P1" in p and paper:
        target = plan.PAPER_TABLE5["dt"]
        add("P1", f"released masks reproduce the paper's DT ({target})",
            f"abs(accuracy - {target}) <= {plan.P1_AUTHORS_TOLERANCE}", p["P1"]["authors_masks"],
            lambda e: holds(e["within_tolerance"]))
        add("P1", f"our DT (noise 0, data 0) within {plan.P1_DT_TOLERANCE} of {target}",
            f"abs(accuracy - {target}) <= {plan.P1_DT_TOLERANCE}", p["P1"]["dt_n0d0"],
            lambda e: holds(e["within_tolerance"]))
        add("P1", f"our DT on the T4 (dt-n0d0-t4) within {plan.P1_DT_TOLERANCE} of {target}",
            f"abs(accuracy - {target}) <= {plan.P1_DT_TOLERANCE}", p["P1"]["dt_n0d0_t4"],
            lambda e: holds(e["within_tolerance"]), note="the T4 copy of the pre-registered run")
    if "P2" in p:
        for label, _ in P2_FULL:
            add("P2", f"BOS closes >= 1/2 of the {readable(label)} gain (-> mostly format repair)",
                f"share >= {plan.P2_FORMAT_FRACTION:.2f}", p["P2"][f"bos_share_of_{label}_gain"],
                lambda e: holds(e["meets_threshold"]), ANALOGY if label == "fft_lr3e-6_d0" else PRE_REGISTERED)
    if "P3" in p:
        p3_ = p["P3"]
        for label, part in (("dt", "dt-shufq"), ("fft", "fft-shufq")):
            add("P3", f"{part} recovers >= 2/3 of the {readable(label)} gain (-> mainly question-independent)",
                f"share >= {plan.P3_SHUFQ_FRACTION:.2f}", p3_[f"shufq_share_of_{label}_gain"],
                lambda e: holds(e["meets_threshold"]), PRE_REGISTERED if label == "dt" else ANALOGY)
        for label, _ in P3_FULL:
            entry, who = p3_[label], readable(label)
            if "missing" in entry["overall"]:
                add("P3", f"{who}: length shortcut and answer prior", "-", entry["overall"], str)
                continue
            for unit in ("char", "tok"):
                key = f"shorter_share_of_gain_{unit}"
                if key in entry:
                    add("P3", f"{who}: gain on the strictly-shorter subset ({unit}) < 1/3 of the gain "
                        "(-> length shortcut)", f"ratio < {plan.P3_SHORTER_FRACTION:.2f}", entry[key],
                        lambda e: holds(e["meets_threshold"]), note="" if unit == "char" else "token lengths")
            add("P3", f"{who}: gain gone under summed PMI (-> in the answer prior)",
                plan.READINGS_AFTER_RESULTS["P3_pmi"], entry["gain_pmi"], lambda e: holds(sign(e) != "above 0"),
                READING)
            if rho := entry.get("spearman_gain_vs_longest_rate"):
                add("P3", f"{who}: Spearman(per-category gain, longest-option rate)", "-", rho, reported, REPORTED)
    if "P4" in p:
        add("P4", "transfer diagonal minus off-diagonal: ~0 -> task-agnostic, > 0 -> subject-specific",
            plan.READINGS_AFTER_RESULTS["P4"], p["P4"].get("diagonal_minus_off_diagonal", p["P4"]),
            lambda e: {"includes 0": "task-agnostic", "above 0": "subject-specific",
                       "below 0": "neither (own mask worse)"}[sign(e)], READING)
    if "P5" in p:
        p5_ = p["P5"]
        add("P5", "overlap cells: noise-driven if J(same task, diff noise) ~ J(diff task, diff noise) << "
            "J(diff task, same noise)", "-", p5_.get("pattern", p5_["cells"]), reported, REPORTED)
        for gpu, entries in p5_.get("released_ratios", {}).items():
            for claim, entry in entries.items():
                add("P5", f"released masks vs {results.on_hardware(DT, gpu)}: {claim}", "-", entry, reported,
                    EXPLORATORY)
        for run, value in p5_["sparsity"].items():
            ranges = sparsity_ranges(run)  # from the plan, so that a run not pulled yet gets the same row
            if not ranges:
                continue  # no prediction for this run (dt-randpos, dt-keepall), pulled or not: in the P5 rows
            released_only = set(ranges) == {RELEASED_RANGE_NAME}
            claim = f"{run}: final sparsity in " + ("the released masks' range" if released_only
                                                     else "a predicted range")
            threshold = "; ".join(f"{h} {fmt_range(bounds)}%" for h, bounds in ranges.items())
            inside = [h for h, v in value.items() if isinstance(v, dict) and v.get("mean_in_range")]
            outside = "outside the released masks' range" if released_only else "in no predicted range"
            add("P5", claim, threshold, value,
                lambda e, inside=inside, outside=outside: ("in: " + ", ".join(inside)) if inside else outside,
                SPARSITY_CHECK if released_only else PRE_REGISTERED)
    if "P6" in p:
        add("P6", "the k = 14 core alone ~ base", f"abs(core - base) <= {plan.P6_CORE_TOLERANCE}",
            p["P6"]["core_only_minus_base"], lambda e: holds(e["within_tolerance"]))
        for key in ("wanda_minus_random_positions_sigma0", "wanda_minus_random_positions_sigma0_t4"):
            add("P6", f"Wanda vs random positions, sigma 0 ({'T4' if key.endswith('t4') else 'A100'})", "-",
                p["P6"][key], reported, REPORTED)
    if "P7" in p:
        gap = p["P7"]["dt_minus_fft_lr3e-6"]
        add("P7", f"DT beats FFT at the paper's lr 3e-6 (paper: +{plan.PAPER_DT_FFT_GAP})",
            plan.READINGS_AFTER_RESULTS["P7_gap"], gap, lambda e: holds(sign(e) == "above 0"), READING,
            "" if "missing" in gap else f"paper's gap inside the CI: {fmt(gap.get('paper_gap_in_ci'))}")
        add("P7", "FFT at lr 1e-5 closes the gap (-> the gap was an untuned FFT)",
            plan.READINGS_AFTER_RESULTS["P7_closed"], p["P7"]["dt_minus_fft_lr1e-5"],
            lambda e: holds(sign(e) != "above 0"), READING, "only meaningful if the gap at lr 3e-6 holds")
    return out


# ------------------------------------------------------------------------------------------- DT runs, compute

RELEASED_RANGE_NAME = "released masks' range"


def sparsity_ranges(run: str) -> dict:
    """Return the ranges a DT run's final sparsity (mean over tasks, %) is checked against: P5's predicted ranges
    (``plan.predicted_sparsity``; none for dt-randpos and dt-keepall) and, for dt-n0d0 on either GPU, the released
    masks' range (``SPARSITY_CHECK``, not a P5 prediction)."""
    ranges = dict(plan.predicted_sparsity(run))
    if results.base_name(run) == DT:
        ranges[RELEASED_RANGE_NAME] = plan.RELEASED_RANGE
    return ranges


def share(counts: pd.Series, num: str, den: str) -> float:
    """Return counts[num] / counts[den] (NaN when either is missing or the denominator is 0)."""
    return counts[num] / counts[den] if num in counts and den in counts and counts[den] else float("nan")


CELL_KEYS = ("runs", "n_pairs", "mean_intersection", "mean_jaccard", "min_jaccard", "max_jaccard", "mean_vs_chance",
             "ratio_of_means", "mean_size", "masks_without_wanda", "label")


def cell_summary(value: dict | None) -> dict | None:
    """Return an overlap cell (``forensics.pair_cell``, ``released_vs_run``) without its pairs and task list (their
    number as ``n_tasks``); None stays None."""
    if value is None:
        return None
    return {**{key: value[key] for key in CELL_KEYS if key in value}, "n_tasks": len(value.get("tasks") or [])}


def cell_basis(cell: str, gpu: str) -> str:
    """Return the basis of a P5 overlap cell: the cells of P5's pattern and the repeat floor are pre-registered (on
    the T4, the same design on the T4 copies of the runs); the data-order cell (dt-n0d1) and the released-mask
    cells were added after the plan (exploratory)."""
    if cell in forensics.RELEASED_CELLS or cell == "same_task_same_noise_diff_data":
        return EXPLORATORY
    return PRE_REGISTERED if gpu == "A100" else f"{PRE_REGISTERED} (T4 copy)"


def ratio_basis(ratio: dict) -> str:
    """Return the basis of a ``forensics.noise_ratios`` row: exploratory if it uses a released-mask or data-order
    cell, else a number reported without a threshold (the plan's "~" and "<<" carry none)."""
    cells = {ratio["numerator"], ratio["denominator"]}
    return EXPLORATORY if cells & {*forensics.RELEASED_CELLS, "same_task_same_noise_diff_data"} else REPORTED


def shared_start(root=None, out=None, masks_root=None) -> tuple[dict | None, str | None]:
    """Return the shared-start null (exploratory; ``forensics.usable_null``, read from or written to the cache under
    ``out``, computed without a cache when ``out`` is None; with the released masks under ``masks_root``, also the
    null scaled to them) and, when there is none, what it is missing."""
    run = forensics.null_run(root)
    if run is None:
        return None, ("a paper-init DT run with masks, masks_init and masks_wanda (" + ", ".join(forensics.NULL_RUNS)
                      + ")")
    released = masks_root if masks_root is not None and len(results.tasks_with_masks(masks_root)) >= 2 else None
    null = forensics.usable_null(root, out, released=released)
    if null is None:
        return None, f"{run}'s initial masks regenerated exactly from run.json (shared-start null)"
    return null, None


NULL_BULK_K = 8  # null_k_ratios: k <= 8 is the bulk of the k-histogram, 8 < k < M the tail below the core (k = M)


def null_k_ratios(observed: dict, expected: dict, bulk_k: int = NULL_BULK_K) -> dict:
    """Return observed / expected per k >= 1 of a k-histogram under the shared-start null, and its summary
    (exploratory): the ratio at k = 1; the largest |ratio - 1| for 1 <= k <= ``bulk_k``, its k and ratio; the range
    of the ratio for ``bulk_k`` < k < M (M, the largest k: the core, reported apart) and the ratio at k = M. Keys may
    be strings (a JSON file's); None where the expectation is 0."""
    obs = {int(k): value for k, value in observed.items()}
    exp = {int(k): value for k, value in expected.items()}
    top = max(obs)
    ratios = {k: obs[k] / exp[k] if exp.get(k) else None for k in sorted(obs) if k > 0}
    bulk = {k: r for k, r in ratios.items() if k <= bulk_k and r is not None}
    tail = {k: r for k, r in ratios.items() if bulk_k < k < top and r is not None}
    worst = max(bulk, key=lambda k: abs(bulk[k] - 1)) if bulk else None
    return {"ratios": ratios, "k1": ratios.get(1), "bulk_k": bulk_k,
            "bulk_largest_deviation": None if worst is None else abs(bulk[worst] - 1),
            "bulk_largest_deviation_k": worst, "bulk_largest_deviation_ratio": bulk.get(worst),
            "tail_k": [min(tail), max(tail)] if tail else None, "tail_min": min(tail.values()) if tail else None,
            "tail_max": max(tail.values()) if tail else None, "core_k": top, "core": ratios.get(top)}


def null_section(null: dict | None, missing: str | None, runs: dict, root=None) -> dict:
    """Return the shared-start null of the DT runs (exploratory): P(final deleted | z), where the newly deleted
    weights started, the expected k-histogram and pairwise overlaps of 14 masks, and the null run's own masks
    against it (observed k-histogram, observed / expected per k with ``null_k_ratios``' summary, overlaps outside
    their Wanda sets); the logit-distance predictions of the final sparsity next to the variants' observed means
    (``runs``: ``dt_runs_section``'s, per run)."""
    if null is None:
        return {"missing": [missing or "the shared-start null (not computed)"]}
    out = {"basis": EXPLORATORY, **{key: null[key] for key in (
        "run", "description", "gpu", "tasks", "n_masks", "per_task_rates", "noise_seed", "noise_std", "prior_strength",
        "init_reproduced", "observed_final_percent_mean", "p_by_z", "newly_deleted_z", "pairwise", "pairwise_pooled")},
        "k_expected": dict(zip(null["k"], null["expected"], strict=True)),
        "k_expected_pooled": dict(zip(null["k"], null["expected_pooled"], strict=True))}
    masks = forensics.mask_set(results.mask_root(null["run"], "masks", root))
    if len(masks) == null["n_masks"]:
        hist = forensics.k_histogram(masks)
        pairs = forensics.pairwise(masks)
        wanda = [forensics.wanda_stand_in(mask.label, null["run"], root)[0] for mask in masks]
        outside = forensics.pairwise(masks, exclude=wanda) if all(w is not None for w in wanda) else None
        out["observed"] = {
            "k": dict(zip(hist["k"], hist["observed"], strict=True)),
            "k_expected_independent": dict(zip(hist["k"], hist["expected"], strict=True)),
            "pairwise_ratio_of_means": float(pairs["intersection"].mean() / pairs["chance"].mean()),
            "pairwise_ratio_of_means_outside_wanda": None if outside is None else float(
                outside["intersection"].mean() / outside["chance"].mean())}
        out["observed"]["vs_null"] = null_k_ratios(out["observed"]["k"], out["k_expected"])
    else:
        out["observed"] = {"missing": [f"{null['run']} with {null['n_masks']} masks ({len(masks)} found)"]}
    predictions = null.get("logit_distance_predictions") or forensics.logit_distance_predictions(null)
    out["logit_distance_predictions"] = {}
    for base, value in predictions.items():
        observed = {}
        for gpu in GPUS:
            entry = runs.get(results.on_hardware(base, gpu))
            observed[gpu] = None if entry is None else (
                {"missing": [f"{results.on_hardware(base, gpu)} ({entry['n_tasks']} of {N_TASKS} tasks)"]}
                if entry["partial"] else entry["final_mean"])
        out["logit_distance_predictions"][base] = {"predicted_percent": value, "observed_final_mean": observed}
    return out


def dt_runs_section(root=None, masks_root=None, null: dict | None = None, null_missing: str | None = None) -> dict:
    """Return each pulled DT run's sparsity (initial, final, P5 ranges), transitions, and P5's overlap tables.

    A100 and T4 runs (and any other ``dt-*`` folder) are listed with their GPU type and init; a run with fewer than
    14 tasks is flagged ``partial`` and gets no range check. Per task: the final sparsity (``final_by_task``, %) and
    the Wanda set's size and the part of it deleted at the end (``wanda_by_task``). ``noise_table`` /
    ``noise_table_all_deletions`` are P5's A100 cells (``forensics.noise_table``), outside each task's Wanda set and
    whole. Per GPU type (``by_gpu``, from the runs' names): both tables with the released-mask cells and the ratios
    of mean Jaccard, each cell and ratio with its basis (``cell_basis``, ``ratio_basis``), and the init-variant table
    (``forensics.variant_table``: the P5 sparsity ranges are pre-registered, the logit-distance predictions
    exploratory), with the same rows for dt-n0d0's other seeds (``seed_runs``, ``seed_runs_on``; shown in the
    variant summary). Exploratory, each marked ``basis``: the dispersion of each run's mask parts
    (``forensics.run_dispersion``), our final masks vs the released ones (``released_vs_runs``; ``masks_root``,
    outside the Wanda sets and whole), the same settings on two GPUs (``gpu_comparisons``) and the shared-start null
    (``null_section``; ``null`` from ``shared_start``).
    """
    out: dict = {"runs": {}, "noise_table": None, "noise_table_all_deletions": None, "by_gpu": {},
                 "released_vs_runs": {}, "gpu_comparisons": [], "shared_start_null": None}
    transitions_by_run = {}
    for run in [r for r in results.present_runs(root) if r.startswith("dt-")]:
        if (sparsity := forensics.run_sparsity(run, root)) is None:
            continue
        final = float(sparsity["final"].mean())
        n_tasks = len(sparsity)
        init = forensics.init_variant(run, root)
        entry: dict = {"hardware": results.hardware(run), "gpu": forensics.run_gpu(run, root), "init": init,
                       "prior": forensics.PRIOR_NAMES.get(init, "Wanda set"), "n_tasks": n_tasks,
                       "partial": n_tasks < N_TASKS, "initial_mean": float(sparsity["initial"].astype(float).mean()),
                       "final_mean": final, "final_min": float(sparsity["final"].min()),
                       "final_max": float(sparsity["final"].max())}
        by_task = dict(zip(sparsity["task"], sparsity["final"].astype(float), strict=True))
        entry["final_by_task"] = {task: by_task[task] for task in paths.TASKS if task in by_task}
        ranges = sparsity_ranges(run)
        if ranges and not entry["partial"]:
            entry["predicted"] = {"final_mean": final, **{
                hypothesis: {"range": list(bounds), "mean_in_range": plan.in_range(final, bounds)}
                for hypothesis, bounds in ranges.items()}}
        transitions = forensics.run_transitions(run, root)
        if transitions is not None:
            transitions_by_run[run] = transitions
            t = transitions.drop(columns="task").sum()
            entry["transitions"] = {
                **{key: int(t[key]) for key in t.index},
                "kept_share_of_initial": share(t, "kept", "initial"),
                "newly_deleted_share_of_final": share(t, "newly_deleted", "final"),
                "wanda_kept_share": share(t, "wanda_kept", "wanda"),
                "init_noise_kept_share": share(t, "init_noise_kept", "init_noise"),
                "final_outside_wanda_share": share(t, "outside_wanda", "final"),
                "prior_deleted_at_end_share": share(t, "prior_kept", "prior"),
                "final_in_prior_share": share(t, "prior_kept", "final")}
            entry["wanda_by_task"] = {row["task"]: {"wanda": int(row["wanda"]), "wanda_kept": int(row["wanda_kept"])}
                                      for row in transitions.to_dict("records")}
        if (disp := forensics.run_dispersion(run, root)) is not None:
            entry["dispersion"] = {"basis": EXPLORATORY, **disp}
        out["runs"][run] = entry
    if not out["runs"]:
        out["shared_start_null"] = {"missing": ["DT runs with masks"]}
        return out

    have_released = masks_root is not None and len(results.tasks_with_masks(masks_root)) >= 2
    released = {}
    for run in forensics.NULL_RUNS:
        if have_released and run in out["runs"]:
            released[run] = {kind: forensics.released_vs_run(run, root, masks_root, outside_wanda=outside)
                             for kind, outside in (("outside_wanda", True), ("whole", False))}
            out["released_vs_runs"][run] = {"basis": EXPLORATORY, "label": forensics.RELEASED_LABEL, **{
                kind: None if value is None else {"tasks": value["tasks"], "wanda_from": value["wanda_from"],
                                                  "same_task": cell_summary(value["same_task"]),
                                                  "diff_task": cell_summary(value["diff_task"])}
                for kind, value in released[run].items()}}
    predictions = None if null is None else (null.get("logit_distance_predictions")
                                             or forensics.logit_distance_predictions(null))
    for suffix in forensics.run_suffixes(root):
        gpu = forensics.GPU_SUFFIXES[suffix]
        block: dict = {"suffix": suffix, "gpu_reported": forensics.gpu_label(suffix, root)}
        for key, outside in (("noise_table", True), ("noise_table_all_deletions", False)):
            table = forensics.add_released_cells(
                forensics.noise_table(root, outside, suffix),
                (released.get(f"dt-n0d0{suffix}") or {}).get("outside_wanda" if outside else "whole"))
            block[key] = {"outside_wanda": outside,
                          "cells": {cell: None if value is None else {**cell_summary(value),
                                                                       "basis": cell_basis(cell, gpu)}
                                    for cell, value in table["cells"].items()},
                          "ratios": [{**ratio, "basis": ratio_basis(ratio)} for ratio in table["ratios"]]}
        block["variants"] = forensics.variant_table(root, suffix, transitions_by_run, predictions)
        block["variants_basis"] = ("final sparsity against P5's ranges: pre-registered; transition shares and "
                                   "overlaps with dt-n0d0: descriptive; logit-distance predictions: " + EXPLORATORY)
        block["seed_runs"] = forensics.variant_table(root, suffix, transitions_by_run, predictions,
                                                     runs=seed_runs_on(gpu, root))  # the variant summary's seed rows
        out["by_gpu"][gpu] = block
    for key in ("noise_table", "noise_table_all_deletions"):  # P5's A100 cells (the pre-registered table)
        cells = out["by_gpu"].get("A100", {}).get(key, {}).get("cells", {})
        out[key] = {cell: None if cells.get(cell) is None else {k: v for k, v in cells[cell].items() if k != "basis"}
                    for cell in forensics.NOISE_CELLS}
    for run_a, run_b, what in forensics.GPU_COMPARISONS:
        if run_a in out["runs"] and run_b in out["runs"]:
            comparison = forensics.gpu_comparison(run_a, run_b, root)
            if comparison is not None:
                out["gpu_comparisons"].append({"basis": EXPLORATORY, "what": what, **comparison})
    out["shared_start_null"] = null_section(null, null_missing, out["runs"], root)
    return out


MEMORY_UNIT = "GiB (2^30 bytes)"  # dmask.evaluate.peak_memory_gb: torch.cuda.max_memory_allocated() / 2**30


def compute_section(root=None) -> dict:
    """Return trainable parameters, and GPU time and peak memory per pulled run (from run.json), per method and GPU
    type, and in total per GPU type (A100 and T4 hours are never added together).

    Peak memory is PyTorch's peak allocation in GiB (``MEMORY_UNIT``); its keys end in ``_gb`` as run.json's do.
    """
    config_path = Path(paths.default_model_path()) / "config.json"
    if config_path.is_file():
        with open(config_path) as f:
            fft, source = plan.llama_parameters(json.load(f)), "model config.json"
    else:
        fft, source = plan.LLAMA_3_2_1B, "constant (Llama 3.2 1B)"
    out: dict = {"trainable_parameters": {"dt_mask_logits": plan.DT_TRAINABLE, "fft": fft, "fft_counted_from": source,
                                          "dt_share_of_fft": plan.DT_TRAINABLE / fft},
                 "memory_unit": MEMORY_UNIT, "runs": {}, "smoke": results.read_json("smoke", "smoke.json", root)}
    for run in results.present_runs(root):
        run_json = results.read_json(run, "run.json", root)
        if run_json is None:
            continue
        gpu = (run_json.get("environment") or {}).get("gpu")
        if run_json.get("tasks"):
            tasks = list(run_json["tasks"].values())
            train = sum(t.get("train_seconds") or 0 for t in tasks)
            evaluation = sum(t.get("eval_seconds") or 0 for t in tasks)
            out["runs"][run] = {
                "kind": "train", "method": (run_json.get("args") or {}).get("method"), "gpu": gpu,
                "hardware": results.hardware(run), "n_tasks": len(tasks), "complete": run_json.get("complete"),
                "train_hours": train / 3600, "eval_hours": evaluation / 3600, "gpu_hours": (train + evaluation) / 3600,
                "train_minutes_per_task": train / 60 / len(tasks),
                "peak_memory_train_gb": max((t.get("peak_gpu_memory_gb_train") or 0) for t in tasks),
                "peak_memory_eval_gb": max((t.get("peak_gpu_memory_gb_eval") or 0) for t in tasks)}
        elif run_json.get("settings"):
            settings = run_json["settings"]
            out["runs"][run] = {"kind": "eval", "gpu": gpu, "hardware": results.hardware(run),
                                "settings": len(settings), "complete": run_json.get("complete"),
                                "gpu_hours": sum(s.get("seconds") or 0 for s in settings) / 3600,
                                "peak_memory_gb": max((s.get("peak_gpu_memory_gb") or 0) for s in settings)}
    by_method: dict = {}
    for method in ("dt", "fft"):
        for gpu in GPUS:
            runs = [r for r in out["runs"].values() if r.get("method") == method and r["hardware"] == gpu]
            if runs:
                by_method.setdefault(method, {})[gpu] = {
                    "runs": len(runs), "gpu_hours": sum(r["gpu_hours"] for r in runs),
                    "train_minutes_per_task_mean": float(np.mean([r["train_minutes_per_task"] for r in runs])),
                    "peak_memory_train_gb": max(r["peak_memory_train_gb"] for r in runs),
                    "peak_memory_eval_gb": max(r["peak_memory_eval_gb"] for r in runs)}
    out["by_method"] = by_method
    out["total_gpu_hours"] = {gpu: sum(r["gpu_hours"] for r in out["runs"].values() if r["hardware"] == gpu)
                              for gpu in GPUS}
    return out


def failure_section(n: Numbers) -> dict:
    """Return how many questions each main run fixes or breaks relative to the base model (``failure_cases``)."""
    out = {}
    for source in (AUTHORS, DT, FFT):
        if gone := n.missing(BASE, source):
            out[source] = gone
            continue
        cases = records.failure_cases(n.choices(BASE), n.choices(source))
        counts = cases["case"].value_counts()
        fixed = cases[cases["case"] == "fixed"]
        out[source] = {"fixed": int(counts.get("fixed", 0)), "broken": int(counts.get("broken", 0)),
                       "both_wrong_run_longest": int(counts.get("longest_wrong", 0)),
                       "fixed_by_choosing_a_longest_option": int(fixed["chose_longest_char_run"].sum()),
                       "n_questions": len(records.own(n.choices(source)))}
    return out


# --------------------------------------------------------------------------------------------------- assembly

def collect(root=None, masks_root=None, n_boot: int = stats.N_BOOT, seed: int = 0, seeds=(0, 1, 2),
            out=None) -> dict:
    """Return every report number (see the module docstring).

    ``out``: the folder of the shared-start null's cache (``forensics.cached_shared_start_null``; the CLI passes
    its ``--out``, where ``forensics`` writes it); None computes the null without a cache. ``settings`` names the
    two roots as ``portable_path`` writes them (``$DL3_RESULTS/runs``, ``$DL3_DATA/authors_masks``).
    """
    root = root or runs_root()
    masks_root = masks_root or paths.default_authors_masks()
    n = Numbers(root, n_boot, seed)
    n_without = Numbers(root, n_boot, seed, exclude=records.exclude_keys("repeats"))
    null, null_missing = shared_start(root, out, masks_root)
    dt_runs = dt_runs_section(root, masks_root, null, null_missing)
    predictions = {"P1": p1(n), "P2": p2(n), "P3": p3(n, seed), "P4": p4(n), "P5": p5(dt_runs), "P6": p6(n),
                   "P7": p7(n)}
    repeats = repeats_section(n, n_without, seed)
    without = {(row["prediction"], row["claim"]): row for row in verdicts(repeats["without"], paper=False)}
    verdict_rows = []
    for row in verdicts(predictions):
        other = without.get((row["prediction"], row["claim"]))
        verdict_rows.append({**row, "without_repeats": None if other is None else
                             {"value": other["value"], "verdict": other["verdict"]}})
    report = {
        "settings": {"runs_root": portable_path(root), "masks_root": portable_path(masks_root), "n_boot": n_boot,
                     "seed": seed, "split_seed": 0, "shared_start_null": f"missing: {null_missing}" if null is None
                     else f"measured on {null['run']} (exploratory)"},
        "status": results.status(root),
        "rules": rules_section(seeds),
        "released_masks": released_masks_section(masks_root, root, null, null_missing),
        "accuracy": accuracy_section(n),
        "runs": runs_section(n),
        "verdicts": verdict_rows,
        "predictions": predictions,
        "repeats": repeats,
        "variants": variants_section(n),
        "steps": steps_section(n),
        "dt_runs": dt_runs,
        "compute": compute_section(root),
        "failure_cases": failure_section(n),
    }
    # Imported here: analysis.review imports this module.
    from analysis import review
    report["review"] = review.review_section(report, n, n_without, null, seed)
    return report


# ----------------------------------------------------------------------------------------------------- Markdown

def fmt(value, digits: int = 2, signed: bool = False) -> str:
    """Format a number for the tables; None or NaN reads 'n/a'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"


def ci(entry: dict, digits: int = 2, signed: bool = False) -> str:
    """Return 'estimate [low, high]' of an interval entry (a partial one flagged), or what it is missing."""
    if "missing" in entry:
        return "missing: " + ", ".join(entry["missing"])
    value = entry.get("estimate", entry.get("macro", entry.get("fraction", entry.get("mean_over_tasks"))))
    low, high = fmt(entry["ci_low"], digits, signed), fmt(entry["ci_high"], digits, signed)
    text = f"{fmt(value, digits, signed)} [{low}, {high}]"
    if entry.get("partial"):
        text = f"PARTIAL ({entry['n_tasks']} of {N_TASKS} tasks: {', '.join(entry['tasks'])}): {text}"
    return text


def table(header: list[str], rows: list[list]) -> list[str]:
    """Return a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [*lines, ""]


def value_text(entry) -> str:
    """Return a verdict row's value as text: an interval, a ratio, a correlation, a sparsity, or what is missing."""
    if not isinstance(entry, dict):
        return str(entry)
    if "missing" in entry:
        return "missing: " + ", ".join(entry["missing"])
    if "ci_low" in entry:
        return ci(entry, signed=not {"macro", "mean_over_tasks", "fraction"} & set(entry))  # differences signed
    if "ratio" in entry:
        return fmt(entry["ratio"])
    if "rho" in entry:
        return f"{fmt(entry['rho'], signed=True)} (permutation p = {fmt(entry['p_perm'], 3)})"
    if "final_mean" in entry:
        return f"{fmt(entry['final_mean'], 3)}%"
    return "see the P5 rows"


def markdown(report: dict) -> str:
    """Return the report numbers as Markdown tables."""
    s = report["settings"]
    lines = ["# Report numbers", "",
             (f"Generated by `python -m analysis.report_numbers` from `{s['runs_root']}` and `{s['masks_root']}`; "
              f"bootstrap: {s['n_boot']:,} resamples of questions within categories, seed {s['seed']}; "
              "split seed 0. Accuracies are means of the 14 per-category accuracies (%), choices by the authors' "
              "rule. Runs not pulled yet are listed as not run, missing inputs of pulled runs as missing; PARTIAL "
              "marks records covering fewer than 14 categories "
              "(their value is the mean over those categories, not the paper's metric). A100 runs (NYU HPC) and "
              "T4 runs (Kaggle, `-t4`) are compared only in the A100-vs-T4 rows."), ""]
    lines += ["## Runs", ""]
    lines += table(["run", "what", "GPU", "pulled", "DONE", "complete", "tasks", "record variants"],
                   [[r["run"], r["what"], r.get("gpu") or r["hardware"], fmt(r["present"]), fmt(r["done"]),
                     fmt(r["complete"]),
                     "-" if r["n_tasks"] is None else f"{r['n_tasks']} of {N_TASKS}" + (" PARTIAL" if r["partial"]
                                                                                       else ""),
                     ", ".join(r["variants"]) or "-"] for r in report["status"] if r["present"] or r["run"]
                    in results.KNOWN_RUNS])

    rules = report["rules"]
    lines += ["## Answer-length rules (no model; % of test questions)", ""]
    header = ["seed", "row", "chance", "chance (authors' rule)", "longest, random tie (index)",
              "longest, first on ties (index)", "longest, random tie (authors')", "shortest", "longest in tokens",
              "answer strictly shorter", "answer unique longest"]
    rows = []
    for seed, entry in rules["seeds"].items():
        for row_name, v in entry.items():
            rows.append([seed, row_name, fmt(v.get("chance")), fmt(v.get("chance_authors")),
                         fmt(v.get("longest_char_index")), fmt(v.get("longest_first_char_index")),
                         fmt(v.get("longest_char")), fmt(v.get("shortest_char")), fmt(v.get("longest_tok")),
                         fmt(v.get("share_shorter_char")), fmt(v.get("share_unique_longest_char"))])
    lines += table(header, rows)

    lines += released_lines(report["released_masks"])

    acc = report["accuracy"]
    lines += ["## Accuracy (macro, 95% CI)", "",
              ("Scorings marked (exploratory) were added after the first GPU results: `plain_sum` (summed answer "
               "loss), `pmi_token` / `bos_pmi_token` (per-token PMI, mean loss with minus without the question). "
               "The pre-registered PMI is the summed one (`pmi`)."), ""]
    rows = [[key, value["what"], "-", "-", ci(value), fmt(value["n_questions"])] for key, value in acc["rules"].items()]
    for source, entry in acc["sources"].items():
        for scoring, value in entry["scorings"].items():
            rows.append([source, entry["what"], entry["hardware"],
                         scoring + (" (exploratory)" if value.get("exploratory") else ""), ci(value),
                         fmt(value.get("n_questions"))])
    known = record_sources(local_path(s["runs_root"]))
    pulled = {r["run"] for r in report["status"] if r["present"]}  # a source of a run not pulled is "not run"
    rows += [[source, known.get(source, "-"), "-", "-", "missing" if source.split(":")[0] in pulled else "not run",
              "-"] for source in acc["missing_sources"]]
    lines += table(["source", "what", "GPU", "scoring", "accuracy [95% CI]", "questions"], rows)

    lines += ["## Runs: accuracy and gain over the base model on the same GPU (plain scoring)", ""]
    rows = [[source, entry["what"], entry["hardware"], ci(entry["accuracy"]), entry.get("baseline", "-"),
             ci(entry["gain"], signed=True) if "gain" in entry else "-"] for source, entry in report["runs"].items()]
    lines += table(["source", "what", "GPU", "accuracy [95% CI]", "base", "gain [95% CI]"], rows) if rows else \
        ["no records pulled", ""]

    lines += ["## Verdicts of the pre-registered predictions (docs/plan.md, thresholds in analysis/plan.py)", "",
              ("'not run' names the missing or partial inputs. The basis column says what a threshold rests on: "
               "the plan ('pre-registered'); a numeric reading of the plan's words written after the first GPU "
               "results ('reading added after results', plan.READINGS_AFTER_RESULTS); a DT prediction applied to "
               "FFT by analogy; or nothing (a number reported without a threshold). Rows marked 'exploratory (not "
               "pre-registered)' are analyses added after the plan (P5 with the released masks as the other noise "
               "draw). The last two columns repeat the row without the 92 repeated test questions (P1's "
               "comparisons with the paper stay on all questions)."), ""]
    rows = []
    for row in report["verdicts"]:
        other = row.get("without_repeats")
        rows.append([row["prediction"], row["claim"], row["threshold"], row["basis"], value_text(row["value"]),
                     row["verdict"] + (f"; {row['note']}" if row["note"] else ""),
                     "-" if other is None else value_text(other["value"]),
                     "-" if other is None else other["verdict"]])
    lines += table(["", "prediction", "threshold", "basis", "value", "verdict", "value without repeats",
                    "verdict without repeats"], rows)

    lines += ["## Pre-registered predictions (docs/plan.md): the quantities", ""]
    lines += prediction_lines(report["predictions"])

    lines += repeats_lines(report["repeats"])
    lines += variants_lines(report["variants"], report["steps"], report["dt_runs"])

    lines += dt_runs_lines(report["dt_runs"])

    comp = report["compute"]
    tp = comp["trainable_parameters"]
    lines += ["## Compute", "",
              (f"Trainable parameters: DT {tp['dt_mask_logits']:,} mask logits ({fmt(100 * tp['dt_share_of_fft'], 1)}% "
              f"of the model); FFT {tp['fft']:,} ({tp['fft_counted_from']}). GPU hours below are the training and "
              "evaluation time measured per task (model loading excluded), per GPU type. Peak memory is PyTorch's "
              f"peak allocation in {comp.get('memory_unit', MEMORY_UNIT)}."), ""]
    rows = [[run, r["kind"], r.get("method") or "-", r.get("gpu") or r["hardware"], fmt(r["gpu_hours"]),
             fmt(r.get("train_minutes_per_task"), 1), fmt(r.get("peak_memory_train_gb", r.get("peak_memory_gb")), 1),
             fmt(r.get("peak_memory_eval_gb"), 1)] for run, r in comp["runs"].items()]
    lines += table(["run", "kind", "method", "GPU", "GPU hours", "train min / task", "peak GiB (train or eval run)",
                    "peak GiB (eval)"], rows) if rows else ["no run.json pulled", ""]
    for method, per_gpu in comp["by_method"].items():
        for gpu, m in per_gpu.items():
            lines += [(f"- {method.upper()} on {gpu}: {m['runs']} runs, {fmt(m['gpu_hours'])} GPU hours, "
                       f"{fmt(m['train_minutes_per_task_mean'], 1)} min per task, peak "
                       f"{fmt(m['peak_memory_train_gb'], 1)} GiB training, "
                       f"{fmt(m['peak_memory_eval_gb'], 1)} GiB evaluation")]
    lines += ["- total: " + "; ".join(f"{fmt(hours)} {gpu} GPU hours" for gpu, hours in
                                      comp["total_gpu_hours"].items()), ""]

    lines += ["## Failure cases (vs the base model)", ""]
    rows = [[source, *(["missing"] * 4)] if "missing" in v else
            [source, v["fixed"], v["broken"], v["fixed_by_choosing_a_longest_option"], v["both_wrong_run_longest"]]
            for source, v in report["failure_cases"].items()]
    lines += table(["run", "fixed", "broken", "fixed with a longest option", "both wrong, run chose a longest"], rows)
    if report.get("review") is not None:
        # Imported here: analysis.review imports this module.
        from analysis import review
        lines += review.review_lines(report["review"])
    return "\n".join(lines)


READABLE = {"authors_masks": "released masks", "dt_n0d0": "our DT (dt-n0d0)", "fft_lr3e-6_d0": "FFT (lr 3e-6)",
            "base": "base model", "dt": "DT", "fft": "FFT", "base_t4": "base model (T4)",
            "authors_masks_t4": "released masks (T4)", "dt_n0d0_t4": "our DT (dt-n0d0-t4)"}


def readable(key: str) -> str:
    """Return the report wording of a JSON key (``half_minus_authors_masks`` -> ``half minus released masks``)."""
    if key in READABLE:
        return READABLE[key]
    return key.replace("authors_masks", "released masks").replace("_", " ")


def prediction_rows(p: dict) -> list[list]:
    """Return the rows (prediction, quantity, value with 95% CI, threshold, check) of the predictions in ``p``.

    Only the predictions present in ``p`` are listed (the repeats section passes P1, P2, P3, P4 and P7).
    """
    rows = []

    def add(prediction: str, quantity: str, entry, threshold: str = "", check: str = ""):
        rows.append([prediction, quantity, value_text(entry), threshold, check])

    def check_of(entry: dict, key: str) -> str:
        return "-" if "missing" in entry or key not in entry else fmt(entry[key])

    if "P1" in p:
        p1_ = p["P1"]
        for key, quantity in (("authors_masks", "released masks, accuracy"),
                              ("dt_n0d0", "our DT (noise 0, data 0), accuracy"),
                              ("dt_n0d0_t4", "our DT on the T4 (dt-n0d0-t4), accuracy"),
                              ("base", "base model, accuracy"), ("fft_lr3e-6_d0", "FFT lr 3e-6, accuracy")):
            entry = p1_[key]
            threshold = "" if "target" not in entry else (
                f"{fmt(entry['target'])} +- {entry['tolerance']}" if "tolerance" in entry
                else f"paper {fmt(entry['target'])}")
            add("P1", quantity, entry, threshold, check_of(entry, "within_tolerance"))
        seeds = p1_["dt_seeds"]
        add("P1", "DT seeds: mean (sd) [min, max]", "missing" if "missing" in seeds else
            f"{fmt(seeds['mean'])} ({fmt(seeds['sd'])}) [{fmt(seeds['min'])}, {fmt(seeds['max'])}], n = {seeds['n']}")
        add("P1", "DT repeat minus original (nondeterminism)", p1_["repeat_minus_original"])
        add("P1", "our DT minus released masks", p1_["dt_n0d0_minus_authors_masks"])
    if "P2" in p:
        p2_ = p["P2"]
        add("P2", "base: BOS minus no BOS", p2_["bos_effect_on_base"])
        for label, _ in P2_FULL:
            entry = p2_[f"bos_share_of_{label}_gain"]
            add("P2", f"{readable(label)}: BOS's share of the gain", entry, ">= 0.50",
                check_of(entry, "meets_threshold"))
            add("P2", f"{readable(label)}: gain over base, both with BOS", p2_[f"{label}_gain_with_bos"])
    if "P3" in p:
        p3_ = p["P3"]
        for label in ("dt", "fft"):
            entry = p3_[f"shufq_share_of_{label}_gain"]
            add("P3", f"question-shuffled share of the {readable(label)} gain", entry, ">= 0.67",
                check_of(entry, "meets_threshold"))
        for label, _ in P3_FULL:
            entry = p3_[label]
            who = readable(label)
            add("P3", f"{who}: gain over base", entry["overall"])
            if "missing" in entry["overall"]:
                continue  # the subset, scoring and correlation rows need the same records
            for key in [k for k in entry if k.startswith(("shorter_", "tied_longest_", "unique_longest_"))
                        and not k.startswith("shorter_share")]:
                add("P3", f"{who}: gain, answer {key.replace('_', ' ')}", entry[key])
            for key in [k for k in entry if k.startswith("shorter_share_of_gain")]:
                add("P3", f"{who}: {key.replace('_', ' ')}", fmt(entry[key]["ratio"]), "< 0.33",
                    fmt(entry[key]["meets_threshold"]))
            for scoring, spec in records.SCORINGS.items():
                if scoring != "plain":
                    add("P3", f"{who}: gain under {scoring}" + (" (exploratory)" if spec.exploratory else ""),
                        entry[f"gain_{scoring}"], "pre-registered" if scoring == "pmi" else "")
            rho = entry.get("spearman_gain_vs_longest_rate")
            if rho:
                add("P3", f"{who}: Spearman(gain, longest-option rate)",
                    f"{fmt(rho['rho'], signed=True)} (permutation p = {fmt(rho['p_perm'], 3)})")
        for label, per_scoring in p3_["chose_longest"].items():
            add("P3", f"{readable(label)}: chose a longest option, % of questions (random choice)",
                "; ".join(f"{scoring} " + ("missing" if "missing" in value else
                                           f"{fmt(value['macro'], 1)} ({fmt(value['expected_random_macro'], 1)})")
                          for scoring, value in per_scoring.items()))
    if "P4" in p:
        p4_ = p["P4"]
        if "missing" in p4_:
            add("P4", "transfer: diagonal minus off-diagonal", p4_)
        else:
            add("P4", "transfer: diagonal minus off-diagonal", p4_["diagonal_minus_off_diagonal"], "~0 or > 0",
                p4_["diagonal_minus_off_diagonal"]["sign"])
            add("P4", "eval tasks whose own mask is better / worse (CI)",
                f"{len(p4_['eval_tasks_above_0'])} / {len(p4_['eval_tasks_below_0'])} of 14")
    if "P5" in p:
        p5_ = p["P5"]
        cells = p5_["cells"]

        def cell_text(value: dict | None, gpu: str, cell: str):
            if value is None:  # name the runs not run (or what else the cell lacks)
                return {"missing": p5_.get("missing_cells", {}).get(gpu, {}).get(cell) or ["its runs"]}
            return f"{fmt(value['mean_jaccard'], 4)} ({fmt(value['mean_vs_chance'], 1)}x chance)"

        if "missing" in cells:
            add("P5", "overlap table", cells)
        else:
            for cell, value in cells.items():
                add("P5", f"Jaccard outside Wanda: {cell.replace('_', ' ')}"
                    + (" (exploratory)" if cell_basis(cell, "A100") == EXPLORATORY else ""),
                    cell_text(value, "A100", cell))
            for ratio, value in p5_["jaccard_ratios"].items():
                add("P5", f"Jaccard ratio {ratio}", fmt(value, 3))
        t4 = p5_.get("t4_cells")
        if t4 is not None and "missing" in t4:
            add("P5", "T4 copies: overlap table", t4)
        elif t4 is not None:
            for cell, value in t4.items():
                add("P5", f"T4 copies, Jaccard outside Wanda: {cell.replace('_', ' ')}"
                    + (" (exploratory)" if cell_basis(cell, "T4") == EXPLORATORY else ""),
                    cell_text(value, "T4", cell))
        for gpu, cells in p5_.get("released_cells", {}).items():
            if "missing" in cells:
                add("P5", f"{gpu}: released masks vs {results.on_hardware(DT, gpu)} (exploratory)", cells)
                continue
            for cell, value in cells.items():
                add("P5", f"{gpu}: Jaccard outside Wanda, {cell.replace('_', ' ')} (exploratory)",
                    cell_text(value, gpu, cell))
        for gpu, ratios in p5_.get("noise_ratios", {}).items():
            for ratio in ratios:
                add("P5", f"{gpu}: ratio of mean Jaccard, {ratio['comparison']}"
                    + (" (exploratory)" if ratio["basis"] == EXPLORATORY else ""), fmt(ratio["ratio"], 3))
        for run, value in p5_["sparsity"].items():
            if "missing" in value:
                add("P5", f"{run}: final sparsity %", value)
                continue
            ranges = {h: v for h, v in value.items() if isinstance(v, dict)}
            add("P5", f"{run}: final sparsity % (mean)", fmt(value["final_mean"], 3),
                "; ".join(f"{h} {fmt_range(v['range'])}" for h, v in ranges.items()),
                "; ".join(f"{h}: {fmt(v['mean_in_range'])}" for h, v in ranges.items()))
    if "P6" in p:
        p6_ = p["P6"]
        add("P6", "core only minus base", p6_["core_only_minus_base"], "abs(difference) <= 1",
            check_of(p6_["core_only_minus_base"], "within_tolerance"))
        for key in [k for k in p6_ if k != "core_only_minus_base"]:
            add("P6", readable(key).replace(" t4", " (T4)"), p6_[key])
    if "P7" in p:
        p7_ = p["P7"]
        add("P7", "DT minus FFT (lr 3e-6)", p7_["dt_minus_fft_lr3e-6"], f"paper {p7_['paper_gap']}")
        add("P7", "FFT lr 1e-5 minus lr 3e-6", p7_["fft_lr1e-5_minus_lr3e-6"])
        add("P7", "DT minus FFT (lr 1e-5)", p7_["dt_minus_fft_lr1e-5"])
        add("P7", "FFT lr 1e-5, accuracy", p7_["fft_lr1e-5"])
        for run, entry in p7_["dt_minus_each_fft_run"].items():
            add("P7", f"dt-n0d0 minus {run}", entry)
        for key, label in (("fft_lr3e-6_seeds", "FFT lr 3e-6 seeds"), ("dt_seeds", "DT seeds")):
            seeds = p7_[key]
            add("P7", f"{label}: mean (sd)", "missing" if "missing" in seeds else
                f"{fmt(seeds['mean'])} ({fmt(seeds['sd'])}), n = {seeds['n']}")
    return rows


PREDICTION_HEADER = ["", "quantity", "value [95% CI]", "pre-registered", "check"]


def prediction_lines(p: dict) -> list[str]:
    """Return the P1-P7 rows as a Markdown table: quantity, value with 95% CI, threshold, check."""
    return table(PREDICTION_HEADER, prediction_rows(p))


def repeats_lines(rep: dict) -> list[str]:
    """Return the repeated-questions section: counts, accuracy on the repeats, gains per category, and P1, P2, P3,
    P4 and P7 side by side with and without the 92 repeats."""
    counts = rep["counts"]
    lines = ["## Repeated test questions", "",
             (f"Definition: {rep['definition']}. Counts (seed-0 split): "
              + "; ".join(f"{subset} {value['n']} ("
                          + ", ".join(f"{task} {k}" for task, k in value["per_task"].items()) + ")"
                          for subset, value in counts.items())
              + ". The verbatim counts compare the texts without stripping."), ""]
    rows = [[readable(label), "missing: " + ", ".join(v["missing"]) if "missing" in v else
             f"{fmt(v['pooled'], 1)} (n = {v['n_questions']}; "
             + ", ".join(f"{task} {fmt(acc, 1)}" for task, acc in v["per_task"].items()) + ")"]
            for label, v in rep["accuracy_on_repeats"].items()]
    lines += table(["arm", "% correct on the 92 repeats (per category)"], rows)
    rows = [[readable(label), task, fmt(entry["all"][task], signed=True), fmt(entry["without_repeats"][task],
                                                                              signed=True)]
            for label, entry in rep["gain_per_task"].items() for task in entry["all"]]
    if rows:
        lines += table(["arm", "category", "gain over base (all questions)", "gain over base (without repeats)"],
                       rows)
    lines += ["P1, P2, P3, P4 and P7 without the 92 repeats (macro mean still over 14 categories):", ""]
    lines += table(PREDICTION_HEADER, prediction_rows(rep["without"]))
    return lines


def kept_pct(share):
    """A share as a percentage with one decimal; one that rounds to 100.0 without being 1 prints as '>99.9'."""
    if share is None:
        return "-"
    if share < 1 and round(100 * share, 1) >= 100:
        return ">99.9"
    return fmt(100 * share, 1)


def variant_summary_lines(variants: dict, dt: dict | None) -> list[str]:
    """Return, per GPU type with a pulled DT run, one table of dt-n0d0, its repeat, the initialisation variants and
    dt-n0d0's other seeds (rows marked "seed run"; exploratory): final sparsity, how much of the start is kept, the
    Wanda-set share, the overlap with dt-n0d0 outside the Wanda sets, and the accuracies (plain and option-only) with
    the paired differences to dt-n0d0 and the gain over the base model on the same GPU."""
    lines = []
    for gpu, block in ((dt or {}).get("by_gpu") or {}).items():
        accuracy = {variants["reference"][gpu]["run"]: variants["reference"][gpu],
                    variants["repeat"][gpu]["run"]: variants["repeat"][gpu], **variants["init_variants"][gpu],
                    **(variants.get("seed_runs") or {}).get(gpu, {})}
        reference = variants["reference"][gpu]["run"]
        seed_rows = block.get("seed_runs") or []
        seed_names = {row["run"] for row in seed_rows}
        rows = []
        for row in [*block["variants"], *seed_rows]:
            numbers = accuracy.get(row["run"]) or {}
            missing = {"missing": [row["run"]]}
            label = row["run"] + (" (seed run)" if row["run"] in seed_names else "")
            if not row["present"] and "missing" in numbers.get("accuracy", missing):
                rows.append([label, "not run", *["-"] * 10])
                continue
            if row["run"] == reference:
                versus = "reference"
            elif "jaccard_vs_reference" in row:
                floor = "" if row.get("repeat_floor") is None or row["run"] == f"dt-n0d0-rep{block['suffix']}" \
                    else f" (repeat {fmt(row['repeat_floor'], 4)})"
                versus = fmt(row["jaccard_vs_reference"], 4) + floor
            else:
                versus = "-"
            present = row["present"]
            rows.append([
                label, (str(row["n_tasks"]) + (" PARTIAL" if row["partial"] else "")) if present else "-",
                f"{fmt(row['final_mean'], 3)} [{fmt(row['final_min'], 3)}-{fmt(row['final_max'], 3)}]" if present
                else "-",
                fmt(row["initial_mean"], 3) if present else "-",
                kept_pct(row.get("initial_kept_share")),
                fmt(100 * row["final_in_wanda_share"], 1) if row.get("final_in_wanda_share") is not None else "-",
                versus, ci(numbers.get("accuracy", missing)),
                "-" if row["run"] == reference else ci(numbers.get("minus_dt_n0d0", missing), signed=True),
                ci(numbers.get("gain_over_base", missing), signed=True), ci(numbers.get("option_only", missing)),
                "-" if row["run"] == reference else ci(numbers.get("option_only_minus_dt_n0d0", missing),
                                                       signed=True)])
        base = variants["reference"][gpu]["base"]
        lines += [f"### Initialisation variants, {gpu} runs: summary", "",
                  (f"Final %: mean over tasks [range]; start %: initial deletions (mean); kept from start: the "
                   f"share of the initial deletions still deleted at the end; in Wanda: the share of the final "
                   f"deletions in the task's Wanda set; J vs {reference}: mean Jaccard of the final masks outside "
                   f"the Wanda sets, task by task (the repeat run's on the same tasks: the nondeterminism floor). "
                   f"Accuracies: macro, 95% CI; differences paired by question; gain over {base} (plain scoring); "
                   f"option-only: the options scored without the question. A run whose records cover fewer than 14 "
                   f"categories reads missing."
                   + (" Rows marked 'seed run': dt-n0d0's other seeds (dt-n1d0: noise seed 1; dt-n0d1: data seed 1; "
                      "dt-n2d2: noise and data seed 2), the same columns (exploratory)." if seed_rows else "")), ""]
        lines += table(["run", "tasks", "final % mean [range]", "start %", "kept from start %", "final in Wanda %",
                        f"J vs {reference} outside Wanda", "accuracy [95% CI]", f"minus {reference} [95% CI]",
                        "gain over base [95% CI]", "option-only accuracy [95% CI]",
                        f"option-only minus {reference} [95% CI]"], rows)
    return lines


def variants_lines(variants: dict, steps: dict, dt: dict | None = None) -> list[str]:
    """Return the initialisation-variant (with ``variant_summary_lines`` given ``dt``, the DT runs' section),
    repeat-floor, A100-vs-T4 and learning-curve tables."""
    lines = ["## Initialisation variants, nondeterminism floor, hardware", ""]
    lines += variant_summary_lines(variants, dt)
    rows = []
    for gpu, runs in variants["init_variants"].items():
        for run, entry in runs.items():
            rows.append([gpu, run, ci(entry["accuracy"]), ci(entry["minus_dt_n0d0"], signed=True),
                         ci(entry["gain_over_base"], signed=True), ci(entry["option_only"]),
                         ci(entry["option_only_minus_dt_n0d0"], signed=True)])
    lines += table(["GPU", "run", "accuracy [95% CI]", "minus dt-n0d0 on the same GPU [95% CI]",
                    "gain over the base model on the same GPU [95% CI]", "option-only accuracy [95% CI]",
                    "option-only minus dt-n0d0 [95% CI]"], rows)
    rows = [[gpu, ci(entry, signed=True)] for gpu, entry in variants["repeat_floor"].items()]
    lines += table(["GPU", "dt-n0d0-rep minus dt-n0d0 [95% CI] (nondeterminism floor)"], rows)
    rows = [[readable(label), ci(entry, signed=True)] for label, entry in variants["a100_minus_t4"].items()]
    lines += table(["evaluation", "A100 minus T4 [95% CI]"], rows)
    lines += ["## dt-n0d0 over training (e-dt-steps)", ""]
    rows = [["0 (base model)", ci(steps["step0_base"]), "-", "-"]]
    rows += [[str(step), ci(steps[f"step{step}"]["accuracy"]), ci(steps[f"step{step}"]["minus_base"], signed=True),
              ci(steps[f"step{step}"]["minus_final"], signed=True)] for step in STEPS]
    rows += [["400 (final masks)", ci(steps["step400_final"]), "-", "-"]]
    lines += table(["step", "accuracy [95% CI]", "minus base", "minus final masks"], rows)
    return lines


def released_lines(rm: dict) -> list[str]:
    """Return the released-mask forensics: sparsity, core and union; the k-histogram against independence
    (pre-registered) and under a shared start (exploratory); the pairwise overlaps and the dispersion, with bases."""
    lines = ["## Released masks (forensics)", ""]
    if "missing" in rm:
        return [*lines, f"missing: {', '.join(rm['missing'])}", ""]
    null = rm.get("shared_start_null") or {"missing": ["the shared-start null (not computed)"]}
    have_null = "missing" not in null
    core = rm.get("wanda_initially_deleted_expected_detail") or {"value": rm["wanda_initially_deleted_expected"],
                                                                   "min": None, "source": "-"}
    spread_text = (f" [{fmt(core['min'], 0)}-{fmt(core['max'], 0)} over tasks]"
                   if core.get("min") is not None and core.get("n_tasks", 0) > 1 else "")
    lines += [(f"{rm['n_masks']} masks; each deletes {fmt(rm['percent_min'], 3)}-{fmt(rm['percent_max'], 3)}% "
               f"(mean {fmt(rm['percent_mean'], 3)}%) of {rm['total_weights']:,} gate_proj weights; union "
               f"{rm['union']:,} ({fmt(rm['union_percent'])}%); deleted by all {rm['n_masks']} (the core): "
               f"{rm['core']:,} (Wanda set initially deleted, expected: {fmt(core['value'], 0)}{spread_text}; "
               f"{core['source']})."), ""]
    k_null = null.get("k_expected") if have_null else None
    scaled = null.get("scaled") if have_null else None
    k_scaled = scaled.get("k_expected") if scaled and "missing" not in scaled else None
    header = ["k", "weights deleted by exactly k masks", "expected if independent (pre-registered null)"]
    if k_null:
        header += [f"expected under a shared start ({null['run']}; exploratory)", "observed / shared start"]
    if k_scaled:
        header += ["shared start scaled to the released masks (exploratory)", "observed / scaled"]
    ratio = null.get("k_observed_over_expected") or {}
    ratio_scaled = (scaled or {}).get("k_observed_over_expected") or {}
    rows = [[k, f"{rm['k_observed'][k]:,}", fmt(rm["k_expected_independent"][k], 1),
             *([fmt(k_null[k], 0), fmt(ratio.get(k), 2) if k > 0 else "-"] if k_null else []),
             *([fmt(k_scaled[k], 0), fmt(ratio_scaled.get(k), 2) if k > 0 else "-"] if k_scaled else [])]
            for k in rm["k_observed"]]
    lines += table(header, rows)
    if not have_null:
        lines += [f"Shared-start null (exploratory): missing: {', '.join(null['missing'])}", ""]
    else:
        what = null["description"].removeprefix("exploratory: ")
        lines += [(f"Shared start (exploratory): {what}; that run's masks delete "
                   f"{fmt(null['run_final_percent_mean'], 3)}% on average. Counts at high k depend on how the "
                   "Wanda sets are modelled (the authors' are not released; ours stand in)."), ""]
        if k_scaled:
            unreachable = (f"; out of reach for {', '.join(scaled['unreachable'])} (every tail bin at 1)"
                           if scaled["unreachable"] else "")
            lines += [(f"Scaled to the released masks (exploratory): "
                       f"{scaled['description'].removeprefix('exploratory: ')}. Tail set: {scaled['tail_set']}. "
                       f"Factors {fmt(scaled['factor_min'], 3)}-{fmt(scaled['factor_max'], 3)} (mean "
                       f"{fmt(scaled['factor_mean'], 3)}){unreachable}; expected deletions per mask "
                       f"{fmt(scaled['expected_percent_mean'], 3)}% (released masks: {fmt(rm['percent_mean'], 3)}%)."),
                      ""]
        elif scaled:
            lines += [f"Scaled to the released masks (exploratory): missing: {', '.join(scaled['missing'])}", ""]
    lines += [("Pairwise overlaps (every pair of masks): x chance = the intersection over the one expected if the "
               "two masks deleted independently at their per-layer rates; the ratio of means divides the mean "
               "intersection by the mean chance, the mean of ratios averages the per-pair ratios. For the null the "
               "Jaccard column is the Jaccard of the expected counts."), ""]
    rows = [["all deletions", fmt(rm["pairwise_mean_intersection"], 0), fmt(rm["pairwise_mean_jaccard"], 4),
             fmt(rm["pairwise_ratio_of_means"], 1), fmt(rm["pairwise_mean_of_ratios"], 1), "descriptive"],
            [f"outside the core (k = {rm['n_masks']})", fmt(rm["pairwise_mean_intersection_outside_core"], 0),
             fmt(rm.get("pairwise_mean_jaccard_outside_core"), 4),
             fmt(rm.get("pairwise_ratio_of_means_outside_core"), 1),
             fmt(rm["pairwise_mean_of_ratios_outside_core"], 1), "descriptive"]]
    if have_null:
        if "observed_ratio_of_means_outside_wanda" in null:
            rows.append([f"outside our Wanda sets ({null['wanda_sets_from']}'s, standing in for the authors')",
                         fmt(null["observed_mean_intersection_outside_wanda"], 0),
                         fmt(null["observed_mean_jaccard_outside_wanda"], 4),
                         fmt(null["observed_ratio_of_means_outside_wanda"], 1),
                         fmt(null["observed_mean_of_ratios_outside_wanda"], 1), EXPLORATORY])
        nulls = [("shared-start null", null["pairwise_expected"])]
        if k_scaled:
            nulls.append(("shared-start null scaled to the released masks", scaled["pairwise_expected"]))
        for what, pairwise in nulls:
            for kind, label in (("all", "all deletions"), ("outside_wanda", "outside the Wanda sets")):
                expected = pairwise[kind]
                rows.append([f"{what}, {label} (expected)", fmt(expected["mean_intersection"], 0),
                             fmt(expected["jaccard_of_expectations"], 4), fmt(expected["ratio_of_means"], 1),
                             fmt(expected["mean_of_ratios"], 1), EXPLORATORY])
    lines += table(["weights compared", "mean intersection", "mean Jaccard", "x chance (ratio of means)",
                    "x chance (mean of ratios)", "basis"], rows)
    disp = rm.get("dispersion")
    if disp:
        lines += [("Dispersion: the variance of the deletion counts per row (output neuron) or per column (input "
                   "feature) over the binomial variance at the layer's rate, averaged over layers and masks; 1 = as "
                   "uniform as independent deletions. The split into the core and the rest locates the whole masks' "
                   "concentration."), ""]
        lines += table(["part", "rows (neurons)", "columns (input features)", "largest column count", "basis"],
                       [[name, fmt(disp[key]["row"]), fmt(disp[key]["col"]), fmt(disp[key]["col_max"]), basis]
                        for key, name, basis in (("whole", "whole masks", "descriptive"),
                                                 ("core", f"core (deleted by all {rm['n_masks']})", EXPLORATORY),
                                                 ("tail", "each mask minus the core", EXPLORATORY))])
        lines += [disp["reading"], ""]
    return lines


DISPERSION_PARTS = (("final", "final mask"), ("wanda", "Wanda set"), ("final_outside_wanda", "final outside Wanda"),
                    ("initial_outside_wanda", "initial outside Wanda (check: ~1 for the paper init)"),
                    ("newly_deleted", "newly deleted"))


def z_range(low: float, high: float) -> str:
    """Format a bin of standardised initial logits whose ends may be infinite."""
    if math.isinf(low):
        return f"z < {high:g}"
    return f"z >= {low:g}" if math.isinf(high) else f"{low:g} <= z < {high:g}"


def observed_text(value) -> str:
    """Return an observed final sparsity (%) next to a prediction: the value, PARTIAL / missing, or not run."""
    if value is None:
        return "not run"
    return "missing: " + ", ".join(value["missing"]) if isinstance(value, dict) else fmt(value, 3)


def dt_runs_lines(dt: dict) -> list[str]:
    """Return the DT-run tables: sparsity and transitions per run; per GPU type P5's overlap cells and ratios (each
    with its basis) and the init-variant table; then the exploratory analyses: the dispersion of the mask parts,
    our masks vs the released ones, the same settings run twice, and the shared-start null."""
    lines = ["## DT runs: sparsity and mask transitions", "",
             ("Shares are of the counts summed over a run's tasks. The prior is the set the initialisation shifted "
              "down: the Wanda set W (paper and sigma-0 inits), the random positions (dt-randpos) or none "
              "(dt-keepall); 'prior deleted at the end' is size(P and F) / size(P) (F: the final deletions). "
              "'Wanda set deleted at the end' is size(W and F) / size(W) for every init (W is saved for every run): "
              "for dt-randpos and dt-keepall, how much of W DT deleted on its own. PARTIAL runs cover fewer than "
              "14 tasks."), ""]
    rows = []
    for run, entry in dt["runs"].items():
        t = entry.get("transitions") or {}
        rows.append([run + (f" (PARTIAL, {entry['n_tasks']} of {N_TASKS} tasks)" if entry["partial"] else ""),
                     entry["hardware"], entry.get("init", "-"), fmt(entry["initial_mean"], 3),
                     fmt(entry["final_mean"], 3), f"{fmt(entry['final_min'], 3)}-{fmt(entry['final_max'], 3)}",
                     fmt(t.get("kept_share_of_initial"), 3), fmt(t.get("newly_deleted_share_of_final"), 3),
                     entry.get("prior", "-"), fmt(t.get("prior_deleted_at_end_share"), 3),
                     fmt(t.get("wanda_kept_share"), 3), fmt(t.get("final_outside_wanda_share"), 3)])
    if not rows:
        return [*lines, "no DT run pulled", ""]
    lines += table(["run", "GPU", "init", "initial %", "final % (mean)", "final % (range)", "initial kept",
                    "final newly deleted", "prior", "prior deleted at the end", "Wanda set deleted at the end",
                    "final outside Wanda"], rows)

    for gpu, block in dt.get("by_gpu", {}).items():
        lines += [f"### P5 overlaps of the final deletions, {gpu} runs", "",
                  ("Means over task pairs. Outside Wanda: each mask outside its own task's Wanda set (a released "
                   "mask outside our Wanda set of its task); x chance: the mean of the per-pair ratios to the "
                   "intersection expected under independence. " + forensics.RELEASED_LABEL[0].upper()
                   + forensics.RELEASED_LABEL[1:] + "."), ""]
        whole = block["noise_table_all_deletions"]["cells"]
        rows = []
        for cell, value in block["noise_table"]["cells"].items():
            basis = cell_basis(cell, gpu)
            if value is None:
                rows.append([cell.replace("_", " "), basis, missing_text(cell_missing(cell, gpu, dt["runs"])),
                             "-", "-", "-", "-", "-"])
                continue
            other = whole.get(cell)
            pairs = f"{value['n_pairs']} ({value['n_tasks']} tasks)" + (
                f"; {value['masks_without_wanda']} masks without a Wanda set" if value.get("masks_without_wanda")
                else "")
            jaccard = (f"{fmt(value['mean_jaccard'], 4)} [{fmt(value['min_jaccard'], 4)}, "
                       f"{fmt(value['max_jaccard'], 4)}]")
            rows.append([cell.replace("_", " "), basis, " vs ".join(value["runs"]), pairs, jaccard,
                         fmt(value["mean_vs_chance"], 1),
                         "-" if other is None else fmt(other["mean_jaccard"], 4),
                         "-" if other is None else fmt(other["mean_vs_chance"], 1)])
        lines += table(["cell", "basis", "runs", "pairs", "outside Wanda: mean Jaccard [min, max]", "x chance",
                        "all deletions: mean Jaccard", "x chance (all)"], rows)
        if block["noise_table"]["ratios"]:
            lines += table(["ratio of mean Jaccard (outside Wanda)", "value", "basis"],
                           [[r["comparison"], fmt(r["ratio"]), r["basis"]] for r in block["noise_table"]["ratios"]])

        lines += [f"### Initialisation variants, {gpu} runs (P5)", "",
                  (f"Basis: {block['variants_basis']}. In initial / Wanda / prior: shares of the final deletions; "
                   "J vs dt-n0d0: mean Jaccard of the final masks outside the Wanda sets, task by task, with the "
                   "repeat run's on the same tasks (the nondeterminism floor); initial J: of the initial masks (1 "
                   "for the sigma and sharpness variants, which share dt-n0d0's initial hard mask)."), ""]
        rows = []
        for row in block["variants"]:
            if not row["present"]:
                rows.append([row["run"], "not run", *["-"] * 13])
                continue
            if "jaccard_vs_reference" in row:
                floor = "no repeat" if row.get("repeat_floor") is None else f"repeat {fmt(row['repeat_floor'], 4)}"
                versus = f"{fmt(row['jaccard_vs_reference'], 4)} ({floor}; {row['tasks_compared']} tasks)"
            else:
                versus = "reference" if row["run"] == f"dt-n0d0{block['suffix']}" else "-"
            checks = "; ".join(f"{name} {fmt_range(c['range'])}: {fmt(c['mean_in_range'])}"
                               for name, c in row["p5"]["ranges"].items())
            reading = (f"PARTIAL ({row['n_tasks']} of {N_TASKS} tasks): no range check" if row["partial"] else
                       row["p5"]["reading"] + (f" ({checks})" if checks else ""))
            rows.append([row["run"], row.get("init", "-"), str(row["n_tasks"]) + (" PARTIAL" if row["partial"] else ""),
                         fmt(row["initial_mean"], 3),
                         f"{fmt(row['final_mean'], 3)} [{fmt(row['final_min'], 3)}-{fmt(row['final_max'], 3)}]",
                         fmt(row.get("final_in_initial_share"), 3), fmt(row.get("final_in_wanda_share"), 3),
                         fmt(row.get("final_in_prior_share"), 3), fmt(row.get("wanda_deleted_at_end_share"), 3),
                         fmt(row.get("newly_deleted_per_task"), 0), fmt(row.get("restored_per_task"), 0), versus,
                         fmt(row.get("initial_jaccard_vs_reference"), 3), reading,
                         fmt(row.get("predicted_logit_distance"), 3)])
        lines += table(["run", "init", "tasks", "start %", "final % mean [range]", "final in initial",
                        "final in Wanda", "final in prior", "Wanda set deleted at the end", "newly deleted / task",
                        "restored / task", "J vs dt-n0d0", "initial J",
                        "final % vs P5's ranges (dt-n0d0: the released masks' range)",
                        "logit-distance prediction % (exploratory)"], rows)

    rows = [[run, entry["dispersion"]["n_tasks"],
             *[f"{fmt(entry['dispersion'][key]['row'])} / {fmt(entry['dispersion'][key]['col'])}"
               for key, _ in DISPERSION_PARTS]] for run, entry in dt["runs"].items() if "dispersion" in entry]
    if rows:
        lines += ["### Dispersion of the mask parts (exploratory)", "",
                  ("Rows (output neurons) / columns (input features): variance of the deletion counts over the "
                   "binomial variance, averaged over layers and tasks (1 = as uniform as independent deletions). "
                   "The initial deletions outside the Wanda set are i.i.d. noise for the paper init, a check of "
                   "the statistic."), ""]
        lines += table(["run", "tasks", *[name for _, name in DISPERSION_PARTS]], rows)

    if dt.get("released_vs_runs"):
        lines += ["### Our final masks vs the released masks (exploratory)", "",
                  (forensics.RELEASED_LABEL[0].upper() + forensics.RELEASED_LABEL[1:] + ". Same task: one pair "
                   "per task; different task: every ordered pair (released mask of one task, ours of another). "
                   "Outside the Wanda sets, each released mask is compared outside our Wanda set of its task."), ""]
        rows = []
        for run, entry in dt["released_vs_runs"].items():
            for kind, label in (("outside_wanda", "outside the Wanda sets"), ("whole", "whole masks")):
                value = entry.get(kind)
                if value is None:
                    rows.append([run, label, "missing", "-", "-", "-"])
                    continue
                cells = ["-" if value[cell] is None else (
                    f"{fmt(value[cell]['mean_jaccard'], 4)} ({fmt(value[cell]['mean_vs_chance'], 2)}x; "
                    f"{value[cell]['n_pairs']} pair{'' if value[cell]['n_pairs'] == 1 else 's'})")
                         for cell in ("same_task", "diff_task")]
                sources = sorted({source for source in value["wanda_from"].values() if source})
                rows.append([run, label, len(value["tasks"]), *cells,
                             ", ".join(sources) if kind == "outside_wanda" and sources else "-"])
        lines += table(["run", "weights compared", "tasks", "same task: mean Jaccard (x chance; pairs)",
                        "different task: mean Jaccard (x chance; pairs)", "Wanda sets from"], rows)

    if dt.get("gpu_comparisons"):
        lines += ["### The same settings run twice (exploratory)", "",
                  ("Per task: bits in which the Wanda sets and the initial masks differ (the noise is drawn on the "
                   "CPU, so only the Wanda calibration can differ), and the Jaccard of the final masks."), ""]
        lines += table(["runs", "what", "GPUs", "tasks", "Wanda sets: differing bits", "initial masks: differing bits",
                        "final masks: Jaccard outside Wanda", "final masks: Jaccard whole"],
                       [[" vs ".join(c["runs"]), c["what"], " / ".join(g or "unknown" for g in c["gpus"]),
                         len(c["tasks"]), fmt(c["wanda_differing_bits"]), fmt(c["init_differing_bits"]),
                         fmt(c["final_outside_wanda"]["mean_jaccard"], 4), fmt(c["final_whole"]["mean_jaccard"], 4)]
                        for c in dt["gpu_comparisons"]])

    lines += null_lines(dt.get("shared_start_null"))
    return lines


def null_ratio_text(vs_null: dict) -> str:
    """Return the summary line of a run's k-histogram against the shared-start null (``null_k_ratios``)."""
    parts = [f"{fmt(vs_null['k1'], 3)} at k = 1"]
    if vs_null["bulk_largest_deviation_k"] is not None:
        parts.append(f"largest |observed / expected - 1| for k <= {vs_null['bulk_k']}: "
                     f"{fmt(vs_null['bulk_largest_deviation'], 3)} (k = {vs_null['bulk_largest_deviation_k']}, "
                     f"ratio {fmt(vs_null['bulk_largest_deviation_ratio'], 3)})")
    if vs_null["tail_k"]:
        parts.append(f"k = {vs_null['tail_k'][0]}-{vs_null['tail_k'][1]}: {fmt(vs_null['tail_min'], 3)}-"
                     f"{fmt(vs_null['tail_max'], 3)}")
    parts.append(f"k = {vs_null['core_k']} (every mask): {fmt(vs_null['core'], 3)}")
    return "Observed / expected under the shared start (exploratory): " + "; ".join(parts) + "."


def null_lines(null: dict | None) -> list[str]:
    """Return the shared-start null of the DT runs (exploratory): P(final deleted | z), the null run's own k-histogram
    (observed / expected per k, ``null_ratio_text``) and overlaps against it, and the logit-distance predictions next
    to the observed final sparsity."""
    if null is None:
        return []
    lines = ["### Shared-start null (exploratory)", ""]
    if "missing" in null:
        return [*lines, "missing: " + ", ".join(null["missing"]), ""]
    what = null["description"].removeprefix("exploratory: ")
    lines += [(f"{what[0].upper()}{what[1:]} ({null['gpu']}; {len(null['tasks'])} tasks; noise seed "
               f"{null['noise_seed']}, std {null['noise_std']}, prior strength {null['prior_strength']}; the initial "
               "masks regenerated from run.json match masks_init exactly). z = initial noise / noise std."), ""]
    lines += table(["initial z, outside the Wanda set", "weight-tasks", "P(final deleted) %"],
                   [[z_range(b["z_low"], b["z_high"]), fmt(b["weights"]), fmt(100 * b["p_final_deleted"], 3)]
                    for b in null["p_by_z"]["outside_wanda"]])
    p, new, s = null["p_by_z"], null["newly_deleted_z"], null["prior_strength"]
    lines += [(f"Inside the Wanda set ({fmt(p['inside_wanda_weights'])} weight-tasks): P(final deleted) "
               f"{fmt(100 * p['inside_wanda_below_prior'])}% for z < {s} (they start deleted) and "
               f"{fmt(100 * p['inside_wanda_at_or_above_prior'])}% for z >= {s}. Of the {fmt(new['weights'])} newly "
               f"deleted weight-tasks, {fmt(100 * new['share_z_below_minus_1'], 1)}% started at z < -1 (z < 0: "
               f"{fmt(100 * new['share_z_below_0'], 1)}%; all weights: "
               f"{fmt(100 * new['weights_share_z_below_minus_1'], 1)}%)."), ""]
    observed = null.get("observed") or {}
    if "missing" in observed:
        lines += [f"{null['run']}'s own masks against the null: missing: {', '.join(observed['missing'])}", ""]
    elif observed:
        vs_null = null_k_ratios(observed["k"], null["k_expected"])
        lines += table(["k", f"{null['run']}: weights deleted by exactly k masks", "expected under the shared start",
                        "observed / shared start",
                        f"expected if independent ({null['run']}'s per-layer rates)"],
                       [[k, fmt(count), fmt(null["k_expected"][k], 0), fmt(vs_null["ratios"].get(int(k)), 3),
                         fmt(observed["k_expected_independent"][k], 1)]
                        for k, count in observed["k"].items() if int(k) != 0])
        lines += [null_ratio_text(vs_null), ""]
        lines += [(f"Pairwise x chance (ratio of means) of {null['run']}'s masks: "
                   f"{fmt(observed['pairwise_ratio_of_means'], 1)}x all deletions, "
                   f"{fmt(observed['pairwise_ratio_of_means_outside_wanda'], 1)}x outside the Wanda sets; the null "
                   f"expects {fmt(null['pairwise']['all']['ratio_of_means'], 1)}x and "
                   f"{fmt(null['pairwise']['outside_wanda']['ratio_of_means'], 1)}x."), ""]
    lines += table(["run", "predicted final % (logit distance; exploratory)", *[f"observed, {gpu}" for gpu in GPUS]],
                   [[base, fmt(entry["predicted_percent"], 3),
                     *[observed_text(entry["observed_final_mean"][gpu]) for gpu in GPUS]]
                    for base, entry in null["logit_distance_predictions"].items()])
    return lines


def fmt_range(bounds) -> str:
    """Format a (low, high) range whose ends may be open."""
    low, high = bounds
    if low is None:
        return f"<= {fmt(high, 3)}"
    return f">= {fmt(low, 3)}" if high is None else f"{fmt(low, 3)}-{fmt(high, 3)}"


def write(report: dict, out: Path) -> tuple[Path, Path]:
    """Write ``report_numbers.json`` and ``report_numbers.md`` under ``out``, each through a temporary file renamed
    over the old one, so that a reader never sees a half-written file."""
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "report_numbers.json", out / "report_numbers.md"
    texts = {json_path: json.dumps(report, indent=1, default=records._json_default), md_path: markdown(report) + "\n"}
    for path, text in texts.items():
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(text)
        os.replace(temporary, path)
    return json_path, md_path


def main(argv: list[str] | None = None) -> None:
    """CLI: collect every report number, write the JSON and Markdown files, and print the verdicts."""
    parser = argparse.ArgumentParser(description="Collect every number the report quotes.")
    parser.add_argument("--root", default=None, help="Runs root (default $DL3_RESULTS/runs)")
    parser.add_argument("--masks", default=None, help="Released masks (default $DL3_DATA/authors_masks)")
    parser.add_argument("--n_boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(FIGURE_DATA_DIR))
    args = parser.parse_args(argv)
    print(results.environment_note() if args.root is None else f"runs root: {args.root}")
    report = collect(args.root, args.masks, args.n_boot, args.seed, out=args.out)
    paths_written = write(report, Path(args.out))
    present = [r for r in report["status"] if r["present"]]
    print(f"runs pulled: {len(present)} ({', '.join(r['run'] for r in present)})" if present else "no run pulled")
    for r in present:
        if r["partial"]:
            print(f"  PARTIAL: {r['run']} covers {r['n_tasks']} of {N_TASKS} categories; left out of every "
                  "prediction and comparison")
    not_run = [r["run"] for r in report["status"] if not r["present"] and r["run"] in results.KNOWN_RUNS]
    if not_run:
        print(f"not run (or not pulled) yet: {', '.join(not_run)}")
    print(f"shared-start null: {report['settings']['shared_start_null']}")
    print("verdicts (all questions | without the 92 repeats):")
    for row in report["verdicts"]:
        other = row["without_repeats"]
        print(f"  {row['prediction']} {row['claim']}: {value_text(row['value'])} -> {row['verdict']}"
              + (f" | {value_text(other['value'])} -> {other['verdict']}" if other else ""))
    print(f"wrote {paths_written[0]} and {paths_written[1]}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
