"""Numbers that reviewers of the report asked for, computed with the package's own functions (records loading,
scorings, ``records.paired_difference``, the within-category bootstrap, ``questions.repeated_test_keys``) from the
records and from the sections ``analysis.report_numbers`` already holds (P3, the repeats, the DT runs, the released
masks, and the shared-start null that ``analysis.forensics`` cached).

``report_numbers.collect`` stores ``review_section``'s result under ``review``, and ``report_numbers.markdown`` prints
``review_lines``. Everything here is exploratory (not pre-registered: docs/plan.md does not name it) unless an
entry's ``basis`` says otherwise. A100 runs unless an entry names a T4 run (the T4 copies wherever their records or
masks carry the number). Keys of the result:

- ``bos_effects``: each model's accuracy with BOS minus without (paired within-category bootstrap); DT minus FFT and
  the released masks minus FFT, both with BOS;
- ``repeats``: correct answers on the 92 repeated test questions (overall and per category) and, per pair of models,
  the discordant counts with the exact two-sided McNemar (binomial) p (``mcnemar_exact``);
- ``spearman``: Spearman's rho (permutation p) of the per-category gain over the base model against the
  longest-option rule's per-category accuracy: on all questions (P3), without the repeats (the gain only, as in the
  verdict table), and with the rule's accuracy also without them;
- ``minus_chance``: the base model (plain and with BOS) minus chance (``chance_authors``: n_correct / n_options per
  question), paired per question;
- ``pmi``: the gains over the base model under the summed and the per-token PMI, on all questions and without the
  repeats (P3's numbers, not recomputed);
- ``failures``: the failure cases (``records.failure_cases``, as in ``failures_*.csv``): overlaps of the fixed and
  broken sets between the trained models (with and without the repeats), fixes and breaks per category, the fixes
  that pick a longest option, the 7-hp motor question, and the gain on the questions whose options are all numbers
  (``NUMERIC_RULE``) and on the rest;
- ``sparsity``: the per-category final sparsity of the DT runs and the released masks, its Spearman with the
  category's number of training questions, and dt-n0d0 (A100 and T4) against the released masks;
- ``wanda``: the share of each category's Wanda set deleted by the released mask and by our final masks;
- ``ranges``: per DT run with a P5 range, how many categories' final sparsity lie below, in and above it;
- ``dt_seeds``, ``fft_seeds``: each seed run's accuracy, the mean and sample sd (n - 1) over the seeds, and each seed
  minus the reference run (dt-n0d0; fft-lr3e-6-d0), the exact repeat dt-n0d0-rep listed apart;
- ``dt_minus_fft_by_data_seed``: DT minus FFT (lr 3e-6) per data seed and the mean of the three;
- ``other_masks``: P4's transfer run against the base model: the other 13 masks on each category minus the base
  model, the own mask minus the other masks, and the released masks' gain split into the repeats, any category's
  mask and the category's own mask;
- ``scorings``: the question-shuffled runs and FFT at lr 1e-5 under the plain, option-only, summed and per-token PMI
  scorings, and minus the base model under the same scoring;
- ``repeats_by_run``: correct answers on the 92 repeats of every complete record source (option-only too where
  recorded), with the DT runs' mean final sparsity.

``dt_seeds`` to ``scorings`` give every number on all questions and without the 92 repeats (both arms of a
difference without them).
"""

import math
import re

import numpy as np
import pandas as pd

from analysis import forensics, questions, records, results, shortcut, stats
from analysis import report_numbers as rn
from dmask import paths

BASE, AUTHORS, DT, FFT = rn.BASE, rn.AUTHORS, rn.DT, rn.FFT
TRANSFER = "e-authors-transfer:authors"  # the released masks' 14 x 14 transfer run (P4)
TRAINED = (("authors_masks", AUTHORS), ("dt_n0d0", DT), ("fft_lr3e-6_d0", FFT))
WHICH = ("all", "without_repeats")  # every number of seeds_review ... scorings_review on both question sets
DT_REPEAT = "dt-n0d0-rep"  # dt-n0d0 run again with the same seeds: listed with the DT seeds, not in their spread
SEED_ROLES = {"dt-n0d0": "reference: noise seed 0, data seed 0", "dt-n1d0": "noise seed 1",
              "dt-n0d1": "data seed 1", "dt-n2d2": "noise and data seed 2",
              DT_REPEAT: "exact repeat of dt-n0d0 (not in the mean and sd)",
              "fft-lr3e-6-d0": "reference: data seed 0", "fft-lr3e-6-d1": "data seed 1", "fft-lr3e-6-d2": "data seed 2"}
DATA_SEED_PAIRS = (("data seed 0", DT, FFT), ("data seed 1", "dt-n0d1", "fft-lr3e-6-d1"),
                   ("data seed 2", "dt-n2d2", "fft-lr3e-6-d2"))  # (label, DT run, FFT run on the same data order)
SCORED_RUNS = ("dt-shufq", "fft-shufq", "fft-lr1e-5-d0")  # scored like the base model under every scoring below
RUN_SCORINGS = ("plain", "option_only", "pmi", "pmi_token")
BOS_ARMS = (("base", BASE), ("authors_masks", AUTHORS), ("dt_n0d0", DT), ("fft_lr3e-6_d0", FFT),
            ("base_t4", "e-base-t4:base"), ("authors_masks_t4", "e-authors-t4:authors"))  # the T4 evals with BOS
BOS_BETWEEN = (("dt_n0d0_minus_fft", DT, FFT), ("authors_masks_minus_fft", AUTHORS, FFT))
MCNEMAR_PAIRS = (("fft_lr3e-6_d0", "dt_n0d0"), ("fft_lr3e-6_d0", "authors_masks"), ("dt_n0d0", "authors_masks"),
                 ("dt_n0d0_t4", "authors_masks_t4"))  # keys of report_numbers.REPEAT_ARMS
CHANCE_ARMS = (("base", BASE), ("base_bos", (BASE, "bos")), ("base_t4", "e-base-t4:base"),
               ("base_t4_bos", ("e-base-t4:base", "bos")))
OVERLAP_PAIRS = (("authors_masks", "dt_n0d0"), ("authors_masks", "fft_lr3e-6_d0"), ("dt_n0d0", "fft_lr3e-6_d0"))
CASES = ("fixed", "broken")
CHANCE_NAME = "chance (authors' rule)"
MOTOR_QUESTION = "A 7-hp motor takes 6.3 kilowatts at full load"  # the report's failure-case example (engineering)
LABELS = {**rn.READABLE, "base_bos": "base model with BOS", "base_t4_bos": "base model (T4) with BOS",
          "dt_n0d0_minus_fft": "our DT (dt-n0d0) minus FFT (lr 3e-6)",
          "authors_masks_minus_fft": "released masks minus FFT (lr 3e-6)"}

NUMBER = r"[-+\u2212]?\s*(?:\d+(?:\.\d*)?|\.\d+)"  # a decimal number, optionally signed ("- 4.9" too; U+2212: minus)
LEADING_NUMBER = re.compile(NUMBER + r"(?:\s*(?:[x\u00d7*]\s*10\s*\^?|[eE])\s*[-+\u2212]?\d+)?")  # a x 10^n, aEn
UNIT_EXPONENT = re.compile(r"\^\s*[-+\u2212]?\d+")
DROPPED = str.maketrans("", "", ",$%")
NUMERIC_RULE = ("an option is numeric when, after removing commas, '$' and '%', it starts with one number "
                "(optionally signed, also as '- 4.9'; decimal, or scientific: a x 10^n with x or the multiplication "
                "sign, or aEn) and the rest (a unit) has no digit except in exponents written ^n; a question is "
                "numeric when every option is. Fractions (1/2), LaTeX-formatted numbers and options with two numbers "
                "are not numeric")


def label(key: str) -> str:
    """Return the report wording of a key of this module (``report_numbers.readable`` for the others)."""
    return LABELS.get(key) or rn.readable(key)


def numeric_option(text) -> bool:
    """Return whether an option is one number with an optional unit (``NUMERIC_RULE``)."""
    stripped = str(text).translate(DROPPED).strip()
    head = LEADING_NUMBER.match(stripped)
    return head is not None and re.search(r"\d", UNIT_EXPONENT.sub("", stripped[head.end():])) is None


def numeric_keys() -> tuple[pd.MultiIndex, pd.MultiIndex]:
    """Return the (task index, test_idx) keys of the seed-0 test questions whose options are all numeric
    (``numeric_option``), and of the others."""
    options = records.question_context()[0]
    flags = options["option"].map(numeric_option).groupby([options["task_index"], options["test_idx"]]).all()
    numeric = flags.to_numpy(dtype=bool)
    return flags.index[numeric], flags.index[~numeric]


def mcnemar_exact(b: int, c: int) -> float:
    """Return the exact two-sided McNemar p of the discordant counts ``b`` and ``c``: 2 P(X <= min(b, c)) for
    X ~ Binomial(b + c, 1/2), at most 1 (1 without discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pooled_difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0) -> dict:
    """Return a - b pooled over the questions both have (each question counts the same; points), with the interval
    of the within-category bootstrap (``stats.bootstrap_task_means``: the resamples of ``records.paired_difference``,
    whose macro counts each category the same)."""
    scores = [records.question_scores(records.own(table)) for table in (a, b)]
    matrices = {}
    for task in sorted(set(scores[0]) & set(scores[1])):
        common = sorted(set(scores[0][task].index) & set(scores[1][task].index))
        if common:
            matrices[task] = np.stack([s[task].loc[common].to_numpy(dtype=float) for s in scores])
    if not matrices:
        return {"missing": ["questions that both arms have"]}
    sizes = {task: m.shape[1] for task, m in matrices.items()}
    total = sum(sizes.values())
    draws = stats.bootstrap_task_means(matrices, n_boot=n_boot, seed=seed)
    boot = sum(sizes[task] * (draws[task][:, 0] - draws[task][:, 1]) for task in matrices) / total
    observed = sum(100 * float((m[0] - m[1]).sum()) for m in matrices.values()) / total
    return {**stats.interval(observed, boot), "n_questions": total, "n_tasks": len(matrices)}


# ------------------------------------------------------------------------------------------------ accuracies

def bos_effects(n: rn.Numbers) -> dict:
    """Return each model's accuracy with BOS minus without (``BOS_ARMS``; the base model's is P2's numerator, so
    pre-registered), and DT minus FFT and the released masks minus FFT, both with BOS (exploratory)."""
    out: dict = {"effects": {}, "between": {}}
    for key, source in BOS_ARMS:
        basis = {"base": rn.PRE_REGISTERED, "base_t4": f"{rn.PRE_REGISTERED} (T4 copy)"}.get(key, rn.EXPLORATORY)
        out["effects"][key] = {**n.difference((source, "bos"), source), "basis": basis,
                               "gpu": results.hardware(source)}
    for key, a, b in BOS_BETWEEN:
        out["between"][key] = {**n.difference((a, "bos"), (b, "bos")), "basis": rn.EXPLORATORY}
    return out


def repeats_review(n: rn.Numbers, keys: pd.MultiIndex | None) -> dict:
    """Return each model's correct answers on the repeated test questions (``keys``: the 92 repeats), overall and per
    category (``report_numbers.REPEAT_ARMS``), and per pair of ``MCNEMAR_PAIRS`` the discordant counts (``a_only``:
    a right and b wrong; ``b_only``: the reverse), overall and per category, with the exact McNemar p."""
    out: dict = {"basis": rn.EXPLORATORY, "counts": {}, "pairs": {}}
    sources = dict(rn.REPEAT_ARMS)
    keys = keys if keys is not None else pd.MultiIndex.from_arrays([[], []])
    correct = {}
    for key, source in rn.REPEAT_ARMS:
        if gone := n.missing(source):
            out["counts"][key] = gone
            continue
        on = rn.restrict(n.choices(source), keys)
        correct[key] = on.set_index(["eval_task", "test_idx"])["correct"].astype(bool).sort_index()
        tally = on.groupby("eval_task")["correct"].agg(["sum", "size"])
        out["counts"][key] = {"source": source, "gpu": results.hardware(source), "correct": int(on["correct"].sum()),
                              "n_questions": len(on),
                              "per_task": {paths.TASKS[int(t)]: {"correct": int(row["sum"]),
                                                                 "n_questions": int(row["size"])}
                                           for t, row in tally.iterrows()}}
    for a, b in MCNEMAR_PAIRS:
        pair = f"{a}_vs_{b}"
        if a not in correct or b not in correct:
            out["pairs"][pair] = {"missing": [sources[k] for k in (a, b) if k not in correct]}
            continue
        x, y = correct[a].align(correct[b], join="inner")
        a_only, b_only = x & ~y, ~x & y
        tasks = x.index.get_level_values(0).to_numpy()
        out["pairs"][pair] = {
            "a": a, "b": b, "n_questions": len(x), "a_only": int(a_only.sum()), "b_only": int(b_only.sum()),
            "both_right": int((x & y).sum()), "both_wrong": int((~x & ~y).sum()),
            "per_task": {paths.TASKS[int(t)]: {"a_only": int(a_only[tasks == t].sum()),
                                               "b_only": int(b_only[tasks == t].sum())} for t in sorted(set(tasks))},
            "p_exact": mcnemar_exact(int(a_only.sum()), int(b_only.sum()))}
    return out


def spearman_review(n_without: rn.Numbers, predictions: dict, repeats: dict, seed: int = 0) -> dict:
    """Return Spearman's rho (``stats.spearman_test``: 100,000 permutations, ``seed``, as P3) of each trained model's
    per-category gain over the base model against the longest-option rule's per-category accuracy
    (``shortcut.longest_option_rate``): on all questions (P3's, reported), without the repeats in the gain only (the
    verdict table's), and without them in the gain and in the rule's accuracy (exploratory).
    ``rate_ranks_unchanged``: whether leaving the repeats out changes the order of the rule's accuracies."""
    rules = records.question_context()[1]
    keys = n_without.exclude
    index = pd.MultiIndex.from_arrays([rules["task_index"].astype(int), rules["test_idx"].astype(int)])
    kept = rules if keys is None else rules[~index.isin(keys)]
    rate_all, rate = shortcut.longest_option_rate(rules, "char"), shortcut.longest_option_rate(kept, "char")
    common = [task for task in rate_all if task in rate]
    out: dict = {"basis": {"all_questions": rn.REPORTED, "without_repeats": rn.EXPLORATORY},
                 "longest_rate": rate_all, "longest_rate_without_repeats": rate,
                 "rate_ranks_unchanged": bool(np.array_equal(stats.rankdata([rate_all[t] for t in common]),
                                                            stats.rankdata([rate[t] for t in common]))),
                 "models": {}}
    for key, source in TRAINED:
        gone = n_without.missing(source, BASE)
        entry = {"all_questions": predictions["P3"][key].get("spearman_gain_vs_longest_rate") or gone,
                 "gain_without_repeats": repeats["without"]["P3"][key].get("spearman_gain_vs_longest_rate") or gone}
        if gone:
            entry["gain_and_rate_without_repeats"] = gone
        else:
            gain = records.gains(records.task_accuracy(n_without.choices(source)),
                                 records.task_accuracy(n_without.choices(BASE)))
            tasks = [task for task in gain if task in rate]
            entry["gain_and_rate_without_repeats"] = {
                **stats.spearman_test([gain[t] for t in tasks], [rate[t] for t in tasks], seed=seed), "tasks": tasks,
                "gain": [gain[t] for t in tasks], "longest_rate": [rate[t] for t in tasks]}
        out["models"][key] = entry
    return out


def chance_review(n: rn.Numbers) -> dict:
    """Return the base model (plain and with BOS; A100 and T4) minus chance, paired per question: correct (1/0) minus
    the question's chance probability under the authors' rule (``chance_authors``: n_correct / n_options), macro over
    categories, with the within-category bootstrap (``records.paired_difference``)."""
    chance = records.rule_table("chance_authors", exclude=n.exclude)
    out: dict = {"basis": rn.EXPLORATORY, "rule": "chance_authors: n_correct / n_options per question", "models": {}}
    for key, spec in CHANCE_ARMS:
        if gone := n.missing(spec):
            out["models"][key] = gone
            continue
        difference = records.paired_difference(n.choices(spec), chance, n_boot=n.n_boot, seed=n.seed)
        out["models"][key] = {**rn.named(spec, CHANCE_NAME, difference), "gpu": results.hardware(rn.arm(spec)[0])}
    return out


def pmi_review(predictions: dict, repeats: dict) -> dict:
    """Return each trained model's gain over the base model under the summed PMI (P3's pre-registered scoring) and
    the per-token PMI (exploratory), on all questions and without the repeats: P3's numbers (``report_numbers.p3``),
    not recomputed."""
    out: dict = {"basis": {"pmi": rn.PRE_REGISTERED, "pmi_token": rn.EXPLORATORY, "without_repeats": rn.EXPLORATORY},
                 "models": {}}
    for key, _ in TRAINED:
        everything, without = predictions["P3"][key], repeats["without"]["P3"][key]
        out["models"][key] = {scoring: {"all": everything[f"gain_{scoring}"],
                                        "without_repeats": without[f"gain_{scoring}"]}
                              for scoring in ("pmi", "pmi_token")}
    return out


# ------------------------------------------------------------------------------------------ seeds and scorings

def both(n: rn.Numbers, n_without: rn.Numbers) -> tuple:
    """Return ``(("all", n), ("without_repeats", n_without))``: the two question sets every item below reports."""
    return tuple(zip(WHICH, (n, n_without), strict=True))


def seed_block(numbers: rn.Numbers, runs: list[str], reference: str, extra: tuple[str, ...] = ()) -> dict:
    """Return the accuracy [95% CI] of ``runs`` and ``extra`` (e.g. an exact repeat), the mean and sample standard
    deviation (n - 1) of the complete ``runs``' accuracies (``report_numbers.spread``; ``not_in_spread``: the runs
    missing or partial), and each run but ``reference`` minus ``reference``, paired by question."""
    accuracy = {run: numbers.macro(run) for run in (*runs, *extra)}
    complete = {run: accuracy[run]["macro"] for run in runs if "missing" not in accuracy[run]}
    return {"accuracy": accuracy, "spread": rn.spread(complete),
            "not_in_spread": [run for run in runs if run not in complete],
            "minus_reference": {run: numbers.difference(run, reference) for run in (*runs, *extra)
                                if run != reference}}


def seeds_review(n: rn.Numbers, n_without: rn.Numbers, runs: list[str], reference: str,
                 extra: tuple[str, ...] = ()) -> dict:
    """Return ``seed_block`` of the seed runs ``runs`` (reference first) on all questions and without the repeats
    (``n_without``: both arms of every difference without them): R1 for DT (``extra``: dt-n0d0-rep), R2 for FFT."""
    return {"basis": rn.EXPLORATORY, "runs": list(runs), "reference": reference, "extra": list(extra),
            "roles": {run: SEED_ROLES.get(run, "-") for run in (*runs, *extra)},
            **{which: seed_block(numbers, runs, reference, extra) for which, numbers in both(n, n_without)}}


def mean_difference(numbers: rn.Numbers, pairs: list[tuple]) -> dict:
    """Return the mean over ``pairs`` ((a, b) arms) of the paired difference a - b, with the interval of the
    within-category bootstrap: every arm resampled on the same questions (``records.bootstrap_arms``; the questions
    every arm has), the mean difference recomputed per resample."""
    arms = list(dict.fromkeys(spec for pair in pairs for spec in pair))
    if gone := numbers.missing(*arms):
        return gone
    boot = records.bootstrap_arms({rn.name(spec): numbers.choices(spec) for spec in arms}, n_boot=numbers.n_boot,
                                  seed=numbers.seed)
    column = {name: i for i, name in enumerate(boot["names"])}
    observed = float(np.mean([boot["observed"][rn.name(a)] - boot["observed"][rn.name(b)] for a, b in pairs]))
    draws = np.mean([boot["boot"][:, column[rn.name(a)]] - boot["boot"][:, column[rn.name(b)]] for a, b in pairs],
                    axis=0)
    return {**stats.interval(observed, draws), "pairs": [[rn.name(a), rn.name(b)] for a, b in pairs],
            "n_questions": boot["n_questions"]}


def dt_minus_fft_review(n: rn.Numbers, n_without: rn.Numbers) -> dict:
    """Return DT minus FFT (lr 3e-6) per data seed (``DATA_SEED_PAIRS``: dt-n0d0 - fft-lr3e-6-d0, dt-n0d1 - d1,
    dt-n2d2 - d2), paired by question, and the mean of the three (``mean_difference``), on all questions and without
    the repeats (R3)."""
    out: dict = {"basis": rn.EXPLORATORY, "pairs": {label: [dt, fft] for label, dt, fft in DATA_SEED_PAIRS}}
    for which, numbers in both(n, n_without):
        out[which] = {label: numbers.difference(dt, fft) for label, dt, fft in DATA_SEED_PAIRS}
        out[which]["mean"] = mean_difference(numbers, [(dt, fft) for _, dt, fft in DATA_SEED_PAIRS])
    return out


def other_masks(numbers: rn.Numbers) -> dict:
    """Return P4's transfer run read against the base model, per evaluated category c: the own mask's accuracy on c,
    the mean over the 13 other masks m != c of accuracy(m on c) (``others``; the macro of these is the off-diagonal
    mean) and the base model's accuracy on c, on the questions both runs have; macro means over the categories with
    the intervals of the within-category bootstrap (the same resample for the 14 masks and the base model, as P4):
    the other masks minus the base model and the own mask minus the other masks (P4's diagonal minus off-diagonal)."""
    if gone := numbers.missing(TRANSFER, BASE):
        return gone
    transfer, base = numbers.choices(TRANSFER), records.question_scores(records.own(numbers.choices(BASE)))
    masks, tasks = sorted(transfer["mask_task"].unique()), sorted(transfer["eval_task"].unique())
    if masks != tasks:
        return {"missing": [f"{TRANSFER} (every task's mask on every task)"]}
    matrices = {}
    for t in tasks:
        block = transfer[transfer["eval_task"] == t].pivot(index="mask_task", columns="test_idx", values="score")
        common = sorted(set(block.columns[block.notna().all()]) & set(base.get(t, pd.Series(dtype=float)).index))
        if not common:
            return {"missing": [f"questions of {paths.TASKS[int(t)]} that every mask and the base model have"]}
        others = [m for m in masks if m != t]
        matrices[t] = np.vstack([block.loc[[t], common].to_numpy(dtype=float),
                                 block.loc[others, common].to_numpy(dtype=float),
                                 base[t].loc[common].to_numpy(dtype=float)[None, :]])
    draws = stats.bootstrap_task_means(matrices, n_boot=numbers.n_boot, seed=numbers.seed)  # {task: [B, 15]} in %

    def parts(values: np.ndarray) -> dict[str, np.ndarray]:  # values [..., 15]: own, 13 other masks, base
        return {"own": values[..., 0], "others": values[..., 1:-1].mean(axis=-1), "base": values[..., -1]}

    observed = {t: parts(100 * m.mean(axis=1)) for t, m in matrices.items()}
    boot = {t: parts(d) for t, d in draws.items()}

    def macro(table: dict, key: str) -> float | np.ndarray:
        return np.mean([table[t][key] for t in tasks], axis=0)

    out = {"tasks": [paths.TASKS[int(t)] for t in tasks],
           "n_questions": int(sum(m.shape[1] for m in matrices.values())),
           "per_task": {paths.TASKS[int(t)]: {**{key: float(value) for key, value in observed[t].items()},
                                               "others_minus_base": float(observed[t]["others"] - observed[t]["base"]),
                                               "n_questions": int(matrices[t].shape[1])} for t in tasks}}
    for key in ("own", "others", "base"):
        out[key] = stats.interval(float(macro(observed, key)), macro(boot, key))
    for key, a, b in (("others_minus_base", "others", "base"), ("own_minus_others", "own", "others")):
        out[key] = stats.interval(float(macro(observed, a) - macro(observed, b)), macro(boot, a) - macro(boot, b))
    return out


def other_masks_review(n: rn.Numbers, n_without: rn.Numbers) -> dict:
    """Return ``other_masks`` on all questions and without the repeats, and the decomposition of the released masks'
    gain over the base model (e-authors:authors minus e-base:base, all questions): the part of the repeats (the gain
    minus the gain without them), the other masks minus the base model and the own mask minus the other masks (both
    without the repeats), and the residual (e-authors:authors minus the transfer run's own blocks, without the
    repeats; 0 when the two evaluations agree), so that gain = repeats + other masks + own mask + residual (R4)."""
    out: dict = {"basis": rn.EXPLORATORY, "source": TRANSFER, "base": BASE,
                 **{which: other_masks(numbers) for which, numbers in both(n, n_without)}}
    gain, gain_without, without = n.difference(AUTHORS, BASE), n_without.difference(AUTHORS, BASE), \
        out["without_repeats"]
    gone = [name for entry in (gain, gain_without, without) for name in entry.get("missing", [])]
    if gone:
        out["decomposition"] = {"missing": list(dict.fromkeys(gone))}
        return out
    parts = {"repeats": gain["estimate"] - gain_without["estimate"],
             "other_masks_minus_base": without["others_minus_base"]["estimate"],
             "own_minus_other_masks": without["own_minus_others"]["estimate"]}
    out["decomposition"] = {"gain": gain["estimate"], "gain_without_repeats": gain_without["estimate"], **parts,
                            "residual": gain["estimate"] - sum(parts.values())}
    return out


def scorings_review(n: rn.Numbers, n_without: rn.Numbers) -> dict:
    """Return the question-shuffled runs and FFT at lr 1e-5 (``SCORED_RUNS``) under the plain, option-only, summed
    PMI and per-token PMI (exploratory scoring) scorings: accuracy [95% CI] and minus the base model under the same
    scoring (paired), on all questions and without the repeats (R5)."""
    out: dict = {"basis": rn.EXPLORATORY, "base": BASE,
                 "scorings": {scoring: {"exploratory": records.SCORINGS[scoring].exploratory}
                              for scoring in RUN_SCORINGS}, "models": {}}
    for run in SCORED_RUNS:
        out["models"][run] = {scoring: {which: {"accuracy": numbers.macro((run, scoring)),
                                                "minus_base": numbers.difference((run, scoring), (BASE, scoring))}
                                        for which, numbers in both(n, n_without)}
                              for scoring in RUN_SCORINGS}
    return out


def repeat_count(ch: pd.DataFrame, keys: pd.MultiIndex) -> dict:
    """Return the correct answers of a run's own blocks on the questions in ``keys``, overall and per category."""
    on = rn.restrict(ch, keys)
    tally = on.groupby("eval_task")["correct"].agg(["sum", "size"])
    return {"correct": int(on["correct"].sum()), "n_questions": len(on),
            "per_task": {paths.TASKS[int(t)]: {"correct": int(row["sum"]), "n_questions": int(row["size"])}
                         for t, row in tally.iterrows()}}


def repeats_by_run(n: rn.Numbers, keys: pd.MultiIndex | None, dt_runs: dict) -> dict:
    """Return the correct answers on the repeated test questions (``keys``: the 92 repeats) of every record source
    whose plain records cover the 14 categories (``report_numbers.record_sources``; A100 first, then T4), overall
    and per category; the option-only scoring's where the source has those records; and for DT runs the mean final
    sparsity (``dt_runs_section``). ``partial`` names the sources with fewer categories (R6)."""
    keys = keys if keys is not None else pd.MultiIndex.from_arrays([[], []])
    sources = sorted(rn.record_sources(n.root), key=lambda source: results.hardware(source) != "A100")
    runs = dt_runs.get("runs") or {}
    out: dict = {"basis": rn.EXPLORATORY, "n_repeats": len(keys), "sources": {}, "partial": []}
    for source in sources:
        if n.choices(source) is None:
            if n.records(source) is not None:
                out["partial"].append(n.missing(source)["missing"][0])
            continue
        entry = {"gpu": results.hardware(source), "plain": repeat_count(n.choices(source), keys)}
        if (option := n.choices((source, "option_only"))) is not None:
            entry["option_only"] = repeat_count(option, keys)
        run = runs.get(source)
        if run is not None and not run["partial"]:
            entry["final_sparsity_mean"] = run["final_mean"]
        out["sources"][source] = entry
    return out


# --------------------------------------------------------------------------------------------- failure cases

def question_set(cases: pd.DataFrame, case: str) -> set[tuple[int, int]]:
    """Return the (task index, test_idx) keys of a ``records.failure_cases`` table's rows of one case."""
    chosen = cases[cases["case"] == case]
    return {(paths.task_index(task), int(i)) for task, i in zip(chosen["task"], chosen["test_idx"], strict=True)}


def overlap(a: set, b: set, universe: int) -> dict:
    """Return the sizes, intersection, union and Jaccard of two question sets, and the intersection expected if they
    were drawn independently from the same ``universe`` questions (|A| |B| / universe)."""
    both, either = len(a & b), len(a | b)
    return {"a": len(a), "b": len(b), "both": both, "either": either, "jaccard": both / either if either else None,
            "expected_both_if_independent": len(a) * len(b) / universe if universe else None, "universe": universe}


def motor_question(n: rn.Numbers) -> dict:
    """Return the 7-hp motor question (``MOTOR_QUESTION``): its options, the dataset's answer, the options the
    authors' rule counts correct, and the base model's and each trained model's pick (A100)."""
    options = records.question_context()[0]
    rows = options[options["question"].str.startswith(MOTOR_QUESTION)]
    if rows.empty:
        return {"missing": [f"a test question starting {MOTOR_QUESTION!r}"]}
    task_index, test_idx = int(rows["task_index"].iloc[0]), int(rows["test_idx"].iloc[0])
    rows = rows[(rows["task_index"] == task_index) & (rows["test_idx"] == test_idx)].sort_values("opt_idx")
    text = dict(zip(rows["opt_idx"].astype(int), rows["option"], strict=True))
    out: dict = {"task": paths.TASKS[task_index], "test_idx": test_idx,
                 "question_id": int(rows["question_id"].iloc[0]), "question": str(rows["question"].iloc[0]),
                 "options": list(text.values()), "answer": str(rows.loc[rows["is_answer"], "option"].iloc[0]),
                 "correct_options": rows.loc[rows["correct"], "option"].tolist(), "picks": {}}
    for key, source in (("base", BASE), *TRAINED):
        if gone := n.missing(source):
            out["picks"][key] = gone
            continue
        own = records.own(n.choices(source))
        pick = own[(own["eval_task"] == task_index) & (own["test_idx"] == test_idx)]
        if pick.empty:
            out["picks"][key] = {"missing": [f"{source}: no record of this question"]}
            continue
        chosen = int(pick["opt_idx"].iloc[0])
        out["picks"][key] = {"source": source, "opt_idx": chosen, "option": text[chosen],
                             "correct": bool(pick["correct"].iloc[0])}
    return out


def numeric_review(n: rn.Numbers) -> dict:
    """Return each trained model's gain over the base model on the questions whose options are all numeric
    (``NUMERIC_RULE``) and on the rest: the macro over the categories that have such questions
    (``Numbers.difference`` on the subset, as P3's subsets) and pooled over questions (``pooled_difference``), with
    the counts per subset."""
    numeric, rest = numeric_keys()
    out: dict = {"basis": rn.EXPLORATORY, "rule": NUMERIC_RULE, "subsets": {}, "models": {}}
    for which, keys in (("numeric", numeric), ("rest", rest)):
        per_task = pd.Series(keys.get_level_values(0)).value_counts()
        out["subsets"][which] = {"n_questions": len(keys), "n_tasks": len(per_task),
                                 "per_task": {paths.TASKS[int(t)]: int(per_task[t]) for t in sorted(per_task.index)}}
    for key, source in TRAINED:
        entry = {}
        for which, keys in (("numeric", numeric), ("rest", rest)):
            macro = n.difference(source, BASE, subset=keys)
            pooled = macro if "missing" in macro else pooled_difference(
                rn.restrict(n.choices(source), keys), rn.restrict(n.choices(BASE), keys), n.n_boot, n.seed)
            entry[which] = {"macro": macro, "pooled": pooled}
        out["models"][key] = entry
    return out


def failure_review(n: rn.Numbers, repeat_keys: pd.MultiIndex | None) -> dict:
    """Return the failure cases of the trained models against the base model (A100; ``records.failure_cases``: fixed
    = base wrong and model right, broken = the reverse): per pair of models the overlap of the fixed sets and of the
    broken sets, on all questions and without the repeats (``repeat_keys``; universe: the questions the base model
    gets wrong, or right); fixes and breaks per category; the share of the fixes where the model picks a longest
    option (characters) next to its rate of longest picks on all questions (pooled and macro, and a random
    choice's); the 7-hp motor question (``motor_question``); and the numeric subset (``numeric_review``)."""
    out: dict = {"basis": rn.EXPLORATORY, "counts": {}, "overlaps": {}, "per_task": {}, "longest": {},
                 "motor": motor_question(n), "numeric": numeric_review(n)}
    repeats = set() if repeat_keys is None else {(int(t), int(i)) for t, i in repeat_keys}
    cases, sets = {}, {}
    for key, source in TRAINED:
        if gone := n.missing(BASE, source):
            out["counts"][key] = gone
            continue
        cases[key] = records.failure_cases(n.choices(BASE), n.choices(source))
        sets[key] = {case: question_set(cases[key], case) for case in CASES}
        out["counts"][key] = {case: len(keys) for case, keys in sets[key].items()}
    right, wrong = set(), set()
    if not n.missing(BASE):
        base = records.own(n.choices(BASE))
        for task, test_idx, correct in zip(base["eval_task"], base["test_idx"], base["correct"], strict=True):
            (right if correct else wrong).add((int(task), int(test_idx)))
        for task, size in base.groupby("eval_task").size().items():
            name = paths.TASKS[int(task)]
            out["per_task"][name] = {"n_questions": int(size), **{
                key: {case: int(((table["task"] == name) & (table["case"] == case)).sum()) for case in CASES}
                for key, table in cases.items()}}
    for a, b in OVERLAP_PAIRS:
        pair = f"{a}_vs_{b}"
        if a not in sets or b not in sets:
            out["overlaps"][pair] = n.missing(BASE, dict(TRAINED)[a], dict(TRAINED)[b])
            continue
        out["overlaps"][pair] = {"a": a, "b": b, **{
            which: {case: overlap(sets[a][case] - drop, sets[b][case] - drop, len(universe - drop))
                    for case, universe in (("fixed", wrong), ("broken", right))}
            for which, drop in (("all", set()), ("without_repeats", repeats))}}
    for key, source in (("base", BASE), *TRAINED):
        if gone := n.missing(source):
            out["longest"][key] = gone
            continue
        choices = n.choices(source)
        table = records.with_options(records.own(choices))
        agreement = records.longest_agreement(choices, "char")
        entry = {"n_questions": len(table), "chose_longest_pooled": float(100 * table["chose_longest_char"].mean()),
                 "chose_longest_macro": agreement["macro"],
                 "random_pooled": float(100 * (table["n_longest_char"] / table["n_options"]).mean()),
                 "random_macro": agreement["expected_random_macro"]}
        if key in cases:
            fixed = cases[key][cases[key]["case"] == "fixed"]
            entry.update(fixed=len(fixed), fixed_longest=int(fixed["chose_longest_char_run"].sum()),
                         fixed_longest_share=float(100 * fixed["chose_longest_char_run"].mean()) if len(fixed)
                         else None)
        out["longest"][key] = entry
    return out


# ------------------------------------------------------------------------------------------------------ masks

def sparsity_review(dt_runs: dict, released: dict, seed: int = 0) -> dict:
    """Return the per-category final sparsity (%) of the complete DT runs among ``forensics.VARIANT_RUNS`` (A100 and
    T4; from ``dt_runs_section``'s ``final_by_task``) and of the released masks (``per_mask_percent``): mean and
    range, and Spearman's rho (permutation p) with the category's number of training questions (seed-0 split,
    ``questions.split_sizes``); and dt-n0d0 (A100 and T4) against the released masks, category by category (means,
    the categories where ours deletes more, Spearman between them)."""
    train = {task: sizes[1] for task, sizes in questions.split_sizes(questions.read_rows(), 0).items()}
    runs = dt_runs.get("runs") or {}
    out: dict = {"basis": rn.EXPLORATORY, "train_questions": train, "masks": {}, "versus_released": {}}
    finals: dict[str, dict] = {}
    for suffix in ("", "-t4"):
        for base in forensics.VARIANT_RUNS:
            run, entry = base + suffix, runs.get(base + suffix)
            if entry is None:
                continue
            if entry["partial"] or "final_by_task" not in entry:
                out["masks"][run] = {"missing": [f"{run} ({entry['n_tasks']} of {rn.N_TASKS} tasks)"]}
                continue
            finals[run] = entry["final_by_task"]
    if "missing" in released:
        out["masks"]["authors_masks"] = {"missing": released["missing"]}
    else:
        finals["authors_masks"] = released["per_mask_percent"]
    for key, per_task in finals.items():
        tasks = [task for task in paths.TASKS if task in per_task and task in train]
        values = [float(per_task[t]) for t in tasks]
        out["masks"][key] = {"n_tasks": len(tasks), "mean": float(np.mean(values)), "min": min(values),
                             "max": max(values), "per_task": dict(zip(tasks, values, strict=True)),
                             "spearman_vs_train": stats.spearman_test(values, [train[t] for t in tasks], seed=seed)}
    for run in (DT, results.on_hardware(DT, "T4")):
        gone = [name for name, key in ((run, run), ("the released masks", "authors_masks")) if key not in finals]
        if gone:
            out["versus_released"][run] = {"missing": gone}
            continue
        ours, theirs = finals[run], finals["authors_masks"]
        tasks = [task for task in paths.TASKS if task in ours and task in theirs]
        a, b = [float(ours[t]) for t in tasks], [float(theirs[t]) for t in tasks]
        out["versus_released"][run] = {
            "n_tasks": len(tasks), "mean": float(np.mean(a)), "released_mean": float(np.mean(b)),
            "n_larger": sum(x > y for x, y in zip(a, b, strict=True)),
            "smaller_tasks": [t for t, x, y in zip(tasks, a, b, strict=True) if x <= y],
            "spearman": stats.spearman_test(a, b, seed=seed)}
    return out


def share_summary(part: dict, whole: dict) -> dict:
    """Return part / whole (%) per task (task order), its range and mean over the tasks, and the pooled share."""
    tasks = [task for task in paths.TASKS if task in part and whole.get(task)]
    if not tasks:
        return {"missing": ["tasks with a Wanda set"]}
    shares = {task: 100 * part[task] / whole[task] for task in tasks}
    values = list(shares.values())
    return {"n_tasks": len(tasks), "per_task": shares, "min": min(values), "max": max(values),
            "mean": float(np.mean(values)), "pooled": 100 * sum(part[t] for t in tasks) / sum(whole[t] for t in tasks)}


def wanda_review(null: dict | None, dt_runs: dict) -> dict:
    """Return the share of each category's Wanda set deleted at the end (range and mean over categories, pooled): by
    the released mask of the category inside the null run's (dt-n0d0's) Wanda set of it, as ``analysis.forensics``
    wrote it in the shared-start null (``scaled``: ``released_inside_wanda`` / ``wanda_size``), and by our final
    masks inside their own Wanda sets (``dt_runs_section``'s ``wanda_by_task``: |W and F| / |W|). ``same_wanda_sets``
    checks that the null's Wanda-set sizes are dt-n0d0's."""
    out: dict = {"basis": rn.EXPLORATORY, "sets": {}}
    scaled = None if null is None else null.get("scaled")
    if scaled is None:
        out["sets"]["authors_masks"] = {"missing": [(null or {}).get("scaled_missing") or (
            "the shared-start null scaled to the released masks (analysis.forensics)")]}
    else:
        out["sets"]["authors_masks"] = {"wanda_sets_of": null["run"], **share_summary(
            scaled["released_inside_wanda"], scaled["wanda_size"])}
    runs = dt_runs.get("runs") or {}
    for run in (DT, results.on_hardware(DT, "T4")):
        by_task = (runs.get(run) or {}).get("wanda_by_task")
        if not by_task:
            out["sets"][run] = {"missing": [f"{run} (masks, masks_init and masks_wanda)"]}
            continue
        out["sets"][run] = {"wanda_sets_of": run, **share_summary(
            {task: v["wanda_kept"] for task, v in by_task.items()}, {task: v["wanda"] for task, v in by_task.items()})}
    dt_sets = (runs.get(DT) or {}).get("wanda_by_task")
    if scaled is not None and dt_sets and null["run"] == DT:
        out["same_wanda_sets"] = all(int(scaled["wanda_size"][t]) == dt_sets[t]["wanda"]
                                     for t in scaled["wanda_size"] if t in dt_sets)
    return out


def ranges_review(dt_runs: dict, verdict_rows: list[dict]) -> dict:
    """Return, per DT run with a sparsity range (``report_numbers.sparsity_ranges``: P5's pre-registered ranges, and
    for dt-n0d0 the released masks' range, a check), how many categories' final sparsity lie below, in and above
    each range (P5 predicts the mean; the per-category counts are exploratory), with the verdict on the mean (P5's
    verdict row). Runs not pulled, or partial, are missing."""
    verdict_of = {row["claim"].split(":")[0]: row["verdict"] for row in verdict_rows
                  if row["prediction"] == "P5" and "final sparsity" in row["claim"]}
    runs = dt_runs.get("runs") or {}
    out: dict = {"basis": rn.EXPLORATORY, "runs": {}}
    for gpu in rn.GPUS:
        for base in rn.SPARSITY_RUNS:
            run = results.on_hardware(base, gpu)
            ranges = rn.sparsity_ranges(run)
            entry = runs.get(run)
            if not ranges:
                continue
            if entry is None or entry["partial"]:
                out["runs"][run] = {"missing": [run if entry is None
                                                else f"{run} ({entry['n_tasks']} of {rn.N_TASKS} tasks)"]}
                continue
            finals = entry["final_by_task"]
            counts = {}
            for hypothesis, (low, high) in ranges.items():
                below = [task for task, value in finals.items() if low is not None and value < low]
                above = [task for task, value in finals.items() if high is not None and value > high]
                counts[hypothesis] = {
                    "range": [low, high], "below": len(below), "inside": len(finals) - len(below) - len(above),
                    "above": len(above), "below_tasks": below, "above_tasks": above,
                    "basis": rn.SPARSITY_CHECK if hypothesis == rn.RELEASED_RANGE_NAME else rn.PRE_REGISTERED}
            out["runs"][run] = {"n_tasks": len(finals), "final_mean": entry["final_mean"],
                                "final_min": entry["final_min"], "final_max": entry["final_max"], "ranges": counts,
                                "mean_verdict": verdict_of.get(run)}
    return out


def review_section(report: dict, n: rn.Numbers, n_without: rn.Numbers, null: dict | None, seed: int = 0) -> dict:
    """Return every number of this module (see the module docstring) from ``report_numbers.collect``'s ``report``
    (predictions, repeats, released masks, DT runs, verdicts), its ``Numbers`` on all questions (``n``) and without
    the repeats (``n_without``, whose ``exclude`` are the repeats' keys), and the shared-start null."""
    return {"basis": rn.EXPLORATORY,
            "bos_effects": bos_effects(n),
            "repeats": repeats_review(n, n_without.exclude),
            "spearman": spearman_review(n_without, report["predictions"], report["repeats"], seed),
            "minus_chance": chance_review(n),
            "pmi": pmi_review(report["predictions"], report["repeats"]),
            "failures": failure_review(n, n_without.exclude),
            "sparsity": sparsity_review(report["dt_runs"], report["released_masks"], seed),
            "wanda": wanda_review(null, report["dt_runs"]),
            "ranges": ranges_review(report["dt_runs"], report["verdicts"]),
            "dt_seeds": seeds_review(n, n_without, rn.DT_SEEDS, DT, (DT_REPEAT,)),
            "fft_seeds": seeds_review(n, n_without, rn.FFT_SEEDS, FFT),
            "dt_minus_fft_by_data_seed": dt_minus_fft_review(n, n_without),
            "other_masks": other_masks_review(n, n_without),
            "scorings": scorings_review(n, n_without),
            "repeats_by_run": repeats_by_run(n, n_without.exclude, report["dt_runs"])}


# --------------------------------------------------------------------------------------------------- Markdown

def cell(text) -> str:
    """Return text for a Markdown table cell (no pipes, no line breaks)."""
    return " ".join(str(text).replace("|", "/").split())


def p_text(p) -> str:
    """Format a p-value: three decimals, or two significant digits below 0.001."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def p_bound(n_perm: int) -> str:
    """Return an upper bound of a permutation p when none of ``n_perm`` permutations was as extreme: the power of ten
    at or above 3 / n_perm (the rule of three: the true p's one-sided 95% upper bound), e.g. ``1e-4`` for 100,000."""
    exponent = min(0, math.ceil(math.log10(3 / n_perm)))
    return "1" if exponent == 0 else f"1e{exponent}"


def rho_text(entry: dict | None) -> str:
    """Return 'rho (p = ...)' of a ``stats.spearman_test`` entry, or what it is missing. A p at the permutation
    test's floor, 1 / (permutations + 1) (no permutation as extreme), reads as an upper bound (``p_bound``)."""
    if not entry:
        return "missing"
    if "missing" in entry:
        return "missing: " + ", ".join(entry["missing"])
    p, n_perm, rho = entry["p_perm"], entry.get("n_perm") or 0, rn.fmt(entry["rho"], signed=True)
    if n_perm > 0 and p * (n_perm + 1) < 1.5:
        return f"{rho} (p < {p_bound(n_perm)}; 0 of {n_perm:,} permutations as extreme)"
    return f"{rho} (p = {p_text(p)})"


def missing_text(entry: dict) -> str:
    """Return 'missing: ...' of an entry without a value."""
    return "missing: " + ", ".join(entry["missing"])


def bos_lines(bos: dict) -> list[str]:
    """Return the BOS tables: each model with BOS minus without, and the trained models compared with BOS."""
    lines = ["### BOS: each model with minus without", "",
             ("Accuracy with the BOS token minus without it, paired by question (macro, 95% CI). The base model's "
              "row is P2's numerator (pre-registered); the others are exploratory."), ""]
    rows = [[label(key), e.get("gpu", "-"), "-" if "missing" in e else rn.fmt(e["b_macro"]),
             "-" if "missing" in e else rn.fmt(e["a_macro"]), rn.ci(e, signed=True), e["basis"]]
            for key, e in bos["effects"].items()]
    lines += rn.table(["model", "GPU", "without BOS", "with BOS", "with minus without [95% CI]", "basis"], rows)
    rows = [[label(key), "-" if "missing" in e else rn.fmt(e["a_macro"]),
             "-" if "missing" in e else rn.fmt(e["b_macro"]), rn.ci(e, signed=True), e["basis"]]
            for key, e in bos["between"].items()]
    lines += rn.table(["both with BOS (A100)", "first", "second", "first minus second [95% CI]", "basis"], rows)
    return lines


def repeat_lines(rep: dict) -> list[str]:
    """Return the repeated-question tables: correct answers per model, and the McNemar tests per pair."""
    lines = ["### The 92 repeated test questions: correct answers and McNemar tests", "",
             ("Correct answers on the test questions that repeat a training question with the same answer (see "
              "'Repeated test questions'). Pairs: the questions only the first model gets right and only the second "
              "gets right (the discordant pairs), overall and per category, and the exact two-sided McNemar p: "
              "2 P(X <= min) for X ~ Binomial(discordant pairs, 1/2), at most 1. Exploratory."), ""]
    tasks = [task for task in paths.TASKS if any(task in (v.get("per_task") or {}) for v in rep["counts"].values())]
    rows = []
    for key, v in rep["counts"].items():
        if "missing" in v:
            rows.append([label(key), missing_text(v), *["-"] * len(tasks)])
            continue
        rows.append([label(key), f"{v['correct']} of {v['n_questions']}",
                     *[f"{v['per_task'][t]['correct']} of {v['per_task'][t]['n_questions']}" if t in v["per_task"]
                       else "-" for t in tasks]])
    lines += rn.table(["model", "correct on the repeats", *tasks], rows)
    rows = []
    for pair, v in rep["pairs"].items():
        if "missing" in v:
            rows.append([pair.replace("_vs_", " vs "), missing_text(v), "-", "-", "-", "-"])
            continue
        per_task = "; ".join(f"{task} {c['a_only']} / {c['b_only']}" for task, c in v["per_task"].items())
        rows.append([f"{label(v['a'])} vs {label(v['b'])}", v["n_questions"], v["a_only"], v["b_only"], per_task,
                     p_text(v["p_exact"])])
    lines += rn.table(["first vs second", "questions", "only the first right", "only the second right",
                       "per category (first / second)", "exact McNemar p"], rows)
    return lines


def spearman_lines(sp: dict) -> list[str]:
    """Return the Spearman table: the gain against the longest-option rule, with and without the repeats."""
    unchanged = "unchanged" if sp["rate_ranks_unchanged"] else "changed"
    lines = ["### Spearman: per-category gain vs the longest-option rule's accuracy", "",
             ("Spearman's rho over the 14 categories with its permutation p (100,000 permutations, as P3). All "
              "questions: P3 (reported, no threshold). Without the repeats: the gain without the 92 repeats against "
              "the rule's accuracy on all questions (the verdict table's), and against the rule's accuracy without "
              f"the repeats too (exploratory). Leaving the repeats out, the order of the rule's per-category accuracy "
              f"is {unchanged}."), ""]
    rows = [[label(key), rho_text(e["all_questions"]), rho_text(e["gain_without_repeats"]),
             rho_text(e["gain_and_rate_without_repeats"])] for key, e in sp["models"].items()]
    lines += rn.table(["model", "all questions (P3)", "without the repeats: gain only",
                       "without the repeats: gain and rule"], rows)
    return lines


def chance_lines(ch: dict) -> list[str]:
    """Return the base model minus chance table."""
    lines = ["### The base model minus chance", "",
             ("Per question: correct (1/0) minus the question's chance probability under the authors' rule "
              "(n_correct / n_options: every option equal to the answer text counts), averaged per category, then "
              "over categories; 95% CI from the same within-category bootstrap. Exploratory."), ""]
    rows = [[label(key), e.get("gpu", "-"), "-" if "missing" in e else rn.fmt(e["a_macro"]),
             "-" if "missing" in e else rn.fmt(e["b_macro"]), rn.ci(e, signed=True)]
            for key, e in ch["models"].items()]
    lines += rn.table(["model", "GPU", "accuracy", CHANCE_NAME, "minus chance [95% CI]"], rows)
    return lines


def pmi_lines(pm: dict) -> list[str]:
    """Return the PMI gains with and without the repeats."""
    lines = ["### PMI gains over the base model, with and without the repeats", "",
             ("P3's gains (macro, 95% CI) under the summed PMI (pre-registered) and the per-token PMI (exploratory), "
              "on all questions and without the 92 repeats (exploratory); the same numbers as in the P3 tables."), ""]
    rows = [[label(key), *[rn.ci(e[scoring][which], signed=True) for scoring in ("pmi", "pmi_token")
                           for which in ("all", "without_repeats")]] for key, e in pm["models"].items()]
    lines += rn.table(["model", "summed PMI: all questions", "summed PMI: without the repeats",
                       "per-token PMI: all questions", "per-token PMI: without the repeats"], rows)
    return lines


def spread_text(block: dict, which: str) -> str:
    """Return the mean and sample sd of a ``seed_block`` (and the runs left out), on one question set."""
    where = "all questions" if which == "all" else "without the repeats"
    spread = block["spread"]
    if "missing" in spread:
        return f"{where}: missing (no complete seed run)"
    left = f"; not run or partial: {', '.join(block['not_in_spread'])}" if block["not_in_spread"] else ""
    return f"{where}: mean {rn.fmt(spread['mean'])}, sd {rn.fmt(spread['sd'])} (n = {spread['n']}{left})"


def seed_lines(rv: dict) -> list[str]:
    """Return the seed runs of DT and FFT: accuracy, minus the reference run, mean and sd (R1, R2)."""
    lines = ["### Seed runs: accuracy, spread and differences to the reference run", "",
             ("Each seed run's accuracy (macro, 95% CI) and its difference to the reference run (dt-n0d0 for DT, "
              "fft-lr3e-6-d0 for FFT), paired by question, on all questions and without the 92 repeats (both runs "
              "without them); the mean and sample standard deviation (n - 1) of the seed runs' accuracies, the "
              "exact repeat dt-n0d0-rep left out of them. Exploratory."), ""]
    rows, spreads = [], []
    for key, label in (("dt_seeds", "DT"), ("fft_seeds", "FFT (lr 3e-6)")):
        group = rv[key]
        for run in (*group["runs"], *group["extra"]):
            cells = []
            for which in WHICH:
                difference = group[which]["minus_reference"].get(run)
                cells += [rn.ci(group[which]["accuracy"][run]),
                          "reference" if difference is None else rn.ci(difference, signed=True)]
            rows.append([run, group["roles"][run], *cells])
        spreads.append(f"- {label} seed runs ({', '.join(group['runs'])}): "
                       + "; ".join(spread_text(group[which], which) for which in WHICH))
    lines += rn.table(["run", "seeds", "accuracy [95% CI]", "minus the reference [95% CI]",
                       "without the repeats: accuracy", "without the repeats: minus the reference"], rows)
    return [*lines, *spreads, ""]


def dt_minus_fft_lines(df: dict) -> list[str]:
    """Return DT minus FFT per data seed and the mean of the three (R3)."""
    lines = ["### DT minus FFT (lr 3e-6) per data seed", "",
             ("Each DT run minus the FFT run trained on the same data order (dt-n0d0 - fft-lr3e-6-d0, dt-n0d1 - "
              "fft-lr3e-6-d1, dt-n2d2 - fft-lr3e-6-d2), paired by question, and the mean of the three differences "
              "with the interval of the same bootstrap (the six runs resampled together); on all questions and "
              "without the 92 repeats (both runs without them). Exploratory."), ""]
    rows = [[label, *pair, *[rn.ci(df[which][label], signed=True) for which in WHICH]]
            for label, pair in df["pairs"].items()]
    rows.append(["mean of the three", "-", "-", *[rn.ci(df[which]["mean"], signed=True) for which in WHICH]])
    lines += rn.table(["data seed", "DT run", "FFT run", "DT minus FFT [95% CI]", "without the repeats [95% CI]"],
                      rows)
    return lines


def noise_free(value: float) -> float:
    """Return 0.0 for a number that is 0 up to floating-point noise (e.g. a mean of 13 accuracies minus an equal
    accuracy), so that it does not print as -0.00; any other number unchanged."""
    return 0.0 if abs(value) < 1e-9 else value


def other_masks_lines(om: dict) -> list[str]:
    """Return P4's other masks against the base model and the decomposition of the released masks' gain (R4)."""
    lines = ["### P4's other masks against the base model", "",
             ("From the transfer run (every released mask on every category): on each category, the mean accuracy of "
              "the 13 other categories' masks (their macro is P4's off-diagonal mean) and the own mask's, against "
              "the base model on the same questions; macro over the 14 categories, 95% CIs from the "
              "within-category bootstrap (the same resample for every mask and the base model). Exploratory."), ""]
    rows = []
    for which, text in (("all", "all questions"), ("without_repeats", "without the repeats")):
        e = om[which]
        if "missing" in e:
            rows.append([text, missing_text(e), "-", "-", "-", "-"])
            continue
        rows.append([text, rn.ci(e["others"]), rn.ci(e["base"]), rn.ci(e["others_minus_base"], signed=True),
                     rn.ci(e["own"]), rn.ci(e["own_minus_others"], signed=True)])
    lines += rn.table(["questions", "other masks (off-diagonal mean) [95% CI]", "base model [95% CI]",
                       "other masks minus base [95% CI]", "own mask [95% CI]",
                       "own minus other masks (P4) [95% CI]"], rows)
    for which, text in (("all", "all questions"), ("without_repeats", "without the repeats")):
        if "missing" not in om[which]:
            lines += [f"Other masks minus base per category ({text}): " + ", ".join(
                f"{task} {rn.fmt(noise_free(v['others_minus_base']), signed=True)}"
                for task, v in om[which]["per_task"].items())
                + ".", ""]
    d = om["decomposition"]
    if "missing" in d:
        return [*lines, f"Decomposition of the released masks' gain over the base model: {missing_text(d)}", ""]
    part = {key: rn.fmt(noise_free(d[key]), 3, signed=key != "gain") for key in d}  # three decimals: they add up
    return [*lines, (f"Decomposition of the released masks' gain over the base model (e-authors:authors minus "
                     f"e-base:base, all questions): {part['gain']} = {part['repeats']} (the 92 repeats: the gain "
                     f"minus the gain without them, {rn.fmt(d['gain_without_repeats'], 3)}) "
                     f"{part['other_masks_minus_base']} (any category's mask: the other masks minus the base model) "
                     f"{part['own_minus_other_masks']} (the category's own mask: own minus the other masks) "
                     f"{part['residual']} (residual: e-authors:authors minus the transfer run's own blocks); the "
                     "last three without the repeats. Three decimals, so that the parts add up (rounded to two, "
                     "they can miss the gain by 0.01)."), ""]


SCORING_NAMES = {"plain": "plain (the paper's)", "option_only": "option-only", "pmi": "summed PMI",
                 "pmi_token": "per-token PMI (exploratory scoring)"}


def scorings_lines(sc: dict) -> list[str]:
    """Return the question-shuffled runs and FFT at lr 1e-5 under the other scorings (R5)."""
    lines = ["### Question-shuffled training and FFT at lr 1e-5 under other scorings", "",
             ("Each run's accuracy (macro, 95% CI) under the plain, option-only (the options scored without the "
              "question), summed PMI and per-token PMI scorings, and minus the base model under the same scoring, "
              "paired by question; on all questions and without the 92 repeats (both runs without them). "
              "Exploratory."), ""]
    rows = [[run, SCORING_NAMES.get(scoring, scoring),
             *[rn.ci(e[which][key], signed=key == "minus_base") for which in WHICH
               for key in ("accuracy", "minus_base")]]
            for run, per_scoring in sc["models"].items() for scoring, e in per_scoring.items()]
    lines += rn.table(["run", "scoring", "accuracy [95% CI]", "minus base, same scoring [95% CI]",
                       "without the repeats: accuracy", "without the repeats: minus base"], rows)
    return lines


def repeats_by_run_lines(rb: dict) -> list[str]:
    """Return the correct answers on the 92 repeats of every complete record source (R6)."""
    lines = ["### Correct answers on the 92 repeats, every run", "",
             ("Correct answers on the test questions that repeat a training question with the same answer, for every "
              "record source whose plain records cover the 14 categories (A100, then T4), per category; under the "
              "option-only scoring where the source has those records; and each DT run's mean final sparsity (% of "
              "the gate_proj weights). Exploratory."), ""]
    tasks = [task for task in paths.TASKS if any(task in v["plain"]["per_task"] for v in rb["sources"].values())]

    def count(c: dict) -> str:
        split = " / ".join(str(c["per_task"][t]["correct"]) if t in c["per_task"] else "-" for t in tasks)
        return f"{c['correct']} of {c['n_questions']} ({split})"

    rows = [[source, v["gpu"], count(v["plain"]), count(v["option_only"]) if "option_only" in v else "-",
             rn.fmt(v["final_sparsity_mean"], 3) if "final_sparsity_mean" in v else "-"]
            for source, v in rb["sources"].items()]
    split = " / ".join(tasks)
    lines += rn.table(["record source", "GPU", f"correct ({split})", f"option-only: correct ({split})",
                       "DT final sparsity % (mean)"], rows) if rows else ["no complete record source pulled", ""]
    if rb["partial"]:
        lines += ["Not counted (partial): " + ", ".join(rb["partial"]) + ".", ""]
    return lines


def failure_lines(fl: dict) -> list[str]:
    """Return the failure-case tables: overlaps, per category, longest picks, the 7-hp motor question, numeric
    options."""
    lines = ["### Failure cases: overlaps, categories, longest picks, examples (A100)", "",
             ("Fixed: the base model wrong and the model right; broken: the reverse (as in `failures_*.csv`). "
              "Overlaps between two models' sets: both = in both; Jaccard = both / either; 'if independent' = the "
              "overlap expected if the two sets were drawn independently from the same questions (those the base "
              "model gets wrong for fixed, right for broken). Exploratory."), ""]
    rows = []
    for pair, v in fl["overlaps"].items():
        if "missing" in v:
            rows.append([pair.replace("_vs_", " vs "), "-", "-", missing_text(v), *["-"] * 5])
            continue
        for which, text in (("all", "all"), ("without_repeats", "without the repeats")):
            for case in CASES:
                o = v[which][case]
                rows.append([f"{label(v['a'])} vs {label(v['b'])}", case, text, o["a"], o["b"], o["both"],
                             rn.fmt(o["jaccard"], 3), rn.fmt(o["expected_both_if_independent"], 1), o["universe"]])
    lines += rn.table(["first vs second", "set", "questions", "first", "second", "both", "Jaccard",
                       "both if independent", "base wrong (fixed) or right (broken)"], rows)
    keys = [key for key, _ in TRAINED]
    rows = [[task, v["n_questions"], *[f"{v[key]['fixed']} / {v[key]['broken']}" if key in v else "-"
                                       for key in keys]] for task, v in fl["per_task"].items()]
    if rows:
        totals = [f"{fl['counts'][key]['fixed']} / {fl['counts'][key]['broken']}"
                  if "missing" not in fl["counts"].get(key, {"missing": []}) else "-" for key in keys]
        rows.append(["all", sum(v["n_questions"] for v in fl["per_task"].values()), *totals])
        lines += rn.table(["category", "test questions", *[f"{label(key)}: fixed / broken" for key in keys]], rows)
    else:
        lines += ["Fixes and breaks per category: missing (the base model's records)", ""]
    rows = []
    for key, v in fl["longest"].items():
        if "missing" in v:
            rows.append([label(key), missing_text(v), "-", "-", "-", "-"])
            continue
        fixes = "-" if "fixed" not in v else (f"{v['fixed_longest']} of {v['fixed']} "
                                             f"({rn.fmt(v['fixed_longest_share'], 1)}%)")
        rows.append([label(key), fixes, rn.fmt(v["chose_longest_pooled"], 1), rn.fmt(v["chose_longest_macro"], 1),
                     rn.fmt(v["random_pooled"], 1), rn.fmt(v["random_macro"], 1)])
    lines += [("Longest picks (characters): the fixes where the model picks a longest option, next to how often it "
               "picks one on all questions (pooled over questions and macro over categories) and a uniform random "
               "choice's rate."), ""]
    lines += rn.table(["model", "fixes picking a longest option", "all questions: picks a longest, pooled %",
                       "macro %", "random choice: pooled %", "macro %"], rows)
    lines += motor_lines(fl["motor"])
    lines += numeric_lines(fl["numeric"])
    return lines


def motor_lines(motor: dict) -> list[str]:
    """Return the 7-hp motor question and each model's pick."""
    if "missing" in motor:
        return [f"The 7-hp motor question: {missing_text(motor)}", ""]
    lines = [(f"The 7-hp motor question ({motor['task']}, test_idx {motor['test_idx']}, question_id "
              f"{motor['question_id']}): \"{cell(motor['question'])}\" Options: {', '.join(motor['options'])}. "
              f"Answer: {motor['answer']} (counted correct by the authors' rule: "
              f"{', '.join(motor['correct_options'])})."), ""]
    rows = [[label(key), missing_text(v) if "missing" in v else cell(v["option"]),
             "-" if "missing" in v else rn.fmt(v["correct"])] for key, v in motor["picks"].items()]
    lines += rn.table(["model", "pick", "correct"], rows)
    return lines


def numeric_lines(num: dict) -> list[str]:
    """Return the gain on the questions with all-numeric options and on the rest."""
    subsets = num["subsets"]
    lines = [(f"Numeric options (exploratory): {num['rule']}. Numeric questions: {subsets['numeric']['n_questions']} "
              f"in {subsets['numeric']['n_tasks']} categories ("
              + ", ".join(f"{task} {count}" for task, count in subsets["numeric"]["per_task"].items())
              + f"); the rest: {subsets['rest']['n_questions']} in {subsets['rest']['n_tasks']} categories. Gain over "
              "the base model: macro over the categories with such questions (each category counts the same, as "
              "P3's subsets) and pooled over questions (each question counts the same), 95% CIs from the "
              "within-category bootstrap."), ""]
    rows = []
    for key, v in num["models"].items():
        for which in ("numeric", "rest"):
            macro, pooled = v[which]["macro"], v[which]["pooled"]
            size = subsets[which]
            rows.append([label(key), "all options numeric" if which == "numeric" else "the rest",
                         f"{size['n_questions']} ({size['n_tasks']})", rn.ci(macro, signed=True),
                         rn.ci(pooled, signed=True)])
    lines += rn.table(["model", "questions", "count (categories)", "gain, macro [95% CI]", "gain, pooled [95% CI]"],
                      rows)
    return lines


def sparsity_lines(sp: dict) -> list[str]:
    """Return the per-category final sparsity tables."""
    lines = ["### Per-category final sparsity", "",
             ("Final sparsity (% of the gate_proj weights) per category: the complete DT runs (initialisation "
              "variants, A100 and T4) and the released masks. Spearman's rho (permutation p, 100,000 permutations) "
              "with the category's number of training questions (seed-0 split). Exploratory."), ""]
    rows = []
    for key, v in sp["masks"].items():
        if "missing" in v:
            rows.append([label(key), missing_text(v), "-", "-"])
            continue
        rows.append([label(key), v["n_tasks"], f"{rn.fmt(v['mean'], 3)} [{rn.fmt(v['min'], 3)}-{rn.fmt(v['max'], 3)}]",
                     rho_text(v["spearman_vs_train"])])
    lines += rn.table(["masks", "categories", "final % mean [range]", "Spearman with training questions"], rows)
    rows = []
    for run, v in sp["versus_released"].items():
        if "missing" in v:
            rows.append([run, missing_text(v), "-", "-", "-"])
            continue
        smaller = f" (not: {', '.join(v['smaller_tasks'])})" if v["smaller_tasks"] else ""
        rows.append([run, rn.fmt(v["mean"], 3), rn.fmt(v["released_mean"], 3),
                     f"{v['n_larger']} of {v['n_tasks']}{smaller}", rho_text(v["spearman"])])
    lines += rn.table(["run", "final % mean", "released masks' mean %", "categories where the run deletes more",
                       "Spearman with the released masks"], rows)
    present = [key for key, v in sp["masks"].items() if "missing" not in v]
    if present:
        rows = [[task, sp["train_questions"].get(task, "-"),
                 *[rn.fmt(sp["masks"][key]["per_task"].get(task), 3) for key in present]] for task in paths.TASKS]
        lines += rn.table(["category", "training questions", *[label(key) for key in present]], rows)
    return lines


def wanda_lines(wd: dict) -> list[str]:
    """Return the shares of the Wanda sets deleted at the end."""
    lines = ["### The Wanda sets deleted at the end", "",
             ("Share of each category's Wanda set deleted by a final mask: the released mask of the category inside "
              "our Wanda set of it (the authors' are not released; counts from the shared-start null that "
              "analysis.forensics wrote), and our final masks inside their own Wanda sets. Range and mean over the "
              "categories, and pooled over them. Exploratory."), ""]
    rows = []
    for key, v in wd["sets"].items():
        if "missing" in v:
            rows.append([label(key), "-", missing_text(v), "-", "-", "-", "-"])
            continue
        rows.append([label(key), v["wanda_sets_of"], v["n_tasks"], rn.fmt(v["min"], 2), rn.fmt(v["max"], 2),
                     rn.fmt(v["mean"], 2), rn.fmt(v["pooled"], 2)])
    lines += rn.table(["masks", "Wanda sets of", "categories", "min %", "max %", "mean %", "pooled %"], rows)
    if "same_wanda_sets" in wd:
        lines += [f"The null's Wanda-set sizes equal dt-n0d0's: {rn.fmt(wd['same_wanda_sets'])}.", ""]
    return lines


def count_text(count: int, tasks: list[str], n_tasks: int) -> str:
    """Return a count of categories, naming them unless there are none or all."""
    return f"{count} ({', '.join(tasks)})" if 0 < count < n_tasks else str(count)


def ranges_lines(rg: dict) -> list[str]:
    """Return the per-category counts against P5's sparsity ranges."""
    lines = ["### Per-category final sparsity against P5's ranges", "",
             ("P5 predicts the mean final sparsity (pre-registered ranges; dt-n0d0: the released masks' range, a "
              "check). The counts of categories below, in and above each range are exploratory; the last column is "
              "the verdict on the mean (P5's row)."), ""]
    rows, absent = [], []
    for run, v in rg["runs"].items():
        if "missing" in v:
            absent.append(", ".join(v["missing"]))
            continue
        for hypothesis, c in v["ranges"].items():
            rows.append([run, v["n_tasks"],
                         f"{rn.fmt(v['final_mean'], 3)} [{rn.fmt(v['final_min'], 3)}-{rn.fmt(v['final_max'], 3)}]",
                         hypothesis, c["basis"], rn.fmt_range(c["range"]),
                         count_text(c["below"], c["below_tasks"], v["n_tasks"]), c["inside"],
                         count_text(c["above"], c["above_tasks"], v["n_tasks"]), v["mean_verdict"] or "-"])
    lines += rn.table(["run", "categories", "final % mean [range]", "range", "range basis", "range %", "below", "in",
                       "above", "verdict on the mean"], rows) if rows else ["no DT run with a range pulled", ""]
    if absent:
        lines += ["Not run or partial: " + "; ".join(absent) + ".", ""]
    return lines


def review_lines(rv: dict) -> list[str]:
    """Return the Markdown section of ``review_section``'s numbers."""
    lines = ["## Numbers added in review (exploratory unless a basis says otherwise)", "",
             ("Numbers reviewers of the report asked for (analysis/review.py), not pre-registered unless marked. "
              "A100 runs unless a row names a T4 run. Differences are paired by question, with 95% CIs from the "
              "bootstrap of questions within categories (as above)."), ""]
    lines += bos_lines(rv["bos_effects"])
    lines += repeat_lines(rv["repeats"])
    lines += spearman_lines(rv["spearman"])
    lines += chance_lines(rv["minus_chance"])
    lines += pmi_lines(rv["pmi"])
    lines += failure_lines(rv["failures"])
    lines += sparsity_lines(rv["sparsity"])
    lines += wanda_lines(rv["wanda"])
    lines += ranges_lines(rv["ranges"])
    lines += seed_lines(rv)
    lines += dt_minus_fft_lines(rv["dt_minus_fft_by_data_seed"])
    lines += other_masks_lines(rv["other_masks"])
    lines += scorings_lines(rv["scorings"])
    lines += repeats_by_run_lines(rv["repeats_by_run"])
    return lines
