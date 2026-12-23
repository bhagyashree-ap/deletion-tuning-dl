"""Accuracies and comparisons from evaluation records (docs/DESIGN.md section 4), on top of ``dmask.records``.

Every choice of an option is the authors' rule as ``dmask.records`` implements it (``chosen_rows``: per question, the
first option in data order with the strictly lowest score), and every headline accuracy is
``dmask.records.accuracy`` / ``pmi_accuracy`` (asserted equal to the per-question tables built here). Scorings
(``SCORINGS``; lower scores win):

- ``plain`` (the paper's), ``bos``: the option's mean answer-token loss given the question (without / with BOS);
- ``option_only``, ``bos_option_only``: the loss of the option alone after the delimiter (records ``null`` /
  ``bos_null``): a question-independent answer prior;
- ``pmi``, ``bos_pmi`` (pre-registered, P3): ``loss * n_tok - loss_null * n_tok_null`` = -(log P(option | question)
  - log P(option)), summed over the option's tokens;
- exploratory, added after the first GPU results: ``plain_sum`` (``loss * n_tok``, the summed answer-token loss
  given the question) and ``pmi_token``, ``bos_pmi_token`` (per-token PMI, ``loss - loss_null``: the mean loss with
  the question minus the mean loss without it, same variant family). The plain and null records count the same
  answer tokens (asserted), so summed PMI = n_tok x per-token PMI: the summed form compares like with like within
  PMI, but next to the mean-scored ``plain`` it also drops the length normalisation, and since most options have
  ``loss < loss_null`` it favours long options. ``plain`` vs ``pmi_token`` (and ``plain_sum`` vs ``pmi``) separate
  the question-independent prior from the normalisation.

On top of these: accuracy on question subsets defined by the answer's length (``shortcut``: the answer strictly
shorter than the longest option, tied for longest, unique longest; in characters and tokens); how often the chosen
option is a longest option; the per-category gain over a baseline and its Spearman correlation with the
longest-option rule's accuracy; question-level paired bootstrap of macro differences (``stats``); the transfer-matrix
summary of ``--pairs all`` records; and failure cases with their text.

Question subsets can be left out (``--exclude``, ``EXCLUDE``): ``repeats`` drops the 92 test questions that repeat a
training question of the same category with the same answer (``questions.REPEAT_SUBSETS``); every statistic is then
computed on the remaining questions, and the macro mean is still the mean of the 14 per-category accuracies. Records
that cover fewer than the 14 categories (a cut or single-task run) are flagged as partial wherever their numbers are
printed: their "macro" is the mean over the categories they have, not the paper's metric.

    python -m analysis.records SOURCE [--baseline auto] [--exclude repeats] [--n_boot 10000] [--seed 0]
                                      [--out figures/data]

SOURCE is a record source (``analysis.results``), e.g. ``dt-n0d0``, ``e-authors:authors`` or ``dt-n0d0-t4``. The
default baseline is the base model on the same hardware and data (``results.baseline_for``). Writes
``records_<name>.json`` and ``failures_<name>.csv`` (``..._without_<subset>`` with ``--exclude``).
"""

import argparse
import functools
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from analysis import FIGURE_DATA_DIR, questions, results, shortcut, stats
from dmask import paths
from dmask import records as drec

QUESTION = ["eval_task", "test_idx"]
N_TASKS = len(paths.TASKS)  # 14: a record set with fewer eval tasks is partial


class Scoring(NamedTuple):
    """How a scoring chooses an option (the lowest score wins, ties to the first option)."""

    variant: str  # the records variant scored
    null: str | None  # the matching no-question variant, for the PMI scorings
    score: str  # mean (the loss), sum (loss * n_tok), pmi (summed), pmi_token (loss - loss_null)
    exploratory: bool = False  # added after the first GPU results, not pre-registered


SCORINGS = {
    "plain": Scoring("plain", None, "mean"),
    "plain_sum": Scoring("plain", None, "sum", exploratory=True),
    "option_only": Scoring("null", None, "mean"),
    "pmi": Scoring("plain", "null", "pmi"),
    "pmi_token": Scoring("plain", "null", "pmi_token", exploratory=True),
    "bos": Scoring("bos", None, "mean"),
    "bos_option_only": Scoring("bos_null", None, "mean"),
    "bos_pmi": Scoring("bos", "bos_null", "pmi"),
    "bos_pmi_token": Scoring("bos", "bos_null", "pmi_token", exploratory=True),
}
EXCLUDE = questions.REPEAT_SUBSETS  # question subsets that ``--exclude`` can leave out


@functools.lru_cache(maxsize=2)
def question_context(with_tokens: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the seed-0 option table and its per-question rule table (``shortcut.question_rules``), cached.

    Token columns are included when ``with_tokens`` and the tokenizer is available.
    """
    tokenizer = questions.load_length_tokenizer() if with_tokens else None
    options = questions.option_table(seed=0, tokenizer=tokenizer)
    return options, shortcut.question_rules(options)


def check_same_tokens(plain: dict[str, np.ndarray], null: dict[str, np.ndarray]) -> None:
    """Raise ValueError unless two aligned record sets count the same answer tokens for every option.

    The null variant scores the option's own tokens (``tokenize(option)``), so its counts equal the plain ones; the
    per-token PMI is only a difference of log-probabilities of the same tokens when they do.
    """
    drec.check_aligned(plain, null)
    if not np.array_equal(plain["n_tok"], null["n_tok"]):
        raise ValueError("the plain and null records count different answer tokens (n_tok)")


def pmi_score(plain: dict[str, np.ndarray], null: dict[str, np.ndarray]) -> np.ndarray:
    """Return ``loss * n_tok - loss_null * n_tok_null`` per option, as ``dmask.records.pmi_accuracy`` scores it."""
    check_same_tokens(plain, null)
    return plain["loss"].astype(np.float64) * plain["n_tok"] - null["loss"].astype(np.float64) * null["n_tok"]


def pmi_token_score(plain: dict[str, np.ndarray], null: dict[str, np.ndarray]) -> np.ndarray:
    """Return the per-token PMI score ``loss - loss_null`` per option (mean CE with minus without the question)."""
    check_same_tokens(plain, null)
    return plain["loss"].astype(np.float64) - null["loss"].astype(np.float64)


def option_scores(rec: dict[str, np.ndarray], null: dict[str, np.ndarray] | None, kind: str) -> np.ndarray | None:
    """Return the per-option score of a ``Scoring.score`` kind (None = the loss itself, the authors' rule)."""
    if kind == "mean":
        return None
    if kind == "sum":
        return rec["loss"].astype(np.float64) * rec["n_tok"]
    if kind == "pmi":
        return pmi_score(rec, null)
    if kind == "pmi_token":
        return pmi_token_score(rec, null)
    raise ValueError(f"unknown score kind {kind!r}")


def choices(rec: dict[str, np.ndarray], score: np.ndarray | None = None) -> pd.DataFrame:
    """Return one row per question (per mask) with the chosen option (``dmask.records.chosen_rows``).

    Columns: mask_task, eval_task, test_idx, opt_idx (chosen), correct (chosen option correct), score (1.0/0.0),
    row (record row of the chosen option).
    """
    rows = np.asarray(drec.chosen_rows(rec, score), dtype=np.int64)
    out = pd.DataFrame({name: rec[name][rows].astype(int) for name in ("mask_task", "eval_task", "test_idx",
                                                                        "opt_idx")})
    out["correct"] = rec["correct"][rows].astype(bool)
    out["score"] = out["correct"].astype(float)
    out["row"] = rows
    return out


def accuracy_by_pair(ch: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Return the accuracy (%) per (mask_task, eval_task), computed as ``dmask.records.accuracy`` does."""
    tally = ch.groupby(["mask_task", "eval_task"], sort=True)["correct"].agg(["sum", "size"])
    return {(int(m), int(t)): 100 * int(row["sum"]) / int(row["size"]) for (m, t), row in tally.iterrows()}


def scored(source: str, scoring: str = "plain", root=None, exclude: pd.MultiIndex | None = None) -> pd.DataFrame | None:
    """Return the per-question choices of a record source under a scoring, or None if its records are missing.

    The per-pair accuracies on all questions are checked against ``dmask.records`` (``accuracy`` with the scoring's
    score, ``pmi_accuracy`` for the summed PMI); then the questions in ``exclude`` ((eval_task, test_idx) keys, e.g.
    ``exclude_keys("repeats")``) are dropped.
    """
    spec = SCORINGS[scoring]
    loaded = results.load_records(source, spec.variant, root)
    if loaded is None:
        return None
    rec, null = loaded[0], None
    if spec.null is not None:
        null_loaded = results.load_records(source, spec.null, root)
        if null_loaded is None:
            return None
        null = null_loaded[0]
    score = option_scores(rec, null, spec.score)
    ch = choices(rec, score)
    reference = drec.pmi_accuracy(rec, null) if spec.score == "pmi" else drec.accuracy(rec, score)
    mine = accuracy_by_pair(ch)
    assert mine.keys() == reference.keys() and all(abs(mine[k] - reference[k]) < 1e-9 for k in mine), \
        f"{source} {scoring}: per-question accuracies differ from dmask.records"
    return drop_questions(ch, exclude)


def exclude_keys(subset: str | None) -> pd.MultiIndex | None:
    """Return the (eval_task, test_idx) keys of a named question subset to leave out (``EXCLUDE``), or None.

    ``None``, ``""`` and ``"none"`` exclude nothing; ``repeats`` is the 92 repeated test questions of the seed-0 split.
    """
    if not subset or subset == "none":
        return None
    return questions.repeated_test_keys(subset)


def drop_questions(table: pd.DataFrame, keys: pd.MultiIndex | None) -> pd.DataFrame:
    """Return a per-question table (eval_task, test_idx, ...) without the questions in ``keys`` (every mask's row)."""
    if keys is None or len(keys) == 0:
        return table
    index = pd.MultiIndex.from_arrays([table["eval_task"].astype(int), table["test_idx"].astype(int)])
    return table[~index.isin(keys)].reset_index(drop=True)


def exclusion_summary(subset: str | None, keys: pd.MultiIndex | None) -> dict | None:
    """Return what a question exclusion leaves out: subset name, number of questions, count per category."""
    if keys is None:
        return None
    per_task = pd.Series(keys.get_level_values("eval_task")).value_counts()
    return {"subset": subset, "rule": EXCLUDE.get(subset, subset), "n_questions": len(keys),
            "per_task": {paths.TASKS[t]: int(per_task[t]) for t in sorted(per_task.index)}}


def covered_tasks(ch: pd.DataFrame) -> list[str]:
    """Return the eval tasks (names, task order) that have an own block (own mask, or the base model)."""
    return [paths.TASKS[t] for t in sorted(own(ch)["eval_task"].unique())]


def is_partial(ch: pd.DataFrame) -> bool:
    """Return whether the choices cover fewer than the 14 categories (a cut or single-task run)."""
    return len(covered_tasks(ch)) < N_TASKS


def partial_note(tasks: list[str]) -> str:
    """Return the warning printed with a partial record set's numbers."""
    shown = ", ".join(tasks) if len(tasks) <= 4 else f"{', '.join(tasks[:4])}, ..."
    return (f"PARTIAL: {len(tasks)} of {N_TASKS} categories ({shown}); its 'macro' is the mean over these only, "
            "not the paper's 14-category metric")


def is_transfer(ch: pd.DataFrame) -> bool:
    """Return whether the choices hold more than one mask per eval task (``--pairs all`` records)."""
    return bool((ch.groupby("eval_task")["mask_task"].nunique() > 1).any())


def own(ch: pd.DataFrame) -> pd.DataFrame:
    """Keep each eval task's own block: mask_task == eval_task, or the base model (mask_task -1)."""
    return ch[(ch["mask_task"] == ch["eval_task"]) | (ch["mask_task"] == drec.NO_MASK)]


def task_accuracy(ch: pd.DataFrame) -> dict[str, float]:
    """Return ``{task: accuracy %}`` of the own blocks (one model per eval task), in task order."""
    blocks = own(ch)
    if blocks.groupby("eval_task")["mask_task"].nunique().max() > 1:
        raise ValueError("more than one model per eval task")
    tally = blocks.groupby("eval_task")["correct"].agg(["sum", "size"])
    return {paths.TASKS[t]: 100 * int(tally.loc[t, "sum"]) / int(tally.loc[t, "size"]) for t in sorted(tally.index)}


def macro(acc: dict[str, float]) -> float:
    """Return the mean of per-task accuracies, summed in task order as ``dmask.records.macro_mean`` does."""
    values = [acc[task] for task in paths.TASKS if task in acc]
    return sum(values) / len(values)


def question_scores(table: pd.DataFrame, column: str = "score") -> dict[int, pd.Series]:
    """Return ``{eval_task: Series of per-question scores indexed by test_idx}`` for one model per eval task."""
    return {int(t): block.set_index("test_idx")[column].sort_index() for t, block in table.groupby("eval_task")}


def rule_table(rule: str, unit: str = "char", with_tokens: bool = True,
               exclude: pd.MultiIndex | None = None) -> pd.DataFrame:
    """Return a shortcut rule as per-question scores (eval_task, test_idx, score), e.g. ``longest`` in characters.

    ``rule`` is ``chance`` / ``chance_authors`` (no unit) or a length rule of ``shortcut.question_rules``
    (``longest``, ``longest_first``, ``shortest``); unit ``char_index`` / ``tok_index`` gives the dataset-answer
    variant. Questions in ``exclude`` are left out.
    """
    rules = question_context(with_tokens)[1]
    column = rule if rule.startswith("chance") else f"{rule}_{unit}"
    table = pd.DataFrame({"eval_task": rules["task_index"].astype(int), "test_idx": rules["test_idx"].astype(int),
                          "mask_task": drec.NO_MASK, "score": rules[column].astype(float)})
    return drop_questions(table, exclude)


def bootstrap_arms(arms: dict[str, pd.DataFrame], n_boot: int = stats.N_BOOT, seed: int = 0) -> dict:
    """Return each arm's macro mean with a bootstrap interval, all arms resampled on the same questions.

    ``arms`` maps a name to per-question scores (own blocks: eval_task, test_idx, score). Only questions present in
    every arm are used (``n_questions``), and only the categories where there are any (``tasks``; fewer than 14 for
    a partial record set). Without any common question every value is NaN. Returns the summaries and the
    ``[n_boot, n_arms]`` draws.
    """
    names = list(arms)
    per_arm = {name: question_scores(own(table)) for name, table in arms.items()}
    tasks = sorted(set.intersection(*(set(scores) for scores in per_arm.values())))
    matrices, n_questions = {}, 0
    for task in tasks:
        common = sorted(set.intersection(*(set(per_arm[name][task].index) for name in names)))
        if common:
            matrices[task] = np.stack([per_arm[name][task].loc[common].to_numpy() for name in names])
            n_questions += len(common)
    if matrices:
        boot = stats.bootstrap_macro(matrices, n_boot=n_boot, seed=seed)
        observed = stats.macro_of(matrices)
        intervals = {name: stats.interval(observed[i], boot[:, i]) for i, name in enumerate(names)}
    else:
        boot, observed = np.full((n_boot, len(names)), np.nan), np.full(len(names), np.nan)
        intervals = {name: {"estimate": float("nan"), "se": float("nan"), "ci_low": float("nan"),
                            "ci_high": float("nan"), "mde": float("nan"), "n_boot": n_boot} for name in names}
    return {"names": names, "tasks": [paths.TASKS[t] for t in sorted(matrices)], "n_questions": n_questions,
            "observed": dict(zip(names, observed.tolist(), strict=True)), "boot": boot, "intervals": intervals}


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0) -> dict:
    """Return the macro difference a - b (points) on the same questions, with its bootstrap interval and MDE."""
    arms = bootstrap_arms({"a": a, "b": b}, n_boot=n_boot, seed=seed)
    diff = arms["observed"]["a"] - arms["observed"]["b"]
    return {"a": arms["observed"]["a"], "b": arms["observed"]["b"], "n_questions": arms["n_questions"],
            **stats.interval(diff, arms["boot"][:, 0] - arms["boot"][:, 1])}


def with_options(ch: pd.DataFrame, with_tokens: bool = True) -> pd.DataFrame:
    """Return the choices joined with the chosen option's lengths and the question's length relations."""
    options, rules = question_context(with_tokens)
    chosen = options.rename(columns={"task_index": "eval_task"})
    keep = ["eval_task", "test_idx", "opt_idx", "n_char", "is_answer"] + (["n_tok"] if "n_tok" in chosen else [])
    out = ch.merge(chosen[keep], on=["eval_task", "test_idx", "opt_idx"], how="left", validate="many_to_one")
    rule_cols = [c for c in rules.columns if c.startswith(("rel_", "n_longest_"))]
    by_question = rules.rename(columns={"task_index": "eval_task"})[[*QUESTION, "n_options", *rule_cols]]
    out = out.merge(by_question, on=QUESTION, how="left", validate="many_to_one")
    for unit in shortcut.units(options):
        longest = options.groupby(["task_index", "test_idx"])[f"n_{unit}"].max().rename(f"max_{unit}")
        out = out.merge(longest.rename_axis(QUESTION).reset_index(), on=QUESTION, how="left")
        out[f"chose_longest_{unit}"] = out[f"n_{unit}"] == out[f"max_{unit}"]
    return out


def check_alignment(rec: dict[str, np.ndarray], with_tokens: bool = True) -> dict:
    """Compare a record set with the rebuilt split: every option row must exist with the same correctness.

    Returns the number of option rows, of rows missing from the split, of ``correct`` mismatches and (with tokens)
    of ``n_tok`` mismatches; all but the first should be 0.
    """
    options = question_context(with_tokens)[0].set_index(["task_index", "test_idx", "opt_idx"])
    keys = pd.MultiIndex.from_arrays([rec["eval_task"].astype(int), rec["test_idx"].astype(int),
                                      rec["opt_idx"].astype(int)])
    found = keys.isin(options.index)
    matched = options.loc[keys[found]]
    out = {"rows": len(keys), "missing": int((~found).sum()),
           "correct_mismatch": int((matched["correct"].to_numpy() != rec["correct"][found]).sum())}
    if "n_tok" in options:
        out["n_tok_mismatch"] = int((matched["n_tok"].to_numpy() != rec["n_tok"][found]).sum())
    return out


def subset_accuracy(ch: pd.DataFrame, unit: str = "char", with_tokens: bool = True) -> dict:
    """Return the accuracy on each answer-length subset (``shortcut.RELATIONS``): per task, macro and pooled."""
    table = with_options(own(ch), with_tokens)
    out = {}
    for relation in shortcut.RELATIONS:
        subset = table[table[f"rel_{unit}"] == relation]
        acc = 100 * subset.groupby("eval_task")["correct"].mean()
        out[relation] = {"per_task": {paths.TASKS[t]: float(acc[t]) for t in sorted(acc.index)},
                         "n_questions": len(subset),
                         "macro": float(acc.mean()) if len(acc) else float("nan"),
                         "pooled": float(100 * subset["correct"].mean()) if len(subset) else float("nan")}
    return out


def longest_agreement(ch: pd.DataFrame, unit: str = "char", with_tokens: bool = True) -> dict:
    """Return how often the chosen option is a longest option (% of questions; macro over tasks).

    ``expected`` is the rate of a uniform random choice (n_longest / n_options); ``wrong_longest`` the share of
    questions answered wrongly with a longest option.
    """
    table = with_options(own(ch), with_tokens)
    table["random_rate"] = table[f"n_longest_{unit}"] / table["n_options"]
    table["wrong_longest"] = table[f"chose_longest_{unit}"] & ~table["correct"]
    per_task = 100 * table.groupby("eval_task")[[f"chose_longest_{unit}", "random_rate", "wrong_longest"]].mean()
    return {"per_task": {paths.TASKS[t]: float(per_task.loc[t, f"chose_longest_{unit}"]) for t in per_task.index},
            "macro": float(per_task[f"chose_longest_{unit}"].mean()),
            "expected_random_macro": float(per_task["random_rate"].mean()),
            "wrong_longest_macro": float(per_task["wrong_longest"].mean())}


def gains(acc: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    """Return the per-task gain (points) of a run over a baseline, on the tasks both have."""
    return {task: acc[task] - baseline[task] for task in acc if task in baseline}


def gain_correlation(gain: dict[str, float], unit: str = "char", seed: int = 0, with_tokens: bool = True) -> dict:
    """Return Spearman's rho (permutation p) between per-task gains and the longest-option rule's accuracy."""
    rate = shortcut.longest_option_rate(question_context(with_tokens)[1], unit)
    tasks = [task for task in gain if task in rate]
    return {**stats.spearman_test([gain[t] for t in tasks], [rate[t] for t in tasks], seed=seed), "tasks": tasks,
            "gain": [gain[t] for t in tasks], "longest_rate": [rate[t] for t in tasks]}


def transfer_summary(ch: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0) -> dict:
    """Summarize ``--pairs all`` choices: the mask x eval-task accuracy matrix and how special the diagonal is.

    - ``by_mask`` (rows): acc(m, m) minus the mean of acc(m, t), t != m (as specified in the plan);
    - ``by_eval_task`` (columns): acc(t, t) minus the mean of acc(m, t), m != t: own mask vs the other masks on the
      same questions (paired);
    - ``overall``: mean of the diagonal minus mean of the off-diagonal entries (the same number for both views).

    Intervals: questions resampled within each eval task, the same resample for all masks.
    """
    masks = sorted(ch["mask_task"].unique())
    tasks = sorted(ch["eval_task"].unique())
    if masks != tasks:
        raise ValueError("a transfer matrix needs every task's mask on every task")
    per_task_boot, matrix = {}, np.zeros((len(masks), len(tasks)))
    for j, t in enumerate(tasks):
        block = ch[ch["eval_task"] == t].pivot(index="mask_task", columns="test_idx", values="score")
        block = block.loc[masks]
        if block.isna().any().any():
            raise ValueError(f"eval task {t}: masks were scored on different questions")
        matrix[:, j] = 100 * block.mean(axis=1).to_numpy()
        per_task_boot[t] = block.to_numpy()
    boot_means = stats.bootstrap_task_means(per_task_boot, n_boot=n_boot, seed=seed)  # {t: [B, n_masks]}
    boot = np.stack([boot_means[t] for t in tasks], axis=2)  # [B, mask, eval task]
    eye = np.eye(len(masks), dtype=bool)

    def views(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (by_mask, by_eval_task, overall) for matrices ``[..., mask, eval task]``."""
        diag = np.diagonal(m, axis1=-2, axis2=-1)
        off = np.where(eye, np.nan, m)
        return diag - np.nanmean(off, axis=-1), diag - np.nanmean(off, axis=-2), \
            diag.mean(axis=-1) - np.nanmean(off, axis=(-2, -1))

    obs, draws = views(matrix), views(boot)
    names = [paths.TASKS[t] for t in tasks]
    return {
        "tasks": names, "matrix": matrix.tolist(), "diagonal_mean": float(np.diagonal(matrix).mean()),
        "off_diagonal_mean": float(matrix[~eye].mean()),
        "by_mask": {name: stats.interval(obs[0][i], draws[0][:, i]) for i, name in enumerate(names)},
        "by_eval_task": {name: stats.interval(obs[1][i], draws[1][:, i]) for i, name in enumerate(names)},
        "overall": stats.interval(float(obs[2]), draws[2]),
    }


def failure_cases(base: pd.DataFrame, run: pd.DataFrame, with_tokens: bool = True) -> pd.DataFrame:
    """Return the questions whose outcome differs between a baseline and a run, and the run's longest wrong picks.

    ``case`` is ``fixed`` (baseline wrong, run right), ``broken`` (baseline right, run wrong) or ``longest_wrong``
    (both wrong and the run picked a longest option, in characters). Includes the question, the dataset's answer and
    both picks as text.
    """
    options = question_context(with_tokens)[0].rename(columns={"task_index": "eval_task"})
    text = options.set_index(["eval_task", "test_idx", "opt_idx"])["option"]
    b = with_options(own(base), with_tokens)
    r = with_options(own(run), with_tokens)
    both = b.merge(r, on=QUESTION, suffixes=("_base", "_run"), validate="one_to_one")
    both["case"] = np.select(
        [~both["correct_base"] & both["correct_run"], both["correct_base"] & ~both["correct_run"],
         ~both["correct_base"] & ~both["correct_run"] & both["chose_longest_char_run"]],
        ["fixed", "broken", "longest_wrong"], default="")
    cases = both[both["case"] != ""].copy()
    first = options.drop_duplicates(QUESTION).set_index(QUESTION)
    cases["task"] = [paths.TASKS[t] for t in cases["eval_task"]]
    keys = list(zip(cases["eval_task"], cases["test_idx"], strict=True))
    cases["question_id"] = first.loc[keys, "question_id"].to_numpy()
    cases["question"] = first.loc[keys, "question"].to_numpy()
    answers = options[options["is_answer"]].set_index(QUESTION)["option"]
    cases["answer"] = answers.loc[keys].to_numpy()
    for who in ("base", "run"):
        cases[f"{who}_pick"] = text.loc[list(zip(cases["eval_task"], cases["test_idx"],
                                                 cases[f"opt_idx_{who}"], strict=True))].to_numpy()
    columns = ["case", "task", "test_idx", "question_id", "question", "answer", "base_pick", "run_pick",
               "n_char_base", "n_char_run", "max_char_run", "rel_char_run", "chose_longest_char_base",
               "chose_longest_char_run"]
    return cases[columns].rename(columns={"max_char_run": "max_char", "rel_char_run": "answer_vs_longest"})


def report(source: str, baseline: str | None = "auto", n_boot: int = stats.N_BOOT, seed: int = 0,
           root=None, with_tokens: bool = True, exclude: str | None = None) -> dict | None:
    """Return every records analysis of a source (and against a baseline source when its records exist).

    ``baseline="auto"`` is the base model on the source's hardware and data (``results.baseline_for``; none for the
    base itself). ``exclude`` names a question subset to leave out (``EXCLUDE``, e.g. ``repeats``): every number
    below is then computed on the remaining questions. ``n_tasks`` / ``partial`` say whether the records cover all
    14 categories; a partial source's macro values are means over the categories it has.
    """
    keys = exclude_keys(exclude)
    plain = scored(source, "plain", root, keys)
    if plain is None:
        return None
    if baseline == "auto":
        baseline = results.baseline_for(source)
        baseline = None if baseline == source else baseline
    loaded = results.load_records(source, "plain", root)
    tasks = covered_tasks(plain)
    out: dict = {"source": source, "hardware": results.hardware(source), "meta": loaded[1],
                 "alignment": check_alignment(loaded[0], with_tokens), "n_tasks": len(tasks), "tasks": tasks,
                 "partial": len(tasks) < N_TASKS, "exclude": exclusion_summary(exclude, keys),
                 "n_questions": len(own(plain)), "transfer": None, "scorings": {}}
    if is_transfer(plain):
        try:
            out["transfer"] = transfer_summary(plain, n_boot=n_boot, seed=seed)
        except ValueError as error:  # an incomplete matrix (a cut transfer run)
            out["transfer"] = {"missing": [f"{source}: {error}"]}
    for scoring, spec in SCORINGS.items():
        ch = plain if scoring == "plain" else scored(source, scoring, root, keys)
        if ch is None:
            continue
        acc = task_accuracy(ch)
        out["scorings"][scoring] = {"per_task": acc, "macro": macro(acc), "exploratory": spec.exploratory,
                                    "interval": bootstrap_arms({"x": ch}, n_boot=n_boot, seed=seed)["intervals"]["x"],
                                    "chose_longest_char": longest_agreement(ch, "char", with_tokens)["macro"]}
    units = shortcut.units(question_context(with_tokens)[0])
    out["subsets"] = {unit: subset_accuracy(plain, unit, with_tokens) for unit in units}
    out["longest_agreement"] = {unit: longest_agreement(plain, unit, with_tokens) for unit in units}
    base = scored(baseline, "plain", root, keys) if baseline else None
    if base is not None:
        base = base[base["eval_task"].isin(own(plain)["eval_task"].unique())]  # the source's categories only
        acc, base_acc = task_accuracy(plain), task_accuracy(base)
        gain = gains(acc, base_acc)
        base_subsets = {unit: subset_accuracy(base, unit, with_tokens) for unit in units}
        out["baseline"] = {"source": baseline, "hardware": results.hardware(baseline),
                           "same_hardware": results.hardware(baseline) == results.hardware(source),
                           "gain_per_task": gain,
                           "gain_vs_longest_rate": gain_correlation(gain, "char", seed, with_tokens),
                           "difference": paired_difference(plain, base, n_boot, seed),
                           "subset_gain": {unit: {rel: out["subsets"][unit][rel]["macro"]
                                                  - base_subsets[unit][rel]["macro"]
                                                  for rel in shortcut.RELATIONS} for unit in units}}
        for scoring in SCORINGS:
            if scoring == "plain" or scoring not in out["scorings"]:
                continue
            run_s, base_s = scored(source, scoring, root, keys), scored(baseline, scoring, root, keys)
            if base_s is not None:
                out["baseline"][f"difference_{scoring}"] = paired_difference(run_s, base_s, n_boot, seed)
    out["vs_longest_rule"] = paired_difference(plain, rule_table("longest", "char", with_tokens, keys), n_boot, seed)
    return out


def _json_default(x):
    """JSON encoder for numpy values and arrays."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item() if hasattr(x, "item") else str(x)


def safe_name(source: str) -> str:
    """Return the file-name form of a record source (``e-authors:authors/half`` -> ``e-authors_authors_half``).

    Used for the per-source CSV names under ``figures/data``.
    """
    return source.replace(":", "_").replace("/", "_")


def main(argv: list[str] | None = None) -> None:
    """Print and write the records analyses of one record source."""
    parser = argparse.ArgumentParser(description="Accuracies, subsets, bootstrap and failure cases from records.")
    parser.add_argument("source", help="Record source, e.g. dt-n0d0, e-authors:authors or dt-n0d0-t4")
    parser.add_argument("--baseline", default="auto",
                        help="Record source to compare with; 'auto' (default): the base model on the same hardware "
                             "and data (e-base:base, e-base-t4:base, ...); '' for none")
    parser.add_argument("--exclude", default=None, choices=["none", *EXCLUDE],
                        help="Leave out a question subset, e.g. 'repeats' (the 92 repeated test questions)")
    parser.add_argument("--n_boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", default=None, help="Runs root (default $DL3_RESULTS/runs)")
    parser.add_argument("--no_tokens", action="store_true", help="Skip token-length subsets")
    parser.add_argument("--out", default=str(FIGURE_DATA_DIR))
    args = parser.parse_args(argv)
    exclude = None if args.exclude in (None, "none") else args.exclude
    out = report(args.source, args.baseline or None, args.n_boot, args.seed, args.root, not args.no_tokens,
                 exclude)
    if out is None:
        raise SystemExit(f"no plain records for {args.source} under {args.root or results.runs_root()}")
    os.makedirs(args.out, exist_ok=True)
    name = safe_name(args.source) + (f"_without_{exclude}" if exclude else "")
    with open(Path(args.out) / f"records_{name}.json", "w") as f:
        json.dump(out, f, indent=1, default=_json_default)
    print(f"{args.source} ({out['hardware']}): alignment {out['alignment']}")
    if out["exclude"]:
        ex = out["exclude"]
        per_task = ", ".join(f"{task} {count}" for task, count in ex["per_task"].items())
        print(f"  without the {ex['n_questions']} {ex['subset']} ({per_task}): {out['n_questions']:,} questions; "
              f"macro = mean of the per-category accuracies on the remaining questions")
    if out["partial"]:
        print(f"  {partial_note(out['tasks'])}")
    for scoring, value in out["scorings"].items():
        ci = value["interval"]
        print(f"  {scoring:<16} macro {value['macro']:6.2f}  [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]  "
              f"chose a longest option {value['chose_longest_char']:5.1f}%"
              + ("  (exploratory)" if value["exploratory"] else ""))
    if out["transfer"]:
        overall = out["transfer"].get("overall")
        print("  transfer: " + (f"diagonal - off-diagonal {overall['estimate']:+.2f} "
                                f"[{overall['ci_low']:+.2f}, {overall['ci_high']:+.2f}]" if overall
                                else "missing: " + "; ".join(out["transfer"]["missing"])))
    if "baseline" in out:
        b = out["baseline"]
        d, rho = b["difference"], b["gain_vs_longest_rate"]
        if not b["same_hardware"]:
            print(f"  note: {args.source} ({out['hardware']}) is compared with {b['source']} ({b['hardware']})")
        k = len(b["gain_per_task"])
        spearman = (f"{rho['rho']:+.2f} (p {rho['p_perm']:.3f})" if np.isfinite(rho["rho"])
                    else f"n/a ({k} {'category' if k == 1 else 'categories'})")
        print(f"  vs {b['source']}: {d['estimate']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}] "
              f"(MDE {d['mde']:.2f}); Spearman(gain, longest rate) {spearman}")
        under = [f"{scoring} {v['estimate']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}]"
                 for scoring, v in ((key[len("difference_"):], value) for key, value in b.items()
                                    if key.startswith("difference_"))]
        if under:
            print("  gain under the other scorings: " + "; ".join(under))
        keys = exclude_keys(exclude)
        cases = failure_cases(scored(b["source"], "plain", args.root, keys),
                              scored(args.source, "plain", args.root, keys), not args.no_tokens)
        cases.to_csv(Path(args.out) / f"failures_{name}.csv", index=False)
        print(f"  failure cases: {cases['case'].value_counts().to_dict()} -> failures_{name}.csv")
    d = out["vs_longest_rule"]
    print(f"  vs longest-option rule: {d['estimate']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
