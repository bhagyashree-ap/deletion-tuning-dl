"""Answer-length shortcuts on the MMLU-Pro test split: how far "pick the longest option" goes, per category.

For every test question (parquet only, no model) and for lengths in characters and in tokens:

- ``chance``: 1 / number of options (the expected accuracy of a uniform guess under the dataset's answer);
  ``chance_authors`` counts every option the authors' text rule accepts (n_correct / n_options).
- ``longest``: choose the longest option; ties are broken uniformly at random, scored as the expected accuracy
  (fractional credit: correct options among the tied longest / tied longest). ``longest_first``: ties go to the
  first option in data order (as the authors' ``loss < best`` rule would break exact loss ties).
- ``shortest``: choose the shortest option, random tie-break (fractional credit).
- ``rel``: where the dataset's answer (``answer_index``) stands: ``shorter`` (strictly shorter than the longest
  option), ``tied_longest`` (as long as the longest, which is shared), ``unique_longest``. These define the question
  subsets of the records analysis.

Scores use the authors' correctness rule (text match up to case and surrounding spaces), as every model accuracy does;
columns ending in ``_index`` use the dataset's answer index alone. The two differ only on questions with repeated
options (two seed-0 biology questions; 0.04 points of the macro mean). Per-category values are means over questions
in %; the macro value is the mean of the 14 categories (the paper's metric); the pooled value is the mean over all
questions.

    python -m analysis.shortcut [--seeds 0,1,2] [--parquet P] [--tokenizer DIR | --no_tokens] [--out figures/data]

writes ``shortcut_seed<k>.csv`` (one row per category, then ``macro`` and ``pooled``) and ``shortcut_seeds.csv``
(the macro and pooled rows of every seed), and prints the tables.
"""

import argparse
import os

import numpy as np
import pandas as pd

from analysis import FIGURE_DATA_DIR, questions
from dmask import paths

KEYS = ["task", "task_index", "test_idx"]
RELATIONS = ("shorter", "tied_longest", "unique_longest")


def units(options: pd.DataFrame) -> list[str]:
    """Return the length units available in an option table: ``char``, plus ``tok`` when token counts exist."""
    return ["char"] + (["tok"] if "n_tok" in options else [])


def question_rules(options: pd.DataFrame) -> pd.DataFrame:
    """Return one row per question with the score of every length rule (0-1) and the answer's length relation.

    ``options`` is ``questions.option_table`` output (or any table with the same columns). Columns: the question
    keys, n_options, chance, chance_authors, and per unit u: longest_u, longest_first_u, shortest_u (authors' rule),
    longest_u_index, longest_first_u_index, shortest_u_index (dataset's answer), n_longest_u, rel_u.
    """
    options = options.sort_values([*KEYS, "opt_idx"], kind="stable")
    group = options.groupby(KEYS, sort=False)
    out = group.agg(question_id=("question_id", "first"), n_options=("opt_idx", "size"),
                    n_correct=("correct", "sum"))
    out["chance"] = 1.0 / out["n_options"]
    out["chance_authors"] = out["n_correct"] / out["n_options"]
    for unit in units(options):
        length = options[f"n_{unit}"]
        for name, extreme in (("longest", group[f"n_{unit}"].transform("max")),
                              ("shortest", group[f"n_{unit}"].transform("min"))):
            chosen = options[length == extreme]
            chosen_group = chosen.groupby(KEYS, sort=False)
            n_tied = chosen_group.size()
            for suffix, flag in (("", "correct"), ("_index", "is_answer")):
                out[f"{name}_{unit}{suffix}"] = chosen_group[flag].sum() / n_tied
                if name == "longest":
                    out[f"longest_first_{unit}{suffix}"] = chosen_group[flag].first().astype(float)
            if name == "longest":
                out[f"n_longest_{unit}"] = n_tied
                longest = chosen_group[f"n_{unit}"].first()
                answer_length = options[options["is_answer"]].set_index(KEYS)[f"n_{unit}"].reindex(longest.index)
                relation = np.where(answer_length < longest, "shorter",
                                    np.where(n_tied > 1, "tied_longest", "unique_longest"))
                out[f"rel_{unit}"] = pd.Series(relation, index=longest.index)
    return out.reset_index()


def score_columns(rules: pd.DataFrame) -> list[str]:
    """Return the rule-score columns of a ``question_rules`` table (chance first)."""
    return ["chance", "chance_authors"] + [c for c in rules.columns
                                           if c.startswith(("longest_", "shortest_")) and not c.startswith("n_")]


def summarize(rules: pd.DataFrame) -> pd.DataFrame:
    """Return per-category rule accuracies and answer-length shares in %, then the ``macro`` and ``pooled`` rows.

    ``macro`` is the mean of the per-category values (the paper's metric); ``pooled`` is over all questions.
    Share columns: share_<relation>_<unit> (% of questions whose answer is strictly shorter than / tied for / the
    unique longest option).
    """
    table = rules.copy()
    for column in [c for c in rules.columns if c.startswith("rel_")]:
        unit = column[len("rel_"):]
        for relation in RELATIONS:
            table[f"share_{relation}_{unit}"] = (rules[column] == relation).astype(float)
    columns = score_columns(rules) + [c for c in table.columns if c.startswith("share_")]
    per_task = 100 * table.groupby("task", sort=False)[columns].mean()
    per_task.insert(0, "n_questions", table.groupby("task", sort=False).size())
    per_task = per_task.loc[[task for task in paths.TASKS if task in per_task.index]]
    macro = per_task[columns].mean().to_frame("macro").T
    macro.insert(0, "n_questions", per_task["n_questions"].sum())
    pooled = (100 * table[columns].mean()).to_frame("pooled").T
    pooled.insert(0, "n_questions", len(table))
    out = pd.concat([per_task, macro, pooled])
    out.index.name = "task"
    return out


def longest_option_rate(rules: pd.DataFrame, unit: str = "char") -> dict[str, float]:
    """Return ``{task: accuracy (%) of the longest-option rule (random tie-break, authors' rule)}``."""
    per_task = 100 * rules.groupby("task", sort=False)[f"longest_{unit}"].mean()
    return {task: float(per_task[task]) for task in paths.TASKS if task in per_task.index}


def seed_summary(seed: int, rows: list[dict], tokenizer) -> pd.DataFrame:
    """Return ``summarize`` for the split ``seed``."""
    return summarize(question_rules(questions.option_table(seed, rows=rows, tokenizer=tokenizer)))


PRINT_COLUMNS = {  # column -> header, for the printed table
    "n_questions": "n", "chance": "chance", "longest_char": "long_c", "longest_first_char": "long_c_1st",
    "longest_char_index": "long_c_idx", "longest_first_char_index": "1st_idx", "shortest_char": "short_c",
    "longest_tok": "long_t", "longest_first_tok": "long_t_1st", "share_shorter_char": "%shorter",
    "share_tied_longest_char": "%tied", "share_unique_longest_char": "%unique",
}


def format_table(summary: pd.DataFrame) -> str:
    """Return the main columns of a summary as aligned text."""
    columns = [c for c in PRINT_COLUMNS if c in summary.columns]
    lines = [f"{'task':<18}" + "".join(f"{PRINT_COLUMNS[c]:>11}" for c in columns)]
    for task, row in summary.iterrows():
        cells = [f"{int(row[c]):>11d}" if c == "n_questions" else f"{row[c]:>11.2f}" for c in columns]
        lines.append(f"{task:<18}" + "".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Compute the length shortcuts for each split seed; write the CSV files and print the tables."""
    parser = argparse.ArgumentParser(description="Answer-length shortcuts on the MMLU-Pro test split.")
    parser.add_argument("--seeds", default="0,1,2", help="Comma list of split seeds")
    parser.add_argument("--parquet", default=None, help="Default: $DL3_DATA/mmlu_pro/test.parquet")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer directory (default: $DL3_DATA/model)")
    parser.add_argument("--no_tokens", action="store_true", help="Characters only")
    parser.add_argument("--out", default=str(FIGURE_DATA_DIR))
    args = parser.parse_args(argv)
    rows = questions.read_rows(args.parquet)
    tokenizer = None if args.no_tokens else questions.load_length_tokenizer(args.tokenizer)
    if tokenizer is None and not args.no_tokens:
        print("no tokenizer found: characters only")
    os.makedirs(args.out, exist_ok=True)
    overview = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        summary = seed_summary(seed, rows, tokenizer)
        summary.to_csv(os.path.join(args.out, f"shortcut_seed{seed}.csv"), float_format="%.4f")
        print(f"\nsplit seed {seed} (accuracies and shares in %; authors' correctness rule unless *_idx)")
        print(format_table(summary))
        overview.append(summary.loc[["macro", "pooled"]].assign(seed=seed))
    overview = pd.concat(overview).reset_index().set_index(["seed", "task"])
    overview.to_csv(os.path.join(args.out, "shortcut_seeds.csv"), float_format="%.4f")
    print(f"\nwrote {args.out}/shortcut_seed*.csv and shortcut_seeds.csv")


if __name__ == "__main__":
    main()
