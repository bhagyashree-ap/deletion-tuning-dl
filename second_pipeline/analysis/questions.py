"""The authors' MMLU-Pro split rebuilt from the parquet, and one table row per test option for the analyses.

The split is the authors' (deleting-weights, ``src/sft_data.py``, ``MMLUProSplits``, MIT): the categories in sorted
order; per category the rows in parquet order, shuffled after seeding Python's ``random`` with the split seed; the
first ``ceil(25%)`` are the test questions (``test_idx`` = position in that list), the rest the training questions.
It is rebuilt here without the tokenizer, torch or ``datasets`` (``random.Random(seed).shuffle`` draws the same
permutation as ``random.seed(seed); random.shuffle``, and the permutation depends only on the list's length), so the
length analyses run in a second; tests/analysis checks it against ``dmask.data.build_splits`` (the authors' code) and
the paper's Table 9 counts. The authors also drop a question if one of its options does not fit their
``max_seq_len`` (2048 tokens); with question and option each truncated to 1023 tokens no question can exceed it.

Option rows carry the authors' correctness rule (``option.strip().lower() == correct_option.strip().lower()``, the
``correct`` column of the evaluation records) next to the dataset's own answer (``is_answer``: the option at
``answer_index``). The two differ when options repeat up to case or spaces: in two seed-0 biology questions
(genotypes such as ``Bb Bb`` vs ``bb Bb``) the authors' rule counts 7 of 9 and 9 of 10 options as correct.
Option lengths are counted in characters (``len(option)``) and in tokens (the option's answer tokens as the
authors encode them: ``tokenizer(option, truncation=True, max_length=1024)`` without the leading BOS, which is the
``n_tok`` of the records).

Repeated test questions (a property of the authors' split, kept as it is): a test question *repeats* a training
question of the same category when the two question texts are equal after stripping surrounding whitespace
(``str.strip``). On the seed-0 split 128 test questions do; in 92 of them (health 46, law 46) the answer text is
also the same (``REPEAT_SUBSETS["repeats"]``, the subset the report leaves out as "the repeats"). Compared without
stripping, 74 test questions repeat a training question verbatim and 38 of them with the same answer (law 27,
health 11): the 54 others differ from their training twin only by leading or trailing whitespace. No test question
repeats a training question of another category with the same answer. ``repeats_table`` lists them;
``repeated_test_keys`` returns the (eval_task, test_idx) keys of a subset, the keys of the evaluation records.
"""

import functools
import math
import random

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dmask import paths

EVAL_RATIO = 0.25  # train_sft.EVAL_RATIO (checked in the tests)
MAX_PART_LEN = 1024  # sft_data.MAX_PART_LEN: truncation of each question and answer, in tokens, BOS included
# Subsets of repeated test questions -> the ``repeats_table`` column that selects them (seed-0 counts in comments).
REPEAT_SUBSETS = {
    "repeats": "same_answer",  # question and answer text equal after strip: 92 (health 46, law 46)
    "repeated_questions": "same_question",  # question text equal after strip: 128
    "verbatim_repeats": "verbatim_same_answer",  # question and answer text exactly equal: 38 (law 27, health 11)
    "verbatim_questions": "verbatim",  # question text exactly equal: 74
}


def read_rows(parquet_path: str | None = None) -> list[dict]:
    """Return the rows of the MMLU-Pro test parquet (default ``$DL3_DATA/mmlu_pro/test.parquet``) in file order."""
    table = pq.read_table(parquet_path or paths.default_mmlu_parquet(),
                          columns=["question_id", "question", "options", "answer_index", "category"])
    return table.to_pylist()


def split(rows: list[dict], seed: int = 0) -> dict[str, tuple[list[dict], list[dict]]]:
    """Return ``{task: (test rows, train rows)}`` as the authors' ``MMLUProSplits`` builds them (tasks sorted).

    Test rows are in ``test_idx`` order. The train rows are in the order of the authors' ``train_pairs`` (shuffled a
    second time with the same seed).
    """
    tasks = sorted({row["category"] for row in rows})
    out = {}
    for task in tasks:
        task_rows = [row for row in rows if row["category"] == task]
        random.Random(seed).shuffle(task_rows)
        num_test = math.ceil(len(task_rows) * EVAL_RATIO)
        train = task_rows[num_test:]
        random.Random(seed).shuffle(train)
        out[task] = (task_rows[:num_test], train)
    return out


def split_sizes(rows: list[dict], seed: int = 0) -> dict[str, tuple[int, int]]:
    """Return ``{task: (test questions, train questions)}`` (paper Table 9 for seed 0)."""
    return {task: (len(test), len(train)) for task, (test, train) in split(rows, seed).items()}


def load_length_tokenizer(tokenizer_path: str | None = None):
    """Load the model's tokenizer (default ``$DL3_DATA/model``) for counting option tokens; None if it is missing."""
    path = tokenizer_path or paths.default_model_path()
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError):
        return None


def token_lengths(texts: list[str], tokenizer) -> list[int]:
    """Return each text's number of tokens as the authors encode an answer (``sft_data.tokenize``: BOS stripped)."""
    ids = tokenizer(texts, truncation=True, max_length=MAX_PART_LEN)["input_ids"]
    assert all(seq and seq[0] == tokenizer.bos_token_id for seq in ids), "the tokenizer must prepend BOS"
    return [len(seq) - 1 for seq in ids]


def option_table(seed: int = 0, rows: list[dict] | None = None, tokenizer=None) -> pd.DataFrame:
    """Return one row per test option of the split ``seed``, in the evaluation records' order.

    Columns: task, task_index, test_idx, opt_idx, question_id, question, option, answer_index, is_answer (the
    dataset's answer), correct (the authors' text rule, as in the records), n_options, n_char, and n_tok when a
    tokenizer is given. Rows follow the records: tasks in order, questions by test_idx, options in question order.
    """
    rows = read_rows() if rows is None else rows
    records = []
    for task, (test, _) in split(rows, seed).items():
        task_index = paths.task_index(task)
        for test_idx, row in enumerate(test):
            answer = row["options"][row["answer_index"]]
            for opt_idx, option in enumerate(row["options"]):
                records.append((task, task_index, test_idx, opt_idx, row["question_id"], row["question"], option,
                                row["answer_index"], opt_idx == row["answer_index"],
                                option.strip().lower() == answer.strip().lower(), len(row["options"]), len(option)))
    table = pd.DataFrame.from_records(records, columns=[
        "task", "task_index", "test_idx", "opt_idx", "question_id", "question", "option", "answer_index",
        "is_answer", "correct", "n_options", "n_char"])
    if tokenizer is not None:
        table["n_tok"] = np.asarray(token_lengths(table["option"].tolist(), tokenizer), dtype=np.int32)
    return table


def repeats_table(seed: int = 0, rows: list[dict] | None = None) -> pd.DataFrame:
    """Return one row per test question whose text repeats a training question of the same category.

    Two question texts match when they are equal after ``str.strip``. Columns: task, task_index, test_idx,
    question_id, train_question_ids (the matching training questions), same_question (always True),
    same_answer (a matching training question has the same answer text, ``options[answer_index]``, after strip),
    verbatim (a training question has exactly the same text), verbatim_same_answer (exactly the same question and
    answer text). Rows are in task and test_idx order (the default split is read once and cached).
    """
    if rows is None:
        return _default_repeats(seed).copy()
    columns = ["task", "task_index", "test_idx", "question_id", "train_question_ids", "same_question",
               "same_answer", "verbatim", "verbatim_same_answer"]
    out = []
    for task, (test, train) in split(rows, seed).items():
        by_text: dict[str, list[dict]] = {}
        for row in train:
            by_text.setdefault(row["question"].strip(), []).append(row)
        for test_idx, row in enumerate(test):
            twins = by_text.get(row["question"].strip(), [])
            if not twins:
                continue
            answer = row["options"][row["answer_index"]]
            verbatim = [twin for twin in twins if twin["question"] == row["question"]]
            out.append((task, paths.task_index(task), test_idx, row["question_id"],
                        [twin["question_id"] for twin in twins], True,
                        any(twin["options"][twin["answer_index"]].strip() == answer.strip() for twin in twins),
                        bool(verbatim), any(twin["options"][twin["answer_index"]] == answer for twin in verbatim)))
    return pd.DataFrame.from_records(out, columns=columns)


@functools.lru_cache(maxsize=4)
def _default_repeats(seed: int) -> pd.DataFrame:
    """``repeats_table`` of the default parquet, cached."""
    return repeats_table(seed, read_rows())


def repeated_test_keys(subset: str = "repeats", seed: int = 0, rows: list[dict] | None = None) -> pd.MultiIndex:
    """Return the test questions of a repeat subset (``REPEAT_SUBSETS``) as (eval_task, test_idx) keys.

    ``eval_task`` is the task index and ``test_idx`` the question's position in its category's test list, the keys
    of the evaluation records. The default subset, ``repeats``, has 92 questions on the seed-0 split.
    """
    if subset not in REPEAT_SUBSETS:
        raise ValueError(f"unknown repeat subset {subset!r} (one of {', '.join(REPEAT_SUBSETS)})")
    table = repeats_table(seed, rows)
    chosen = table[table[REPEAT_SUBSETS[subset]].astype(bool)]
    return pd.MultiIndex.from_arrays([chosen["task_index"].astype(int).to_numpy(),
                                      chosen["test_idx"].astype(int).to_numpy()], names=["eval_task", "test_idx"])


def repeat_counts(seed: int = 0, rows: list[dict] | None = None) -> dict[str, dict]:
    """Return, per repeat subset, the number of test questions and their count per category (categories with any)."""
    table = repeats_table(seed, rows)
    out = {}
    for subset, column in REPEAT_SUBSETS.items():
        chosen = table[table[column].astype(bool)]
        per_task = chosen.groupby("task", sort=False).size()
        out[subset] = {"n": len(chosen), "per_task": {task: int(per_task[task]) for task in paths.TASKS
                                                      if task in per_task.index}}
    return out
