"""Per-option evaluation records, and the accuracies computed from them.

A record set (one evaluation variant) is a dict of equal-length numpy columns with one row per scored option:

    mask_task  int16    task index of the mask (DT) or fine-tuned model (FFT) evaluated; -1 = the base model
    eval_task  int16    task index of the question
    test_idx   int32    the question's index in its task's test split (the authors' test_idx)
    opt_idx    int16    the option's position among the question's options
    correct    bool     the option counts as correct: option.strip().lower() == correct_option.strip().lower()
    loss       float32  mean cross-entropy over the option's tokens, exactly as the authors' answer_loss returns it
    n_tok      int32    number of option tokens averaged over (loss * n_tok = -log P(option | prompt))

Rows stay in data order: within one (mask_task, eval_task) block, questions in the order of the authors' test split
and options in question order. On disk: ``<variant>.npz`` holds the columns and ``<variant>.json`` the variant, the
task list (to decode the indices) and the model/mask provenance.

Accuracy is the authors' (deleting-weights, ``src/evaluate_sft.py``, ``eval_mmlu_pro``): for each question, the first
option in data order with the strictly lowest loss is chosen (their ``loss < best`` rule), and the accuracy is the
percentage of questions whose chosen option is correct. Duplicate options make several options correct. The paper's
metric is the mean of the 14 per-task accuracies.
"""

import json
import os

import numpy as np

from dmask import paths

COLUMNS: dict[str, type] = {
    "mask_task": np.int16,
    "eval_task": np.int16,
    "test_idx": np.int32,
    "opt_idx": np.int16,
    "correct": np.bool_,
    "loss": np.float32,
    "n_tok": np.int32,
}
NO_MASK = -1


def is_correct(option: str, correct_option: str) -> bool:
    """Return the authors' correctness rule: the option equals the correct one after ``strip().lower()``."""
    return option.strip().lower() == correct_option.strip().lower()


def from_rows(rows: dict[str, list]) -> dict[str, np.ndarray]:
    """Return typed record columns from per-column lists of values."""
    assert set(rows) == set(COLUMNS), sorted(rows)
    return {name: np.asarray(rows[name], dtype=dtype) for name, dtype in COLUMNS.items()}


def concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate record sets row-wise (no parts: an empty record set)."""
    return {name: np.concatenate([p[name] for p in parts]) if parts else np.zeros(0, dtype=dtype)
            for name, dtype in COLUMNS.items()}


def write_json(path: str, obj) -> None:
    """Write JSON atomically (temporary file, then rename), so a killed job never leaves a truncated file.

    Absolute paths are written without the user's login name (``paths.public``), as run files may be published.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(paths.public(obj), f, indent=2)
    os.replace(tmp, path)


def save(rec: dict[str, np.ndarray], out_dir: str, variant: str, meta: dict) -> None:
    """Write ``<out_dir>/<variant>.npz`` (atomically) and its sidecar ``<variant>.json`` (variant, tasks, meta)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{variant}.npz")
    with open(f"{path}.tmp", "wb") as f:
        np.savez(f, **{name: np.asarray(rec[name], dtype=dtype) for name, dtype in COLUMNS.items()})
    os.replace(f"{path}.tmp", path)
    write_json(os.path.join(out_dir, f"{variant}.json"),
               {"variant": variant, "tasks": list(paths.TASKS), "rows": int(len(rec["loss"])), **meta})


def load(out_dir: str, variant: str) -> tuple[dict[str, np.ndarray], dict]:
    """Read the records of one variant and their sidecar from ``out_dir``."""
    with np.load(os.path.join(out_dir, f"{variant}.npz")) as f:
        rec = {name: f[name] for name in COLUMNS}
    with open(os.path.join(out_dir, f"{variant}.json")) as f:
        meta = json.load(f)
    return rec, meta


def chosen_rows(rec: dict[str, np.ndarray], score: np.ndarray | None = None) -> list[int]:
    """Return the row of each question's chosen option, questions in order of first appearance.

    The chosen option is the first one in data order whose score is strictly lower than all earlier ones' (the
    authors' ``loss < best`` rule, NaN behaviour included). The score defaults to the loss; lower is better.
    """
    values = (rec["loss"] if score is None else score).tolist()
    questions = zip(rec["mask_task"].tolist(), rec["eval_task"].tolist(), rec["test_idx"].tolist())
    best: dict[tuple[int, int, int], int] = {}
    for row, question in enumerate(questions):
        if question not in best or values[row] < values[best[question]]:
            best[question] = row
    return list(best.values())


def accuracy(rec: dict[str, np.ndarray], score: np.ndarray | None = None) -> dict[tuple[int, int], float]:
    """Return the accuracy (%) per ``(mask_task, eval_task)``, choosing each question's option by ``score``.

    With the default score (the loss) this is the authors' ``eval_mmlu_pro``, computed the same way
    (``100 * correct / questions``), so the values are identical.
    """
    tally: dict[tuple[int, int], tuple[int, int]] = {}
    for row in chosen_rows(rec, score):
        key = (int(rec["mask_task"][row]), int(rec["eval_task"][row]))
        n_correct, n = tally.get(key, (0, 0))
        tally[key] = (n_correct + bool(rec["correct"][row]), n + 1)
    return {key: 100 * n_correct / n for key, (n_correct, n) in tally.items()}


def macro_mean(acc: dict[tuple[int, int], float]) -> float:
    """Return the mean over eval tasks (summed in task order, as the authors do) of one model's accuracies.

    With the 14 tasks this is the paper's metric. ``acc`` must hold one accuracy per eval task.
    """
    eval_tasks = [eval_task for _, eval_task in acc]
    assert len(set(eval_tasks)) == len(eval_tasks), "one accuracy per eval task expected"
    values = [acc[key] for key in sorted(acc, key=lambda key: key[1])]
    return sum(values) / len(values)


def per_task(acc: dict[tuple[int, int], float]) -> dict[str, float]:
    """Return ``{task name: accuracy}`` for accuracies with one entry per eval task, in task order."""
    return {paths.TASKS[eval_task]: acc[(mask_task, eval_task)]
            for mask_task, eval_task in sorted(acc, key=lambda key: key[1])}


def check_aligned(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    """Raise ValueError unless two record sets score the same options in the same row order."""
    for name in ("mask_task", "eval_task", "test_idx", "opt_idx", "correct"):
        if not np.array_equal(a[name], b[name]):
            raise ValueError(f"record sets are not aligned (column {name})")


def option_only_accuracy(null: dict[str, np.ndarray]) -> dict[tuple[int, int], float]:
    """Return the accuracy (%) when each question's option is chosen by its loss without the question.

    ``null`` holds the records of the ``null`` (or ``bos_null``) variant: how far a question-independent answer prior
    alone goes.
    """
    return accuracy(null)


def pmi_accuracy(plain: dict[str, np.ndarray], null: dict[str, np.ndarray]) -> dict[tuple[int, int], float]:
    """Return the accuracy (%) when options are chosen by pointwise mutual information with the question.

    The chosen option has the lowest ``loss * n_tok - loss_null * n_tok_null``, i.e. the highest
    ``log P(option | question) - log P(option)``; ``null`` must be aligned with ``plain`` row by row.
    """
    check_aligned(plain, null)
    score = plain["loss"].astype(np.float64) * plain["n_tok"] - null["loss"].astype(np.float64) * null["n_tok"]
    return accuracy(plain, score=score)
