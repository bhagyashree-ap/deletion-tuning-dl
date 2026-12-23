"""Tests for dmask.records: storage, and accuracy identical to the authors' eval_mmlu_pro."""

import random
from types import SimpleNamespace
from unittest import mock

import evaluate_sft
import numpy as np
import pytest
import torch

from dmask import paths, records


def synthetic_questions(seed: int, n_questions: int = 300) -> list[dict]:
    """Option samples with tie-prone losses (a few distinct values, some NaN) and duplicate options."""
    rng = random.Random(seed)
    samples = []
    for test_idx in range(n_questions):
        options = [rng.choice(["A", "a ", "B", "b", "C", " c", "D"]) for _ in range(rng.randint(3, 10))]
        correct_option = rng.choice(options)
        for opt_idx, option in enumerate(options):
            loss = rng.choice([1.0, 1.5, 2.0, 2.0, 2.5, float("nan")] if rng.random() < 0.05 else [1.0, 1.5, 2.0])
            samples.append({"test_idx": test_idx, "opt_idx": opt_idx, "option": option,
                            "correct_option": correct_option, "loss": loss})
    return samples


def authors_accuracy(samples: list[dict]) -> float:
    """Run the authors' eval_mmlu_pro on the samples, with answer_loss replaced by the samples' preset losses."""
    losses = iter([d["loss"] for d in samples])

    def preset_loss(logits, label_ids):
        return torch.tensor([next(losses) for _ in range(len(label_ids))], dtype=torch.float32)

    def collate(batch):
        zeros = torch.zeros(len(batch), 1, dtype=torch.long)
        return {"input_ids": zeros, "attention_mask": zeros, "label_ids": zeros,
                "test_idx": [d["test_idx"] for d in batch], "option": [d["option"] for d in batch],
                "correct_option": [d["correct_option"] for d in batch]}

    def model(input_ids, attention_mask):
        return SimpleNamespace(logits=torch.zeros(len(input_ids), 1, 1))

    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=mock.MagicMock())
    with mock.patch.object(evaluate_sft, "answer_loss", preset_loss):
        return evaluate_sft.eval_mmlu_pro(model=model, data=samples, collate_fn=collate, accelerator=accelerator)


def to_records(samples: list[dict], mask_task: int = 3, eval_task: int = 5) -> dict[str, np.ndarray]:
    """Records of synthetic option samples."""
    return records.from_rows({
        "mask_task": [mask_task] * len(samples), "eval_task": [eval_task] * len(samples),
        "test_idx": [d["test_idx"] for d in samples], "opt_idx": [d["opt_idx"] for d in samples],
        "correct": [records.is_correct(d["option"], d["correct_option"]) for d in samples],
        "loss": [d["loss"] for d in samples], "n_tok": [1] * len(samples)})


@pytest.mark.parametrize("seed", range(5))
def test_accuracy_equals_the_authors_with_ties_duplicates_and_nan(seed):
    samples = synthetic_questions(seed)
    assert records.accuracy(to_records(samples)) == {(3, 5): authors_accuracy(samples)}


def test_first_strict_minimum_wins():
    samples = [  # question 0: tie between options 1 and 2 -> option 1; question 1: NaN first -> NaN option wins
        {"test_idx": 0, "opt_idx": 0, "option": "x", "correct_option": "y", "loss": 2.0},
        {"test_idx": 0, "opt_idx": 1, "option": "y", "correct_option": "y", "loss": 1.0},
        {"test_idx": 0, "opt_idx": 2, "option": "z", "correct_option": "y", "loss": 1.0},
        {"test_idx": 1, "opt_idx": 0, "option": "x", "correct_option": "x", "loss": float("nan")},
        {"test_idx": 1, "opt_idx": 1, "option": "y", "correct_option": "x", "loss": 0.5},
    ]
    rec = to_records(samples)
    assert records.chosen_rows(rec) == [1, 3]
    assert records.accuracy(rec) == {(3, 5): 100.0} == {(3, 5): authors_accuracy(samples)}


def test_duplicate_options_follow_the_authors_rule():
    assert records.is_correct(" Paris", "paris ")
    assert not records.is_correct("Paris", "Lyon")


def test_accuracy_groups_by_mask_and_eval_task():
    a, b = synthetic_questions(1, 50), synthetic_questions(2, 70)
    rec = records.concat([to_records(a, mask_task=0, eval_task=0), to_records(b, mask_task=0, eval_task=1),
                          to_records(b, mask_task=1, eval_task=1)])
    acc = records.accuracy(rec)
    assert acc == {(0, 0): authors_accuracy(a), (0, 1): authors_accuracy(b), (1, 1): authors_accuracy(b)}
    own = {key: value for key, value in acc.items() if key in ((0, 0), (1, 1))}
    assert records.macro_mean(own) == (authors_accuracy(a) + authors_accuracy(b)) / 2
    assert list(records.per_task(own)) == [paths.TASKS[0], paths.TASKS[1]]
    with pytest.raises(AssertionError):
        records.macro_mean(acc)  # two accuracies for eval task 1


def test_save_and_load_keep_types_and_values(tmp_path):
    rec = to_records(synthetic_questions(3, 20))
    records.save(rec, str(tmp_path / "eval"), "plain", {"model_path": "m", "label": "x"})
    loaded, meta = records.load(str(tmp_path / "eval"), "plain")
    for name, dtype in records.COLUMNS.items():
        assert loaded[name].dtype == dtype
        np.testing.assert_array_equal(loaded[name], rec[name])
    assert meta["variant"] == "plain" and meta["tasks"] == list(paths.TASKS)
    assert meta["rows"] == len(rec["loss"]) and meta["label"] == "x"
    assert sorted(p.name for p in (tmp_path / "eval").iterdir()) == ["plain.json", "plain.npz"]


def test_option_only_and_pmi_scoring():
    def rec(losses, n_tok):
        return records.from_rows({"mask_task": [0] * 3, "eval_task": [0] * 3, "test_idx": [0] * 3,
                                  "opt_idx": [0, 1, 2], "correct": [False, True, False], "loss": losses,
                                  "n_tok": n_tok})

    plain = rec([2.0, 2.5, 3.0], [2, 2, 2])  # -log P(option | question): 4, 5, 6 -> option 0 (wrong)
    null = rec([2.0, 4.0, 3.0], [2, 2, 2])   # -log P(option): 4, 8, 6 -> option 0 (wrong)
    assert records.accuracy(plain) == {(0, 0): 0.0}
    assert records.option_only_accuracy(null) == {(0, 0): 0.0}
    # PMI: 4-4=0, 5-8=-3, 6-6=0 -> option 1 (correct).
    assert records.pmi_accuracy(plain, null) == {(0, 0): 100.0}
    shifted = dict(null, opt_idx=np.array([1, 2, 3], dtype=np.int16))
    with pytest.raises(ValueError):
        records.pmi_accuracy(plain, shifted)
