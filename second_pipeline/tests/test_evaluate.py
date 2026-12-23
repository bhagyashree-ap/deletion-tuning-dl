"""Tests for dmask.evaluate: the engine reproduces the authors' eval_mmlu_pro exactly; masks; the eval-only CLI."""

import json
import os
from functools import partial
from types import SimpleNamespace

import apply_mask
import evaluate_sft
import numpy as np
import pytest
import sft_data
import torch

from dmask import data, evaluate, masks, paths, records

# A few questions per task, with the seed-0 test questions whose options repeat (case-insensitively):
# biology 20 and 87 (8 of 9 and 9 of 10 options count as correct), philosophy 85 (a wrong option repeated).
CASES = {"biology": (0, 1, 2, 20, 87), "philosophy": (0, 1, 85), "psychology": (0, 1, 2)}


@pytest.fixture(scope="module")
def variant_samples(splits) -> dict[str, list[dict]]:
    """All evaluation samples of every variant."""
    return {variant: data.eval_samples(splits, variant) for variant in data.VARIANTS}


@pytest.fixture(scope="module")
def evaluator(tiny_model_dir, accelerator, tokenizer) -> evaluate.Evaluator:
    """An evaluator on the tiny model."""
    return evaluate.Evaluator(str(tiny_model_dir), accelerator, tokenizer.pad_token_id)


def case_samples(samples: list[dict], task: str) -> list[dict]:
    """The samples of one task's selected questions (CASES), in data order."""
    return [d for d in data.task_samples(samples, task) if d["test_idx"] in CASES[task]]


def test_duplicate_option_cases_are_in_the_split(variant_samples):
    for task, test_idx in (("biology", 20), ("biology", 87), ("philosophy", 85)):
        options = [d["option"].strip().lower() for d in data.task_samples(variant_samples["plain"], task)
                   if d["test_idx"] == test_idx]
        assert len(set(options)) < len(options)


@pytest.mark.parametrize("variant", data.VARIANTS)
def test_engine_equals_the_authors_eval(variant, variant_samples, evaluator, accelerator, tokenizer):
    for task in CASES:
        samples = case_samples(variant_samples[variant], task)
        rec = evaluator.score(samples, mask_task=records.NO_MASK)
        theirs, their_losses = evaluate.authors_eval(evaluator.model, samples, accelerator, tokenizer.pad_token_id)
        assert records.accuracy(rec) == {(records.NO_MASK, paths.task_index(task)): theirs}
        assert rec["loss"].tolist() == their_losses  # every option's loss, bit for bit
        assert rec["test_idx"].tolist() == [d["test_idx"] for d in samples]
        assert rec["opt_idx"].tolist() == [d["opt_idx"] for d in samples]
        assert rec["correct"].tolist() == [records.is_correct(d["option"], d["correct_option"]) for d in samples]
        assert rec["n_tok"].tolist() == [int((d["label_ids"] != -100).sum()) for d in samples]
        assert set(rec["eval_task"].tolist()) == {paths.task_index(task)}


def test_the_reference_is_the_authors_eval_unchanged(variant_samples, evaluator, accelerator, tokenizer):
    samples = case_samples(variant_samples["plain"], "biology")
    original = evaluate_sft.answer_loss
    accuracy, losses = evaluate.authors_eval(evaluator.model, samples, accelerator, tokenizer.pad_token_id)
    assert evaluate_sft.answer_loss is original  # the recording wrapper is removed again
    collate = partial(sft_data.collate_mmlu_pro_test, pad_token_id=tokenizer.pad_token_id)
    with torch.no_grad():
        assert accuracy == evaluate_sft.eval_mmlu_pro(model=evaluator.model, data=samples, collate_fn=collate,
                                                      accelerator=accelerator)
    assert len(losses) == len(samples)


class NextTokenOracle(torch.nn.Module):
    """A stand-in model whose logits put all probability on the actual next token: every loss is exactly 0."""

    def forward(self, input_ids, attention_mask):
        logits = torch.full((*input_ids.shape, 128256), -1e4)
        logits[:, :-1].scatter_(2, input_ids[:, 1:].unsqueeze(2), 0.0)
        return SimpleNamespace(logits=logits)


def test_tied_losses_choose_the_first_option_as_the_authors(variant_samples, accelerator, tokenizer):
    model = NextTokenOracle()
    for task in CASES:
        samples = case_samples(variant_samples["plain"], task)
        rec = evaluate.score_options(model, samples, accelerator, tokenizer.pad_token_id, mask_task=2)
        assert set(rec["loss"].tolist()) == {0.0}  # every option of every question ties
        theirs, _ = evaluate.authors_eval(model, samples, accelerator, tokenizer.pad_token_id)
        first_correct = [records.is_correct(d["option"], d["correct_option"]) for d in samples if d["opt_idx"] == 0]
        assert records.accuracy(rec) == {(2, paths.task_index(task)): theirs}
        assert theirs == 100 * sum(first_correct) / len(first_correct)


def test_tf32_is_off_while_scoring_and_restored(variant_samples, evaluator):
    seen = []
    hook = evaluator.model.register_forward_pre_hook(
        lambda module, args: seen.append(torch.backends.cuda.matmul.allow_tf32))
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        evaluator.score(case_samples(variant_samples["plain"], "psychology"), mask_task=records.NO_MASK)
        assert seen and not any(seen)
        assert torch.backends.cuda.matmul.allow_tf32
    finally:
        hook.remove()
        torch.backends.cuda.matmul.allow_tf32 = previous


def random_gate_masks(model: torch.nn.Module, fraction: float, seed: int) -> dict[str, torch.Tensor]:
    """A random KEEP mask over the model's gate_proj weights, deleting about ``fraction`` of them."""
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.rand(p.shape, generator=generator) >= fraction
            for name, p in model.named_parameters() if evaluate.is_gate_weight(name)}


def test_use_mask_equals_the_authors_restore_then_apply(tiny_model_dir, accelerator, evaluator):
    theirs = evaluate_sft.load_model(path=str(tiny_model_dir), accelerator=accelerator)
    base_state = {k: v.clone() for k, v in theirs.state_dict().items()}
    for seed in (0, 1):  # two masks in a row: the second must start from the base weights again
        keep = random_gate_masks(theirs, fraction=0.3, seed=seed)
        deleted = evaluator.use_mask(keep)
        theirs.load_state_dict(base_state)
        assert deleted == apply_mask.apply_mask(model=theirs, masks=keep) == masks.count_deleted(keep)
        ours = evaluator.model.state_dict()
        assert all(torch.equal(ours[k], v) for k, v in theirs.state_dict().items())
    assert evaluator.use_mask(None) == 0
    assert all(torch.equal(evaluator.model.state_dict()[k], v) for k, v in base_state.items())


def test_use_weights_loads_a_bf16_copy(tiny_model_dir, accelerator, tokenizer):
    evaluator = evaluate.Evaluator(str(tiny_model_dir), accelerator, tokenizer.pad_token_id)
    trained = {k: v.float() + 0.001 for k, v in evaluator.model.state_dict().items()}
    evaluator.use_weights(trained)
    assert all(torch.equal(evaluator.model.state_dict()[k], v.to(torch.bfloat16)) for k, v in trained.items())
    with pytest.raises(AssertionError):
        evaluator.use_mask(None)


def test_eval_cli_base(run_cli, tiny_model_dir, tmp_path, variant_samples, evaluator, accelerator, tokenizer):
    out = tmp_path / "base"
    run_cli("evaluate", "--out", out, "--what", "base", "--variants", "plain,null,bos,bos_null",
            "--tasks", "other,psychology", "--limit_per_task", 2, "--model_path", tiny_model_dir,
            "--mixed_precision", "no")
    summary = json.loads((out / "summary.json").read_text())
    run = json.loads((out / "run.json").read_text())
    assert run["complete"] and run["mixed_precision"] == "no"
    result = summary["results"]["base"]
    assert set(result) == {"plain", "null", "bos", "bos_null", "pmi", "bos_pmi"}
    for variant in data.VARIANTS:
        rec, meta = records.load(str(out / "eval" / "base"), variant)
        assert meta["variant"] == variant and meta["what"] == "base"
        assert set(rec["mask_task"].tolist()) == {records.NO_MASK}
        acc = records.accuracy(rec)
        assert result[variant]["per_task"] == records.per_task(acc)
        assert result[variant]["mean"] == records.macro_mean(acc)
    # The subprocess's scores equal the authors' evaluation of the same samples in this process.
    plain, _ = records.load(str(out / "eval" / "base"), "plain")
    for task in ("other", "psychology"):
        samples = data.task_samples(data.first_questions(variant_samples["plain"], 2), task)
        theirs, their_losses = evaluate.authors_eval(evaluator.model, samples, accelerator, tokenizer.pad_token_id)
        assert result["plain"]["per_task"][task] == theirs
        assert plain["loss"][plain["eval_task"] == paths.task_index(task)].tolist() == their_losses


def test_eval_cli_masks_all_pairs_and_transforms(run_cli, tiny_model_dir, tmp_path, evaluator):
    tasks = ["other", "philosophy", "psychology"]
    root = tmp_path / "masks"
    task_masks = {task: random_gate_masks(evaluator.model, fraction=0.2, seed=i) for i, task in enumerate(tasks)}
    for task, keep in task_masks.items():
        masks.save(keep, masks.task_mask_dir(str(root), task))
    out = tmp_path / "out"
    run_cli("evaluate", "--out", out, "--what", "masks", "--mask_root", f"{root}=rand", "--pairs", "all",
            "--transforms", "none,core_only,tail_only,half,random_count", "--variants", "plain",
            "--tasks", ",".join(tasks), "--limit_per_task", 1, "--model_path", tiny_model_dir,
            "--mixed_precision", "no")
    summary = json.loads((out / "summary.json").read_text())
    names = ["rand", "rand/core_only", "rand/tail_only", "rand/half", "rand/random_count"]
    assert list(summary["results"]) == names
    for name in names:
        result = summary["results"][name]["plain"]
        assert np.array(result["matrix"]).shape == (3, 3)
        rec, meta = records.load(str(out / "eval" / name), "plain")
        index = [paths.task_index(t) for t in tasks]
        pairs = {(m, e) for m, e in zip(rec["mask_task"].tolist(), rec["eval_task"].tolist())}
        assert pairs == {(m, e) for m in index for e in index}
        acc = records.accuracy(rec)
        assert result["matrix"] == [[acc[(m, e)] for e in index] for m in index]  # rows = mask task
        assert result["per_task"] == {t: acc[(i, i)] for t, i in zip(tasks, index)}
        assert meta["transform"] == (name.split("/")[1] if "/" in name else "none")
    # Deleted weights per setting: core = deleted by all three masks.
    core = masks.core_deletions(task_masks.values())
    n_core = sum(int(c.sum()) for c in core.values())
    deleted = {s["name"]: s["deleted_weights"] for s in json.loads((out / "run.json").read_text())["settings"]}
    for task, keep in task_masks.items():
        n = masks.count_deleted(keep)
        assert deleted["rand"][task] == deleted["rand/random_count"][task] == n
        assert deleted["rand/core_only"][task] == n_core
        assert deleted["rand/tail_only"][task] == n - n_core
        assert deleted["rand/half"][task] == sum(int((~k).sum()) // 2 for k in keep.values())


@pytest.mark.skipif(not os.path.exists(os.path.join(paths.default_model_path(), ".complete")),
                    reason="the real model is not assembled (python -m dmask.fetch)")
def test_engine_equals_the_authors_eval_on_the_real_model(variant_samples, accelerator, tokenizer):
    """The real 1B model on the CPU (about 30 s): 2 questions of 3 tasks, every loss as the authors' eval."""
    model_path = paths.default_model_path()
    evaluator = evaluate.Evaluator(model_path, accelerator, tokenizer.pad_token_id)
    plain = data.first_questions(variant_samples["plain"], 2)
    try:
        for task in ("other", "philosophy", "psychology"):  # the tasks with the shortest questions
            samples = data.task_samples(plain, task)
            rec = evaluator.score(samples, mask_task=records.NO_MASK)
            theirs, their_losses = evaluate.authors_eval(evaluator.model, samples, accelerator,
                                                         tokenizer.pad_token_id)
            assert rec["loss"].tolist() == their_losses
            assert records.accuracy(rec) == {(records.NO_MASK, paths.task_index(task)): theirs}
            assert 0.0 < rec["loss"].min() and rec["loss"].max() < 20.0  # a trained model, not random logits
    finally:
        accelerator.free_memory()  # the session accelerator would otherwise keep the 1B model alive
