"""Tests for dmask.smoke: the CPU version of the GPU smoke test passes end to end, and its checks can fail."""

import argparse
import json

import numpy as np
import pytest
import torch

from dmask import data, masks, paths, records, smoke


def test_cpu_smoke_test_passes(run_cli, tiny_model_dir, tmp_path):
    result = run_cli("smoke", "--out", tmp_path, "--model_path", tiny_model_dir, "--cpu_test")
    report = json.loads((tmp_path / "smoke.json").read_text())
    steps = [name for name, _ in smoke.STEPS]
    assert list(report) == ["args", "size", *steps, "seconds", "ok"]
    failed = {name: report[name].get("error") or report[name]["checks"] for name in steps if not report[name]["ok"]}
    assert report["ok"] is True, failed
    assert "SMOKE OK" in result.stdout
    for name in steps:
        assert report[name]["checks"] and all(report[name]["checks"].values()), name

    assert report["loads"]["split"]["test_samples"] == 28525
    assert set(report["init"]["variants"]) == {name for name, _, _ in smoke.INIT_CASES}
    assert report["init"]["variants"]["keep_all"]["deleted"] == 0
    for method in ("train_dt", "train_fft"):
        assert report[method]["steps"] == len(report[method]["ce_loss"]) == smoke.CPU_TEST_SIZE.train_steps
        assert max(report[method]["batch_tokens"]) <= smoke.CPU_TEST_SIZE.max_train_tokens
    assert set(report["masks_and_eval"]["variants"]) == set(data.VARIANTS)
    task = report["masks_and_eval"]["mask_task"]
    saved_mask = masks.load(str(tmp_path / "mask_roundtrip" / paths.task_folder(task)))
    assert masks.count_deleted(saved_mask) == report["masks_and_eval"]["mask_deleted"] > 0
    rec, meta = records.load(str(tmp_path / "eval"), "plain")
    assert set(rec["eval_task"].tolist()) == set(range(len(paths.TASKS)))
    assert meta["variant"] == "plain"


def fake_step(checks: dict, store: dict | None = None, needs: str | None = None):
    """Return a smoke step that records a measurement and the given checks, stores values, or needs one."""
    def step(args, size, state, result):
        result["measured"] = 1
        if needs is not None:
            smoke.need(state, needs)
        state.update(store or {})
        result["checks"].update(checks)
    return step


def test_a_failed_check_or_an_error_fails_the_run_and_the_next_steps_still_run(tmp_path):
    steps = (
        ("passes", fake_step({"fine": True}, store={"value": 1})),
        ("fails_a_check", fake_step({"fine": True, "broken": False})),
        ("raises", fake_step({}, needs="missing")),
        ("uses_the_first", fake_step({"fine": True}, needs="value")),
    )
    report = smoke.run_steps(steps, argparse.Namespace(out=str(tmp_path)), smoke.CPU_TEST_SIZE,
                             str(tmp_path / "smoke.json"))
    assert [report[name]["ok"] for name, _ in steps] == [True, False, False, True]
    assert report["ok"] is False
    assert report["raises"]["measured"] == 1  # what a step measured before failing is kept
    assert "needs 'missing' from an earlier step" in report["raises"]["error"]
    assert json.loads((tmp_path / "smoke.json").read_text())["ok"] is False


@pytest.mark.parametrize("passed, exit_code", [(True, 0), (False, 1)])
def test_exit_code(monkeypatch, tmp_path, passed, exit_code):
    monkeypatch.setattr(smoke, "STEPS", (("only", fake_step({"check": passed})),))
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        assert smoke.main(["--out", str(tmp_path)]) == exit_code
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32  # main turns TF32 on, as training does


def test_biggest_batch_is_the_longest_samples_of_one_task(splits):
    lengths = {task: sorted((len(s["input_ids"]) for s in data.train_set(splits, task)), reverse=True)
               for task in paths.TASKS}
    task, batch = smoke.biggest_batch(splits, batch_size=4, max_tokens=None)
    assert [len(s["input_ids"]) for s in batch] == lengths[task][:4]
    assert lengths[task][0] == max(task_lengths[0] for task_lengths in lengths.values())
    _, short_batch = smoke.biggest_batch(splits, batch_size=4, max_tokens=64)
    assert [len(s["input_ids"]) for s in short_batch] == [64] * 4


def test_record_checks_find_problems(splits):
    samples = data.first_questions(data.task_samples(data.eval_samples(splits, "plain"), "biology"), 2)
    n = len(samples)
    rec = records.from_rows({
        "mask_task": [records.NO_MASK] * n, "eval_task": [0] * n, "test_idx": [d["test_idx"] for d in samples],
        "opt_idx": [d["opt_idx"] for d in samples],
        "correct": [records.is_correct(d["option"], d["correct_option"]) for d in samples],
        "loss": [1.0] * n, "n_tok": [int((d["label_ids"] != -100).sum()) for d in samples],
    })
    assert smoke.schema_problems(rec, samples, records.NO_MASK) == []
    assert smoke.direct_accuracy(rec) == records.accuracy(rec)  # all tied: the first option of each question wins

    broken = {name: column.copy() for name, column in rec.items()}
    broken["opt_idx"][1] += 1
    broken["loss"][0] = np.nan
    broken["correct"][:] = False
    assert smoke.schema_problems(broken, samples, records.NO_MASK) == [
        "opt_idx differs from the samples", "correct differs from the samples", "a loss is not finite and >= 0",
        "a question without a correct option"]
    assert smoke.schema_problems(rec, samples[1:], records.NO_MASK) == [f"{n} rows for {n - 1} samples"]
