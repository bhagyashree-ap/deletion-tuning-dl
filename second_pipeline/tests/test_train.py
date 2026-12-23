"""Tests for dmask.train: the training step equals the authors', data order, masks and in-process evaluation, CLI."""

import json
from functools import partial
from types import SimpleNamespace
from unittest import mock

import apply_mask
import evaluate_sft
import pytest
import sft_data
import torch
import train_sft
from learnable_sparsity.differentiable_mask import DifferentiableMask

from dmask import data, evaluate, init, masks, paths, records, train

TASK = "other"
ETA = 0.05  # a larger init_sparsity than the paper's, so the tiny model's Wanda prior deletes enough weights


def our_args(tmp_path, method: str, *extra: str) -> SimpleNamespace:
    """Training arguments as the CLI parses them (paper defaults), on the tiny model's scale."""
    return train.parse_args(["--out", str(tmp_path), "--method", method, "--train_steps", "6", "--limit_train", "8",
                             "--init_sparsity", str(ETA), "--save_mask_steps", "4", *extra])


@pytest.fixture(scope="module")
def train_set(splits) -> list[dict]:
    """Eight real training samples (two batches per epoch: six steps cross three epochs)."""
    return data.train_set(splits, TASK)[:8]


def authors_train(model, args, train_set, tokenizer, accelerator) -> None:
    """Run the authors' train_sft.train_task with our data order (its shuffled DataLoader gets our generator)."""
    their_args = SimpleNamespace(train_batch_size=args.batch_size, train_steps=args.train_steps, grad_accum_steps=1,
                                 fullparam=args.method == "fft", prior_strength=args.prior_strength,
                                 init_sparsity=args.init_sparsity, weight_reg=args.weight_reg,
                                 learning_rate=args.lr, weight_decay=args.weight_decay,
                                 max_grad_norm=args.max_grad_norm)
    real_loader = train_sft.DataLoader

    def loader_with_our_generator(*a, **kw):
        if kw.get("shuffle"):
            kw["generator"] = torch.Generator().manual_seed(1000 * args.data_seed + paths.task_index(TASK))
        return real_loader(*a, **kw)

    splits = SimpleNamespace(train_set=lambda task: train_set, tokenizer=tokenizer)
    with mock.patch.object(train_sft, "DataLoader", loader_with_our_generator):
        train_sft.train_task(args=their_args, task=TASK, splits=splits, model=model, accelerator=accelerator)


def our_train(model, args, train_set, tokenizer, accelerator) -> None:
    """Our per-task path: init (DT) and train from the current state."""
    if args.method == "dt":
        train.init_dt_task(model, args, TASK, train_set, tokenizer.pad_token_id, accelerator.device)
    loader = train.train_loader(train_set, args.batch_size, tokenizer.pad_token_id, args.data_seed,
                                paths.task_index(TASK))
    train.train_task(model, loader, args, accelerator, on_step=train.step_logger(model, args, TASK))


@pytest.mark.parametrize("method,extra", [("dt", ()), ("fft", ("--lr", "1e-4"))])
def test_training_equals_the_authors_train_task(method, extra, tmp_path, tiny_model_dir, train_set, tokenizer,
                                                accelerator):
    args = our_args(tmp_path, method, *extra)
    models = []
    for _ in range(2):
        model = train.load_train_model(str(tiny_model_dir), accelerator)
        train.prepare_method(model, args)
        models.append(model)
    theirs, ours = models
    before = {k: v.clone() for k, v in ours.state_dict().items()}
    authors_train(theirs, args, train_set, tokenizer, accelerator)
    our_train(ours, args, train_set, tokenizer, accelerator)
    after = ours.state_dict()
    trained = [k for k in after if not torch.equal(after[k], before[k])]
    assert trained and all(("diff_mask.gate" in k) == (method == "dt") for k in trained)
    assert all(torch.equal(v, after[k]) for k, v in theirs.state_dict().items()), "training differs from theirs"
    if method == "dt":
        for module in ours.modules():
            if isinstance(module, DifferentiableMask):
                assert module.current_step == args.train_steps


def batches(loader) -> list[list[int]]:
    """The input ids of two epochs of a loader, flattened per batch."""
    return [batch["input_ids"].flatten().tolist() for _ in range(2) for batch in loader]


def test_data_order_depends_only_on_data_seed_and_task(train_set, tokenizer, tiny_model_dir, accelerator):
    def order(data_seed, task_index):
        return batches(train.train_loader(train_set, 4, tokenizer.pad_token_id, data_seed, task_index))

    torch.manual_seed(0)
    reference = order(0, 3)
    torch.manual_seed(12345)  # a different global RNG state ...
    model = train.load_train_model(str(tiny_model_dir), accelerator)
    train.prepare_method(model, train.parse_args(["--out", "x", "--method", "dt", "--noise_seed", "7"]))
    assert order(0, 3) == reference  # ... and noise drawn in between change nothing
    assert order(1, 3) != reference
    assert order(0, 4) != reference
    assert len(reference) == 4 and reference[0] != reference[2]  # two epochs, reshuffled


def test_masks_saved_during_training_keep_the_train_mode(tmp_path, tiny_model_dir, train_set, tokenizer,
                                                         accelerator):
    args = our_args(tmp_path, "dt", "--save_mask_steps", "2,5")
    model = train.load_train_model(str(tiny_model_dir), accelerator)
    train.prepare_method(model, args)
    train.init_dt_task(model, args, TASK, train_set, tokenizer.pad_token_id, accelerator.device)
    logger = train.step_logger(model, args, TASK)
    saved_steps = []

    def checking_logger(step, ce_loss):
        modes = [m.training for m in model.modules()]
        expected = masks.from_logits(model)
        logger(step, ce_loss)
        assert model.training and [m.training for m in model.modules()] == modes
        if step in args.save_mask_steps:
            saved = masks.load(str(tmp_path / f"masks_step{step}" / paths.task_folder(TASK)))
            assert saved.keys() == expected.keys() and all(torch.equal(saved[k], expected[k]) for k in saved)
            saved_steps.append(step)

    loader = train.train_loader(train_set, args.batch_size, tokenizer.pad_token_id, 0, paths.task_index(TASK))
    train.train_task(model, loader, args, accelerator, on_step=checking_logger)
    assert saved_steps == [2, 5]


def test_restore_resets_weights_logits_and_schedule(tmp_path, tiny_model_dir, train_set, tokenizer, accelerator):
    args = our_args(tmp_path, "dt")
    model = train.load_train_model(str(tiny_model_dir), accelerator)
    train.prepare_method(model, args)
    initial = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    our_train(model, args, train_set, tokenizer, accelerator)
    train.restore_initial_state(model, initial)
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    assert all(m.current_step == 0 for m in model.modules() if isinstance(m, DifferentiableMask))
    assert not model.training


def test_an_unexpected_initial_sparsity_stops_the_run(tmp_path, tiny_model_dir, train_set, tokenizer, accelerator):
    args = our_args(tmp_path, "dt")
    model = train.load_train_model(str(tiny_model_dir), accelerator)
    train.prepare_method(model, args)
    with mock.patch.object(init, "expected_deleted", return_value=(0.0, 0.0)):
        with pytest.raises(RuntimeError, match="initial sparsity"):
            train.init_dt_task(model, args, TASK, train_set, tokenizer.pad_token_id, accelerator.device)


def test_fft_in_process_eval_equals_the_saved_bf16_model(tmp_path, tiny_model_dir, splits, train_set, tokenizer,
                                                          accelerator):
    args = our_args(tmp_path, "fft", "--lr", "1e-3", "--limit_eval_per_task", "2")
    model = train.load_train_model(str(tiny_model_dir), accelerator)
    train.prepare_method(model, args)
    initial = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    evaluator = evaluate.Evaluator(str(tiny_model_dir), accelerator, tokenizer.pad_token_id)
    samples = evaluate.samples_by_task(splits, ["plain", "null"], [TASK], limit_per_task=2)
    train.train_one_task(model, initial, train_set, TASK, args, accelerator, tokenizer.pad_token_id)
    result, ours = train.evaluate_one_task(model, evaluator, {v: s[TASK] for v, s in samples.items()}, TASK, args)

    # The authors save each FFT model in bf16 and evaluate it after reloading.
    bf16_state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(tmp_path / "saved", state_dict=bf16_state)
    reloaded = evaluate_sft.load_model(path=str(tmp_path / "saved"), accelerator=accelerator)
    assert all(torch.equal(v, evaluator.model.state_dict()[k]) for k, v in reloaded.state_dict().items())
    collate = partial(sft_data.collate_mmlu_pro_test, pad_token_id=tokenizer.pad_token_id)
    for variant, rec in ours.items():
        theirs = evaluate_sft.eval_mmlu_pro(model=reloaded, data=samples[variant][TASK], collate_fn=collate,
                                            accelerator=accelerator)
        assert result["accuracy"][variant] == theirs
        reloaded_rec = evaluate.score_options(reloaded, samples[variant][TASK], accelerator, tokenizer.pad_token_id,
                                              mask_task=paths.task_index(TASK))
        assert rec["loss"].tolist() == reloaded_rec["loss"].tolist()
    base = evaluate.Evaluator(str(tiny_model_dir), accelerator, tokenizer.pad_token_id)
    assert base.score(samples["plain"][TASK], 0)["loss"].tolist() != ours["plain"]["loss"].tolist()  # it trained


def test_train_cli_dt_end_to_end(run_cli, tmp_path, tiny_model_dir, splits, accelerator, tokenizer):
    out = tmp_path / "dt"
    tasks = ["other", "psychology"]
    result = run_cli("train", "--out", out, "--method", "dt", "--tasks", ",".join(tasks), "--train_steps", 10,
                     "--limit_train", 8, "--limit_eval_per_task", 2, "--save_mask_steps", 5,
                     "--init_sparsity", ETA, "--eval_variants", "plain,null", "--model_path", tiny_model_dir,
                     "--mixed_precision", "no")
    assert "mean  plain" in result.stdout
    run = json.loads((out / "run.json").read_text())
    assert run["complete"] and list(run["tasks"]) == tasks and run["args"]["lr"] == 5e-4
    assert set(run["mean_accuracy"]) == {"plain", "null"}
    for kind in ("masks", "masks_wanda", "masks_init", "masks_step5"):
        assert masks.tasks_under(str(out / kind)) == tasks, kind
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [(h["task"], h["step"]) for h in history] == [(t, 10) for t in tasks]
    assert all({"ce_loss", "sharpness", "sparsity"} <= set(h) for h in history)
    assert history[0]["sharpness"] == pytest.approx(100 + 900 * 9 / 10)  # the schedule at the 10th forward

    # In-process evaluation == the authors' evaluation of base model + saved final mask (their evaluate_sft path).
    base = evaluate_sft.load_model(path=str(tiny_model_dir), accelerator=accelerator)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    collate = partial(sft_data.collate_mmlu_pro_test, pad_token_id=tokenizer.pad_token_id)
    plain, meta = records.load(str(out / "eval"), "plain")
    assert meta["method"] == "dt"
    samples = data.first_questions(data.eval_samples(splits, "plain"), 2)
    for task in tasks:
        final = apply_mask.load_mask(str(out / "masks" / paths.task_folder(task)))
        assert run["tasks"][task]["final_sparsity"] == masks.deleted_fraction(final)
        assert run["tasks"][task]["initial"]["ok"]
        base.load_state_dict(base_state)
        apply_mask.apply_mask(model=base, masks=final)
        task_samples = data.task_samples(samples, task)
        theirs = evaluate_sft.eval_mmlu_pro(model=base, data=task_samples, collate_fn=collate, accelerator=accelerator)
        assert run["tasks"][task]["accuracy"]["plain"] == theirs
        index = paths.task_index(task)
        rows = plain["eval_task"] == index
        assert set(plain["mask_task"][rows].tolist()) == {index}
        assert plain["loss"][rows].tolist() == evaluate.score_options(
            base, task_samples, accelerator, tokenizer.pad_token_id, index)["loss"].tolist()


def test_train_cli_fft_end_to_end(run_cli, tmp_path, tiny_model_dir):
    out = tmp_path / "fft"
    run_cli("train", "--out", out, "--method", "fft", "--tasks", "psychology", "--train_steps", 10, "--lr", 1e-4,
            "--limit_train", 8, "--limit_eval_per_task", 2, "--eval_variants", "plain,bos",
            "--model_path", tiny_model_dir, "--mixed_precision", "no")
    run = json.loads((out / "run.json").read_text())
    assert run["complete"] and run["args"]["method"] == "fft"
    assert set(run["tasks"]["psychology"]["accuracy"]) == {"plain", "bos"}
    assert not (out / "masks").exists() and not (out / "masks_wanda").exists()
    plain, _ = records.load(str(out / "eval"), "plain")
    assert set(plain["mask_task"].tolist()) == {paths.task_index("psychology")}
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert history == [{"task": "psychology", "step": 10, "ce_loss": history[0]["ce_loss"]}]


def test_shuffled_questions_calibrate_wanda_on_the_plain_samples(tmp_path, tiny_model_dir, splits):
    """With --shuffle_questions, DT trains on the re-paired samples, but its Wanda prior comes from the plain ones."""
    task = "law"  # the length filter drops one of its training pairs
    calibrated, trained = [], []
    real_wanda, real_loader = init.wanda_deletions, train.train_loader

    def recording_wanda(model, train_set, *rest, **kwargs):
        calibrated.append(train_set)
        return real_wanda(model, train_set, *rest, **kwargs)

    def recording_loader(train_set, *rest, **kwargs):
        trained.append(train_set)
        return real_loader(train_set, *rest, **kwargs)

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        with mock.patch.object(data, "build_splits", return_value=splits), \
                mock.patch.object(init, "wanda_deletions", recording_wanda), \
                mock.patch.object(train, "train_loader", recording_loader):
            train.main(["--out", str(tmp_path), "--method", "dt", "--shuffle_questions", "--tasks", task,
                        "--train_steps", "2", "--limit_train", "8", "--init_sparsity", str(ETA),
                        "--save_mask_steps", "", "--limit_eval_per_task", "1", "--eval_variants", "plain",
                        "--model_path", str(tiny_model_dir), "--mixed_precision", "no"])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32  # main turns TF32 on, as training does

    def ids(samples):
        return [s["input_ids"].tolist() for s in samples]

    def answers(samples):
        return [s["label_ids"][s["label_ids"] != -100].tolist() for s in samples]

    plain = data.train_set(splits, task)[:8]
    shuffled = data.train_set(splits, task, shuffle_questions=True, shuffle_seed=0)[:8]
    assert len(calibrated) == len(trained) == 1
    assert ids(calibrated[0]) == ids(plain)
    assert ids(trained[0]) == ids(shuffled) and ids(shuffled) != ids(plain)
    assert answers(trained[0]) == answers(calibrated[0])  # the same answers, with other questions
    assert json.loads((tmp_path / "run.json").read_text())["complete"]
