"""The GPU smoke test (DESIGN.md section 8): the checks and measurements every later run relies on, in a few minutes.

    python -m dmask.smoke --out DIR [--cpu_test] [--model_path P] [--mmlu_parquet P] [--authors_masks P]

Writes ``DIR/smoke.json``, rewritten after every step so that a killed job keeps the finished steps. Each step's entry
holds its measurements, its named checks (``checks``: name -> passed), ``ok`` and ``seconds``, in this order:

1. ``environment``: versions, GPU name and memory, bf16 support; ``Accelerator(mixed_precision="bf16")`` is active
   (a matmul under its autocast returns bf16). This accelerator serves every later step.
2. ``loads``: offline loads of the tokenizer (BOS prepended, pad = eos, eos id), the model (16 gate_proj layers of
   [8192, 2048] in bf16), the MMLU-Pro parquet (12,032 rows, sha256, the paper's Table 9 split counts) and the
   authors' 14 released masks (decoded with their ``load_mask``: 16 keep masks of [8192, 2048], 0.70-1.00% deleted).
3. ``token_ids``: the tokenizer encodes every string of ``configs/token_ids.json`` to its expected ids.
4. ``init``: each initialisation variant (paper, wanda_nonoise, random_pos, keep_all, and paper with noise_std 0.005
   and 0.02) on the task with the longest training sample, after the authors' Wanda calibration on its first 64
   training samples: the initial hard sparsity is within its section-6 expectation (the mean soft mask is recorded);
   the paper's prior refuses noise-free logits.
5. ``train_dt`` and ``train_fft``: 20 DT optimizer steps from the paper's initialisation, then 20 FFT steps from a
   fresh model, on the 4 longest training samples of that task (the biggest padded batch of any task), with the
   training CLI's loop and defaults: seconds per step, peak GPU memory, losses. Models are freed in between.
6. ``masks_and_eval``: the evaluation engine scores the first 2 test questions of every task in each of the 4
   variants (record schema; ``records.accuracy`` equals a direct recomputation; records save and load); on the plain
   variant the authors' ``eval_mmlu_pro`` gives the same accuracy and every option's loss bit for bit. The trained DT
   mask survives the authors' save and load, is applied (exactly its deleted weights are zero) and removed (the base
   weights and losses come back). The throughput gives an estimate of a full evaluation's time.

``ok`` (last) is true only if every check passed, and the exit code is 0 only then. A step that raises is recorded
with its traceback next to what it had measured, and the later steps still run (those needing its results fail).

``--cpu_test`` runs the same code on a CPU with a tiny model (pass it with ``--model_path``; see tests/test_smoke.py):
no GPU required, 3 training steps on samples of at most 64 tokens, 16 calibration samples, 1 question per task, and
the model's layers checked against its own config. The tokenizer, parquet, masks and token ids are the real ones.
"""

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import set_seed

import sft_data
from learnable_sparsity.sparse_linear import extract_all_masks, save_mask

from dmask import data, evaluate, init, masks, paths, records, train

AUTHORS_MASK_DELETED = (0.0070, 0.0100)  # fraction of weights each released mask deletes (observed: 0.75-0.98%)
# Initialisations to check: (name, --init, --noise_std). The noise only applies to the paper's variant.
INIT_CASES = (
    ("paper", "paper", 0.01),
    ("wanda_nonoise", "wanda_nonoise", None),
    ("random_pos", "random_pos", None),
    ("keep_all", "keep_all", None),
    ("paper_noise0.005", "paper", 0.005),
    ("paper_noise0.02", "paper", 0.02),
)


@dataclass(frozen=True)
class Size:
    """How much work the smoke test does."""

    train_steps: int  # optimizer steps for DT and for FFT
    max_train_tokens: int | None  # only training samples up to this length form the batch (None: all)
    calibration_samples: int  # Wanda calibration samples for the init variants
    eval_questions: int  # test questions per task for the evaluation checks


GPU_SIZE = Size(train_steps=20, max_train_tokens=None, calibration_samples=64, eval_questions=2)
CPU_TEST_SIZE = Size(train_steps=3, max_train_tokens=64, calibration_samples=16, eval_questions=1)


def need(state: dict, key: str):
    """Return what an earlier step stored under ``key``; raise a clear error if that step failed before storing it."""
    if key not in state:
        raise RuntimeError(f"needs {key!r} from an earlier step, which failed")
    return state[key]


def training_args(args: argparse.Namespace, method: str, size: Size) -> argparse.Namespace:
    """Return the training CLI's arguments (its defaults: the paper's settings) with ``size.train_steps`` steps."""
    return train.parse_args(["--out", args.out, "--method", method, "--train_steps", str(size.train_steps),
                             "--model_path", args.model_path, "--mmlu_parquet", args.mmlu_parquet])


def synchronize() -> None:
    """Wait for the GPU's queued work (no-op on CPU), so that wall-clock times are right."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_models(accelerator: Accelerator) -> float | None:
    """Drop the accelerator's references to prepared models and collect them; return GPU memory still in use (GiB)."""
    accelerator.free_memory()
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else None


def biggest_batch(splits: sft_data.MMLUProSplits, batch_size: int,
                  max_tokens: int | None) -> tuple[str, list[dict]]:
    """Return the task with the longest training sample and its ``batch_size`` longest training samples.

    Batches never mix tasks, so this is the biggest padded training batch. Ties go to the larger total length, then
    to the first task. With ``max_tokens``, longer samples are left out (CPU test).
    """
    best_key, best = None, None
    for task in paths.TASKS:
        samples = [s for s in data.train_set(splits, task) if max_tokens is None or len(s["input_ids"]) <= max_tokens]
        longest = sorted(samples, key=lambda s: len(s["input_ids"]), reverse=True)[:batch_size]
        key = (len(longest[0]["input_ids"]), sum(len(s["input_ids"]) for s in longest))
        if best_key is None or key > best_key:
            best_key, best = key, (task, longest)
    return best


def set_initial_logits(model: nn.Module, targs: argparse.Namespace, variant: str, noise_std: float | None,
                       deletions: dict[str, torch.Tensor]) -> None:
    """Set the logits a DT run with ``--init variant --noise_std noise_std`` starts a task from (``dmask.init``)."""
    if variant == "paper":
        init.draw_noise(model, noise_seed=targs.noise_seed, noise_std=noise_std)
    else:
        init.clear_logits(model)
    init.set_task_logits(model, variant, deletions, prior_strength=targs.prior_strength,
                         const_shift=targs.const_shift, noise_seed=targs.noise_seed)


def timed_training(model: nn.Module, batch: list[dict], targs: argparse.Namespace, accelerator: Accelerator,
                   pad_token_id: int, task: str) -> dict:
    """Run the training CLI's loop (``train.train_task``) on one batch; return step times, peak memory and losses."""
    loader = train.train_loader(batch, targs.batch_size, pad_token_id, targs.data_seed, paths.task_index(task))
    step_ends, losses = [], []

    def on_step(step: int, ce_loss: torch.Tensor) -> None:
        """Record the step's loss and end time."""
        losses.append(ce_loss.item())
        synchronize()
        step_ends.append(time.perf_counter())

    evaluate.reset_peak_memory()
    synchronize()
    started = time.perf_counter()
    train.train_task(model, loader, targs, accelerator, on_step=on_step)
    seconds = np.diff([started, *step_ends])
    return {
        "steps": len(step_ends),
        "first_step_seconds": float(seconds[0]),
        "seconds_per_step": float(seconds[1:].mean() if len(seconds) > 1 else seconds[0]),  # after the first step
        "peak_gpu_memory_gb": evaluate.peak_memory_gb(),
        "ce_loss": losses,
    }


def schema_problems(rec: dict[str, np.ndarray], samples: list[dict], mask_task: int) -> list[str]:
    """Return what is wrong with the records scored from ``samples`` (in the same order); empty if nothing."""
    if list(rec) != list(records.COLUMNS) or any(rec[name].dtype != dtype for name, dtype in records.COLUMNS.items()):
        return ["columns or dtypes differ from records.COLUMNS"]
    if any(len(column) != len(samples) for column in rec.values()):
        return [f"{len(rec['loss'])} rows for {len(samples)} samples"]
    expected = {
        "mask_task": [mask_task] * len(samples),
        "eval_task": [paths.task_index(d["task"]) for d in samples],
        "test_idx": [d["test_idx"] for d in samples],
        "opt_idx": [d["opt_idx"] for d in samples],
        "correct": [records.is_correct(d["option"], d["correct_option"]) for d in samples],
        "n_tok": [int((d["label_ids"] != -100).sum()) for d in samples],
    }
    problems = [f"{name} differs from the samples" for name, values in expected.items() if rec[name].tolist() != values]
    if not (np.isfinite(rec["loss"]).all() and (rec["loss"] >= 0).all()):
        problems.append("a loss is not finite and >= 0")
    if (rec["n_tok"] < 1).any():
        problems.append("an option without tokens")
    questions = list(zip(rec["eval_task"].tolist(), rec["test_idx"].tolist()))
    if {q for q, correct in zip(questions, rec["correct"].tolist()) if correct} != set(questions):
        problems.append("a question without a correct option")
    return problems


def direct_accuracy(rec: dict[str, np.ndarray]) -> dict[tuple[int, int], float]:
    """Recompute ``records.accuracy`` independently, as a check.

    Per question, ``np.argmin`` over its option losses in data order picks an option (the first lowest wins, as in the
    authors' rule); the accuracy is the percentage of questions whose pick is correct.
    """
    out = {}
    for mask_task, eval_task in sorted(set(zip(rec["mask_task"].tolist(), rec["eval_task"].tolist()))):
        in_pair = (rec["mask_task"] == mask_task) & (rec["eval_task"] == eval_task)
        questions = np.unique(rec["test_idx"][in_pair])
        correct = 0
        for test_idx in questions:
            rows = np.flatnonzero(in_pair & (rec["test_idx"] == test_idx))
            correct += bool(rec["correct"][rows[np.argmin(rec["loss"][rows])]])
        out[(mask_task, eval_task)] = 100 * correct / len(questions)
    return out


def check_environment(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 1: versions, the GPU and its bf16 support, and the run's bf16 Accelerator."""
    cuda = torch.cuda.is_available()
    accelerator = Accelerator(mixed_precision="bf16")
    state["accelerator"] = accelerator
    x = torch.ones(8, 8, device=accelerator.device)
    with accelerator.autocast():
        matmul_dtype = (x @ x).dtype
    result.update(
        versions=paths.environment_info(),
        gpu_memory_gb=torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None,
        bf16_supported=torch.cuda.is_bf16_supported() if cuda else None,
        device=str(accelerator.device),
        mixed_precision=accelerator.mixed_precision,
        autocast_matmul_dtype=str(matmul_dtype),
        offline={name: os.environ.get(name) for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                                                         "TRANSFORMERS_OFFLINE")},
    )
    checks = result["checks"]
    checks["accelerator_bf16"] = accelerator.mixed_precision == "bf16"
    checks["autocast_bf16"] = matmul_dtype == torch.bfloat16
    if not args.cpu_test:
        checks["gpu"] = cuda and accelerator.device.type == "cuda"
        checks["gpu_bf16"] = bool(result["bf16_supported"])


def check_loads(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 2: the tokenizer, the model, the parquet and its split, and the authors' masks, from local files."""
    checks = result["checks"]
    tokenizer = data.load_tokenizer(args.model_path)  # also asserts that BOS is prepended
    state["tokenizer"] = tokenizer
    result["tokenizer"] = data.tokenizer_info(tokenizer)
    checks["tokenizer_bos_prepended"] = tokenizer("x")["input_ids"][0] == tokenizer.bos_token_id == paths.BOS_ID
    checks["tokenizer_pad_is_eos"] = tokenizer.pad_token == tokenizer.eos_token
    checks["tokenizer_eos_id"] = tokenizer.eos_token_id == tokenizer.pad_token_id == paths.EOS_ID

    model = train.load_train_model(args.model_path, need(state, "accelerator"))
    state["model"] = model
    gates = {name: p for name, p in model.named_parameters() if evaluate.is_gate_weight(name)}
    config = model.config
    layers, shape = ((config.num_hidden_layers, (config.intermediate_size, config.hidden_size)) if args.cpu_test
                     else (paths.GATE_LAYERS, paths.GATE_SHAPE))
    result["model"] = {"parameters": sum(p.numel() for p in model.parameters()), "gate_layers": len(gates),
                       "gate_shape": list(next(iter(gates.values())).shape), "dtype": str(model.dtype)}
    checks["model_gate_layers"] = len(gates) == layers
    checks["model_gate_shapes"] = all(tuple(p.shape) == shape for p in gates.values())
    checks["model_bf16_frozen"] = all(p.dtype == torch.bfloat16 and not p.requires_grad for p in model.parameters())

    rows = pq.ParquetFile(args.mmlu_parquet).metadata.num_rows
    splits = data.build_splits(tokenizer, args.mmlu_parquet, seed=evaluate.SPLIT_SEED)
    state["splits"] = splits
    split = data.split_info(splits, args.mmlu_parquet, evaluate.SPLIT_SEED)
    result.update(parquet_rows=rows, split=split)
    checks["parquet_rows"] = rows == paths.MMLU_PRO_ROWS
    checks["parquet_sha256"] = split["parquet_sha256"] == paths.MMLU_PRO_SHA256
    checks["split_table9"] = {task: (split["test_questions"][task], split["train_questions"][task])
                              for task in paths.TASKS} == paths.TABLE9_SPLIT

    expected_keys = {f"model.layers.{i}.mlp.gate_proj.weight" for i in range(paths.GATE_LAYERS)}
    result["authors_masks_deleted"] = {}
    for task in paths.TASKS:
        keep = masks.load_task_mask(args.authors_masks, task)  # the authors' load_mask
        deleted = masks.deleted_fraction(keep)
        result["authors_masks_deleted"][task] = deleted
        checks[f"authors_mask_{paths.task_folder(task)}"] = (
            set(keep) == expected_keys
            and all(m.dtype == torch.bool and tuple(m.shape) == paths.GATE_SHAPE for m in keep.values())
            and AUTHORS_MASK_DELETED[0] <= deleted <= AUTHORS_MASK_DELETED[1])


def check_token_ids(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 3: the tokenizer encodes the strings of configs/token_ids.json to their expected ids."""
    tokenizer = need(state, "tokenizer")
    with open(paths.TOKEN_IDS_FILE) as f:
        strings = json.load(f)["strings"]
    mismatches = [{"text": s["text"], "expected": s["ids"], "got": ids}
                  for s in strings if (ids := tokenizer(s["text"])["input_ids"]) != s["ids"]]
    result.update(strings=len(strings), mismatches=mismatches)
    result["checks"]["token_ids"] = bool(strings) and not mismatches


def check_init_variants(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 4: each init variant's initial hard sparsity and mean soft mask on the task with the longest sample."""
    accelerator, tokenizer, splits = need(state, "accelerator"), need(state, "tokenizer"), need(state, "splits")
    model = need(state, "model")
    targs = training_args(args, "dt", size)
    task, batch = biggest_batch(splits, targs.batch_size, size.max_train_tokens)
    state.update(task=task, batch=batch)
    train.prepare_method(model, targs)  # masked gate_proj layers, as a DT run
    calibration = data.train_set(splits, task)[:size.calibration_samples]
    deletions = init.wanda_deletions(model, calibration, targs.batch_size, tokenizer.pad_token_id, accelerator.device,
                                     targs.init_sparsity)
    state["deletions"] = deletions
    result.update(task=task, calibration_samples=len(calibration), variants={})
    for name, variant, noise_std in INIT_CASES:
        set_initial_logits(model, targs, variant, noise_std, deletions)
        report = init.initial_report(model, variant, deletions, prior_strength=targs.prior_strength,
                                     sharpness_start=targs.sharpness_start)
        result["variants"][name] = report
        result["checks"][f"init_{name}"] = report["ok"]
    init.clear_logits(model)
    try:
        init.set_task_logits(model, "paper", deletions, prior_strength=targs.prior_strength,
                             const_shift=targs.const_shift, noise_seed=targs.noise_seed)
        result["checks"]["paper_prior_refuses_zero_noise"] = False
    except ValueError:
        result["checks"]["paper_prior_refuses_zero_noise"] = True


def check_dt_training(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 5a: DT optimizer steps from the paper's initialisation on the biggest padded batch."""
    accelerator, tokenizer, model = need(state, "accelerator"), need(state, "tokenizer"), need(state, "model")
    task, batch, deletions = need(state, "task"), need(state, "batch"), need(state, "deletions")
    targs = training_args(args, "dt", size)
    set_initial_logits(model, targs, "paper", targs.noise_std, deletions)
    result.update(task=task, batch_tokens=[len(s["input_ids"]) for s in batch])
    result.update(timed_training(model, batch, targs, accelerator, tokenizer.pad_token_id, task))
    state["dt_mask"] = extract_all_masks(model=model)  # the final hard mask, as a DT run saves it
    result["final_sparsity"] = masks.deleted_fraction(state["dt_mask"])
    result["checks"]["steps"] = result["steps"] == size.train_steps
    result["checks"]["losses_finite"] = all(math.isfinite(loss) for loss in result["ce_loss"])


def check_fft_training(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 5b: FFT optimizer steps on the same batch, from a fresh model loaded after the DT model is freed."""
    accelerator, tokenizer = need(state, "accelerator"), need(state, "tokenizer")
    task, batch = need(state, "task"), need(state, "batch")
    state.pop("model", None)
    result["memory_before_load_gb"] = free_models(accelerator)
    model = train.load_train_model(args.model_path, accelerator)
    targs = training_args(args, "fft", size)
    train.prepare_method(model, targs)  # fp32 master weights
    result.update(task=task, batch_tokens=[len(s["input_ids"]) for s in batch])
    result.update(timed_training(model, batch, targs, accelerator, tokenizer.pad_token_id, task))
    result["checks"]["steps"] = result["steps"] == size.train_steps
    result["checks"]["losses_finite"] = all(math.isfinite(loss) for loss in result["ce_loss"])
    del model
    result["memory_after_free_gb"] = free_models(accelerator)


def check_masks_and_eval(args: argparse.Namespace, size: Size, state: dict, result: dict) -> None:
    """Step 6: the evaluation engine on a few questions per task, then the trained DT mask's save/load and use."""
    accelerator, tokenizer, splits = need(state, "accelerator"), need(state, "tokenizer"), need(state, "splits")
    checks = result["checks"]
    free_models(accelerator)
    evaluate.reset_peak_memory()
    evaluator = evaluate.Evaluator(args.model_path, accelerator, tokenizer.pad_token_id)
    samples = evaluate.samples_by_task(splits, list(data.VARIANTS), list(paths.TASKS), size.eval_questions)
    eval_dir = os.path.join(args.out, "eval")
    base = {}
    result["variants"] = {}
    for variant in data.VARIANTS:
        started = time.time()
        rec = records.concat([evaluator.score(samples[variant][task], records.NO_MASK) for task in paths.TASKS])
        seconds = time.time() - started
        scored = [d for task in paths.TASKS for d in samples[variant][task]]
        problems = schema_problems(rec, scored, records.NO_MASK)
        records.save(rec, eval_dir, variant, {"model_path": args.model_path, "questions_per_task": size.eval_questions})
        reloaded, _ = records.load(eval_dir, variant)
        result["variants"][variant] = {
            "options": len(scored), "seconds": round(seconds, 2), "schema_problems": problems,
            "full_eval_minutes_estimate": round(len(splits.test) / len(scored) * seconds / 60, 1),
            "mean_accuracy": records.macro_mean(records.accuracy(rec)),
        }
        checks[f"{variant}_schema"] = not problems
        checks[f"{variant}_accuracy_recomputed"] = records.accuracy(rec) == direct_accuracy(rec)
        checks[f"{variant}_save_load"] = all(np.array_equal(reloaded[name], rec[name]) for name in records.COLUMNS)
        base[variant] = rec

    their_accuracy, their_losses = {}, []
    for task in paths.TASKS:
        accuracy, losses = evaluate.authors_eval(evaluator.model, samples["plain"][task], accelerator,
                                                 tokenizer.pad_token_id)
        their_accuracy[(records.NO_MASK, paths.task_index(task))] = accuracy
        their_losses += losses
    checks["plain_accuracy_equals_authors"] = records.accuracy(base["plain"]) == their_accuracy
    checks["plain_losses_equal_authors"] = base["plain"]["loss"].tolist() == their_losses

    task, dt_mask = need(state, "task"), need(state, "dt_mask")
    mask_dir = os.path.join(args.out, "mask_roundtrip", paths.task_folder(task))
    save_mask(mask=dt_mask, save_path=mask_dir)  # the authors' format
    loaded = masks.load(mask_dir)
    checks["mask_round_trip"] = loaded.keys() == dt_mask.keys() and all(
        torch.equal(loaded[name], dt_mask[name]) for name in dt_mask)
    evaluator.use_mask(dt_mask)
    checks["mask_zeroes_exactly_its_deletions"] = all(
        torch.equal(evaluator.params[name], evaluator.base_gates[name] * keep.to(evaluator.params[name].device))
        for name, keep in dt_mask.items())
    own = paths.task_index(task)
    masked = evaluator.score(samples["plain"][task], mask_task=own)
    checks["masked_schema"] = not schema_problems(masked, samples["plain"][task], own)
    evaluator.use_mask(None)
    checks["mask_removed"] = all(torch.equal(evaluator.params[name], weight)
                                 for name, weight in evaluator.base_gates.items())
    again = evaluator.score(samples["plain"][task], records.NO_MASK)
    base_own = base["plain"]["loss"][base["plain"]["eval_task"] == own]
    checks["base_losses_back"] = again["loss"].tolist() == base_own.tolist()
    result.update(mask_task=task, mask_deleted=masks.count_deleted(dt_mask),
                  masked_mean_loss=float(masked["loss"].mean()), base_mean_loss=float(again["loss"].mean()),
                  peak_gpu_memory_gb=evaluate.peak_memory_gb())


STEPS: tuple[tuple[str, Callable], ...] = (
    ("environment", check_environment),
    ("loads", check_loads),
    ("token_ids", check_token_ids),
    ("init", check_init_variants),
    ("train_dt", check_dt_training),
    ("train_fft", check_fft_training),
    ("masks_and_eval", check_masks_and_eval),
)


def run_steps(steps: tuple[tuple[str, Callable], ...], args: argparse.Namespace, size: Size, path: str) -> dict:
    """Run the steps in order and return the report; the report is rewritten to ``path`` after every step.

    A step fills its result dict as it goes (measurements, and ``checks``: name -> passed). If it raises, the
    traceback is recorded next to what it had measured, and the next steps still run.
    """
    started = time.time()
    report = {"args": vars(args), "size": asdict(size)}
    state: dict = {}
    for name, step in steps:
        step_started = time.time()
        result: dict = {"checks": {}}
        try:
            step(args, size, state, result)
        except Exception:
            traceback.print_exc()
            result["error"] = traceback.format_exc()
        result["ok"] = "error" not in result and all(result["checks"].values())
        result["seconds"] = round(time.time() - step_started, 1)
        report[name] = result
        records.write_json(path, report)
        failed = [check for check, passed in result["checks"].items() if not passed] + ["error"] * ("error" in result)
        print(f"{name:<15} {'PASS' if result['ok'] else 'FAIL'} {result['seconds']:7.1f} s  {' '.join(failed)}",
              flush=True)
    report["seconds"] = round(time.time() - started, 1)
    report["ok"] = all(report[name]["ok"] for name, _ in steps)
    records.write_json(path, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the smoke test's command line."""
    parser = argparse.ArgumentParser(description="The GPU smoke test: every check and measurement the runs rely on.")
    parser.add_argument("--out", required=True, help="Output directory (smoke.json)")
    parser.add_argument("--cpu_test", action="store_true",
                        help="A small version for CPU tests (with a tiny model as --model_path)")
    parser.add_argument("--model_path", default=paths.default_model_path())
    parser.add_argument("--mmlu_parquet", default=paths.default_mmlu_parquet())
    parser.add_argument("--authors_masks", default=paths.default_authors_masks())
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test; return the exit code (0 only if every check passed)."""
    args = parse_args(argv)
    size = CPU_TEST_SIZE if args.cpu_test else GPU_SIZE
    os.makedirs(args.out, exist_ok=True)
    set_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True  # as in training; the evaluation engine turns it off while scoring
    report = run_steps(STEPS, args, size, os.path.join(args.out, "smoke.json"))
    print(f"SMOKE {'OK' if report['ok'] else 'FAILED'} ({report['seconds']:.0f} s)", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
