"""The one evaluation engine used by every arm (base model, masks, DT, FFT), and the eval-only CLI.

The engine (``score_options``) is the authors' ``eval_mmlu_pro`` (deleting-weights, ``src/evaluate_sft.py``, MIT) with
every option's loss kept instead of only each question's best: a task's option samples in data order, batches of 4
collated by ``sft_data.collate_mmlu_pro_test`` (left padding), the model called without position_ids under
``accelerator.autocast()``, and the loss from their ``evaluate_sft.answer_loss`` (imported, not copied). The model is
a plain HF bf16 model prepared by the run's Accelerator (their ``evaluate_sft.load_model``); TF32 matmuls are off
while scoring, as in their evaluation script.

Masks are applied as in their evaluate_sft.py: restore the base weights, then zero the deleted weights with
``apply_mask.apply_mask``. Masks only cover gate_proj, so ``Evaluator`` keeps and restores only those weights.

CLI (writes ``DIR/eval/<label>[/<transform>]/<variant>.npz|.json``, ``DIR/summary.json`` and ``DIR/run.json``)::

    python -m dmask.evaluate --out DIR --what base|masks
        [--mask_root PATH[=LABEL]]...  [--pairs own|all]  [--transforms none,core_only,tail_only,half,random_count]
        [--core_root PATH]  [--transform_seed 0]  [--variants plain,null,bos,bos_null]
        [--tasks all|LIST]  [--limit_per_task N]
        [--model_path P]  [--mmlu_parquet P]  [--authors_masks P]  [--mixed_precision bf16]

``--pairs own`` evaluates task t's mask on task t; ``--pairs all`` every mask on every task (the transfer matrix,
rows = mask task, columns = eval task). Records of the base model have ``mask_task = -1``.
"""

import argparse
import contextlib
import os
import time
from collections.abc import Callable
from functools import partial
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator

import apply_mask
import evaluate_sft
import sft_data
import train_sft

from dmask import data, masks, paths, records

BATCH_SIZE = evaluate_sft.BATCH_SIZE["mmlu_pro"]
SPLIT_SEED = 0  # every run uses the paper's seed-0 split


def is_gate_weight(name: str) -> bool:
    """Return whether a parameter is a weight of a masked layer (a gate_proj, the authors' TARGET_MODULES)."""
    return name.endswith(".weight") and any(target in name for target in train_sft.TARGET_MODULES)


@contextlib.contextmanager
def tf32_disabled():
    """Turn TF32 matmuls off (the authors' evaluation never enables them) and restore the previous setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def reset_peak_memory() -> None:
    """Reset the CUDA peak-memory counter (no-op on CPU)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> float | None:
    """Return the peak CUDA memory allocated since the last reset, in GiB (None on CPU)."""
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None


@torch.no_grad()
def score_options(model: nn.Module, samples: list[dict], accelerator: Accelerator, pad_token_id: int,
                  mask_task: int) -> dict[str, np.ndarray]:
    """Score one task's option samples exactly as the authors' ``eval_mmlu_pro`` does; return one record per option.

    ``samples`` are one task's samples in data order (``data.task_samples``): batches never mix tasks, as in the
    authors' per-task loop. ``mask_task`` labels the records (-1 for the base model).
    """
    assert len({d["task"] for d in samples}) <= 1, "score one task at a time"
    collate = partial(sft_data.collate_mmlu_pro_test, pad_token_id=pad_token_id)
    rows: dict[str, list] = {name: [] for name in records.COLUMNS}
    with tf32_disabled():
        for start in range(0, len(samples), BATCH_SIZE):
            chunk = samples[start: start + BATCH_SIZE]
            batch = collate(chunk)
            with accelerator.autocast():
                logits = model(input_ids=batch["input_ids"].to(accelerator.device),
                               attention_mask=batch["attention_mask"].to(accelerator.device)).logits
                losses = evaluate_sft.answer_loss(logits=logits, label_ids=batch["label_ids"].to(accelerator.device))
            assert losses.dtype == torch.float32, losses.dtype  # so the float32 records hold the exact values
            n_tok = (batch["label_ids"][:, 1:] != -100).sum(dim=1)  # the tokens answer_loss averages over
            for d, loss, n in zip(chunk, losses.tolist(), n_tok.tolist()):
                rows["mask_task"].append(mask_task)
                rows["eval_task"].append(paths.task_index(d["task"]))
                rows["test_idx"].append(d["test_idx"])
                rows["opt_idx"].append(d["opt_idx"])
                rows["correct"].append(records.is_correct(d["option"], d["correct_option"]))
                rows["loss"].append(loss)
                rows["n_tok"].append(n)
    return records.from_rows(rows)


class Evaluator:
    """One bf16 evaluation model, loaded once, that scores the base model, masked base models or trained weights."""

    def __init__(self, model_path: str, accelerator: Accelerator, pad_token_id: int):
        """Load the model as the authors' evaluation does and keep a copy of its gate_proj weights."""
        self.model = evaluate_sft.load_model(path=model_path, accelerator=accelerator)
        self.accelerator = accelerator
        self.pad_token_id = pad_token_id
        self.params = dict(self.model.named_parameters())
        self.base_gates = {name: p.detach().clone() for name, p in self.params.items() if is_gate_weight(name)}
        self.holds_base = True  # False once use_weights() replaced the base weights

    @torch.no_grad()
    def use_mask(self, keep: dict[str, torch.Tensor] | None) -> int:
        """Restore the base gate_proj weights, then zero the weights ``keep`` deletes (None: the base model).

        Returns the number of deleted weights.
        """
        assert self.holds_base, "use_weights() replaced the base weights"
        for name, weight in self.base_gates.items():
            self.params[name].copy_(weight)
        if keep is None:
            return 0
        assert set(keep) <= set(self.base_gates), "a mask may only cover gate_proj weights"
        return apply_mask.apply_mask(model=self.model, masks=keep)

    @torch.no_grad()
    def use_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load trained weights (FFT) into the eval model, rounded to bf16 like the authors' saved model."""
        self.model.load_state_dict({name: value.to(torch.bfloat16) for name, value in state_dict.items()})
        self.holds_base = False

    def score(self, samples: list[dict], mask_task: int) -> dict[str, np.ndarray]:
        """Score one task's samples with the current weights (``score_options``)."""
        return score_options(self.model, samples, self.accelerator, self.pad_token_id, mask_task)


@torch.no_grad()
def authors_eval(model: nn.Module, samples: list[dict], accelerator: Accelerator,
                 pad_token_id: int) -> tuple[float, list[float]]:
    """Run the authors' ``eval_mmlu_pro`` unchanged on one task's samples: the reference for checking the engine.

    Returns their accuracy and every option loss their ``answer_loss`` computed, in order (recorded by wrapping
    ``answer_loss`` while it runs). TF32 is off, as in their evaluation script. Used by the tests and the smoke test.
    """
    losses_seen: list[float] = []
    real_answer_loss = evaluate_sft.answer_loss

    def recording_answer_loss(logits: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
        """The authors' answer_loss, also keeping its values."""
        losses = real_answer_loss(logits=logits, label_ids=label_ids)
        losses_seen.extend(losses.tolist())
        return losses

    collate = partial(sft_data.collate_mmlu_pro_test, pad_token_id=pad_token_id)
    with tf32_disabled(), mock.patch.object(evaluate_sft, "answer_loss", recording_answer_loss):
        accuracy = evaluate_sft.eval_mmlu_pro(model=model, data=samples, collate_fn=collate, accelerator=accelerator)
    return accuracy, losses_seen


def samples_by_task(splits: sft_data.MMLUProSplits, variants: list[str], tasks: list[str],
                    limit_per_task: int | None = None) -> dict[str, dict[str, list[dict]]]:
    """Return ``{variant: {task: samples}}`` for the given tasks, optionally only the first questions of each task."""
    out = {}
    for variant in variants:
        samples = data.eval_samples(splits, variant)
        if limit_per_task is not None:
            samples = data.first_questions(samples, limit_per_task)
        out[variant] = {task: data.task_samples(samples, task) for task in tasks}
    return out


def evaluate_setting(evaluator: Evaluator, samples: dict[str, dict[str, list[dict]]], tasks: list[str],
                     mask_for: Callable[[str], dict] | None, pairs: str) -> tuple[dict[str, dict], dict[str, int]]:
    """Score every variant for one setting: the base model (``mask_for=None``) or one set of task masks.

    ``mask_for(task)`` returns a task's KEEP mask. With ``pairs="own"`` each mask is scored on its own task, with
    ``"all"`` on every task. Returns the records per variant and the number of weights each mask deletes.
    """
    parts: dict[str, list] = {variant: [] for variant in samples}
    deleted = {}
    for mask_task in [None] if mask_for is None else tasks:
        deleted[mask_task or "base"] = evaluator.use_mask(None if mask_task is None else mask_for(mask_task))
        label = records.NO_MASK if mask_task is None else paths.task_index(mask_task)
        for eval_task in tasks if (mask_task is None or pairs == "all") else [mask_task]:
            for variant, by_task in samples.items():
                parts[variant].append(evaluator.score(by_task[eval_task], mask_task=label))
    return {variant: records.concat(p) for variant, p in parts.items()}, deleted


def accuracy_summary(acc: dict[tuple[int, int], float], tasks: list[str], matrix: bool) -> dict:
    """Summarize accuracies: per task and macro mean, plus the mask x task matrix when every pair was scored."""
    if not matrix:
        return {"per_task": records.per_task(acc), "mean": records.macro_mean(acc)}
    index = [paths.task_index(task) for task in tasks]
    diagonal = {(i, i): acc[(i, i)] for i in index}
    off_diagonal = [acc[(i, j)] for i in index for j in index if i != j]
    return {
        "per_task": records.per_task(diagonal),
        "mean": records.macro_mean(diagonal),
        "mean_off_diagonal": sum(off_diagonal) / len(off_diagonal) if off_diagonal else None,
        "matrix": [[acc[(i, j)] for j in index] for i in index],
    }


def summarize(rec: dict[str, dict], tasks: list[str], matrix: bool) -> dict:
    """Return the accuracy summary of each variant, plus PMI scoring (plain vs null, bos vs bos_null) if available."""
    out = {variant: accuracy_summary(records.accuracy(r), tasks, matrix) for variant, r in rec.items()}
    for name, (with_question, without) in {"pmi": ("plain", "null"), "bos_pmi": ("bos", "bos_null")}.items():
        if with_question in rec and without in rec:
            out[name] = accuracy_summary(records.pmi_accuracy(rec[with_question], rec[without]), tasks, matrix)
    return out


def mask_loader(root: str, transform: str, core: dict[str, torch.Tensor] | None,
                transform_seed: int) -> Callable[[str], dict[str, torch.Tensor]]:
    """Return ``mask_for(task)``: load a task's mask from ``root`` and apply ``transform`` to it.

    The random transforms use a CPU generator seeded with ``1000 * transform_seed + task index``, so each task's draw
    is reproducible and independent of the evaluation order.
    """
    def mask_for(task: str) -> dict[str, torch.Tensor]:
        """Load and transform one task's mask."""
        generator = torch.Generator().manual_seed(1000 * transform_seed + paths.task_index(task))
        return masks.transform(masks.load_task_mask(root, task), transform, core=core, generator=generator)
    return mask_for


def parse_mask_root(spec: str) -> tuple[str, str]:
    """Parse ``PATH[=LABEL]`` into (label, path); the label defaults to the folder name."""
    path, _, label = spec.partition("=")
    return label or os.path.basename(os.path.normpath(path)), path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the eval-only command line."""
    parser = argparse.ArgumentParser(description="Evaluate the base model or task masks on the MMLU-Pro test split, "
                                                 "keeping every option's loss.")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--what", required=True, choices=["base", "masks"])
    parser.add_argument("--mask_root", action="append", default=[], metavar="PATH[=LABEL]",
                        help="Folder with one <task_folder>/ mask per task (repeatable; default: --authors_masks)")
    parser.add_argument("--pairs", choices=["own", "all"], default="own",
                        help="own: mask t on task t; all: every mask on every task")
    parser.add_argument("--transforms", default="none", help=f"Comma list from {masks.TRANSFORMS}")
    parser.add_argument("--core_root", default=None,
                        help="Masks whose common deletions define the core (default: each mask root)")
    parser.add_argument("--transform_seed", type=int, default=0)
    parser.add_argument("--variants", default="plain,null", help=f"Comma list from {data.VARIANTS}")
    parser.add_argument("--tasks", default="all", help="'all' or a comma list (tests and smoke test only)")
    parser.add_argument("--limit_per_task", type=int, default=None, help="First N questions per task (tests only)")
    parser.add_argument("--model_path", default=paths.default_model_path())
    parser.add_argument("--mmlu_parquet", default=paths.default_mmlu_parquet())
    parser.add_argument("--authors_masks", default=paths.default_authors_masks())
    parser.add_argument("--mixed_precision", default="bf16", choices=["bf16", "no"])
    args = parser.parse_args(argv)
    args.variants = args.variants.split(",")
    args.transforms = args.transforms.split(",")
    if unknown := set(args.variants) - set(data.VARIANTS):
        parser.error(f"unknown variants {sorted(unknown)}")
    if unknown := set(args.transforms) - set(masks.TRANSFORMS):
        parser.error(f"unknown transforms {sorted(unknown)}")
    if args.what == "base" and (args.mask_root or args.transforms != ["none"]):
        parser.error("--mask_root and --transforms apply to --what masks")
    if args.what == "masks" and not args.mask_root:
        args.mask_root = [f"{args.authors_masks}=authors"]
    labels = [parse_mask_root(spec)[0] for spec in args.mask_root]
    if len(set(labels)) != len(labels):
        parser.error(f"mask root labels must be unique: {labels}")
    return args


def main(argv: list[str] | None = None) -> None:
    """Evaluate the base model or each mask root (under each transform) and write records, summary and run info."""
    args = parse_args(argv)
    started = time.time()
    os.makedirs(args.out, exist_ok=True)
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    tokenizer = data.load_tokenizer(args.model_path)
    splits = data.build_splits(tokenizer, args.mmlu_parquet, seed=SPLIT_SEED)
    tasks = paths.parse_tasks(args.tasks)
    samples = samples_by_task(splits, args.variants, tasks, args.limit_per_task)
    evaluator = Evaluator(args.model_path, accelerator, tokenizer.pad_token_id)
    run = {"args": vars(args), "environment": paths.environment_info(), "mixed_precision": accelerator.mixed_precision,
           "tokenizer": data.tokenizer_info(tokenizer), "split": data.split_info(splits, args.mmlu_parquet, SPLIT_SEED),
           "settings": [], "complete": False}
    summary = {"tasks": tasks, "pairs": args.pairs, "matrix_axes": "rows = mask task, columns = eval task",
               "results": {}}

    settings = [("base", None, "none")] if args.what == "base" else [
        (*parse_mask_root(spec), transform) for spec in args.mask_root for transform in args.transforms]
    for label, root, transform in settings:
        reset_peak_memory()
        setting_start = time.time()
        name = label if transform == "none" else f"{label}/{transform}"
        meta = {"model_path": args.model_path, "what": args.what, "label": label, "mask_root": root,
                "transform": transform, "pairs": args.pairs, "limit_per_task": args.limit_per_task}
        mask_for = None
        if root is not None:
            core = None
            if transform in ("core_only", "tail_only"):
                core_root = args.core_root or root
                meta["core_root"], meta["core_tasks"] = core_root, masks.tasks_under(core_root)
                core = masks.core_deletions(masks.load_task_mask(core_root, t) for t in meta["core_tasks"])
            if transform in ("half", "random_count"):
                meta["transform_seed"] = args.transform_seed
            mask_for = mask_loader(root, transform, core, args.transform_seed)

        rec, deleted = evaluate_setting(evaluator, samples, tasks, mask_for, args.pairs)
        for variant, r in rec.items():
            records.save(r, os.path.join(args.out, "eval", name), variant, meta)
        summary["results"][name] = summarize(rec, tasks, matrix=root is not None and args.pairs == "all")
        run["settings"].append({"name": name, "seconds": round(time.time() - setting_start, 1),
                                "peak_gpu_memory_gb": peak_memory_gb(), "deleted_weights": deleted})
        records.write_json(os.path.join(args.out, "summary.json"), summary)
        records.write_json(os.path.join(args.out, "run.json"), run)
        means = "  ".join(f"{v} {s['mean']:.2f}" for v, s in summary["results"][name].items())
        print(f"{name:<30} {means}  ({time.time() - setting_start:.0f} s)", flush=True)

    run.update(complete=True, seconds=round(time.time() - started, 1))
    records.write_json(os.path.join(args.out, "run.json"), run)


if __name__ == "__main__":
    main()
