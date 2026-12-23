"""Deletion Tuning (DT) and full fine-tuning (FFT) on MMLU-Pro, one model per task, evaluated in process.

Adapted from the authors' ``train_sft.py`` (deleting-weights, MIT). Their training step is kept verbatim (position ids
from the attention mask, answer-token cross-entropy minus the decaying sparse-weight term for DT, gradient clipping,
AdamW at a constant learning rate, ``step_all_sparse_modules``). The changes (DESIGN.md section 7):

1. The Accelerator's mixed precision is set in code (``--mixed_precision``, default bf16, as their
   ``accelerate launch --mixed_precision bf16``); TF32 matmuls are on during training, as theirs.
2. Model loading and the per-task reset are theirs; DT logits start from our seeded CPU noise (``dmask.init``).
3. Data order: each task's shuffled DataLoader has its own generator, seeded with ``1000 * data_seed + task index``,
   so the order depends only on (data_seed, task); theirs comes from the global RNG.
4. Initialisation variants (``--init``, DT only); before training, each task's Wanda deletion set and initial hard
   mask are saved (``masks_wanda/``, ``masks_init/``) and the initial sparsity is checked against its expectation.
5. ``history.jsonl`` every 10 steps; hard masks at ``--save_mask_steps`` (``masks_step<N>/``), mode unchanged.
6. After each task, DT saves the final mask with their functions (``masks/``); FFT saves no weights. The task is then
   evaluated in process with the one engine (``dmask.evaluate``): DT = base model + final hard mask; FFT = a bf16
   copy of the trained weights, loaded after the task's optimizer is freed (the authors evaluate their saved bf16
   model, which holds the same values). Records go to ``eval/<variant>.npz``, rewritten after every task.
7. ``run.json`` is rewritten after every task; one line per task is printed.

Gradient accumulation is dropped: the paper's runs use one micro-batch per step.

    python -m dmask.train --out DIR --method dt|fft [--data_seed 0] [--noise_seed 0] [--init paper] ...
"""

import argparse
import gc
import json
import os
import time
from collections.abc import Callable
from functools import partial

import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

import sft_data
import train_sft
from learnable_sparsity.differentiable_mask import DifferentiableMask
from learnable_sparsity.sparse_linear import (
    convert_to_sparse_model,
    extract_all_masks,
    save_mask,
    set_weight_norm,
    step_all_sparse_modules,
)

from dmask import data, evaluate, init, masks, paths, records

DEFAULT_LR = {"dt": 5e-4, "fft": 3e-6}
LOG_EVERY = train_sft.LOG_EVERY


def load_train_model(model_path: str, accelerator: Accelerator) -> nn.Module:
    """Load the model as the authors' ``train_sft.main``: bf16, gradient checkpointing, prepared, all frozen."""
    model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = accelerator.prepare(model)
    for p in model.parameters():
        p.requires_grad = False
    return model


def prepare_method(model: nn.Module, args: argparse.Namespace) -> None:
    """FFT: fp32 master weights (as theirs). DT: masked gate_proj layers (theirs) and the run's starting logits."""
    if args.method == "fft":
        model.float()  # the forward pass runs under bf16 autocast
        return
    convert_to_sparse_model(model=model, target_modules=train_sft.TARGET_MODULES,
                            sharpness=[args.sharpness_start, args.sharpness_end], total_steps=args.train_steps)
    set_weight_norm(model=model, enabled=args.weight_reg > 0)
    if args.init == "paper":
        init.draw_noise(model, noise_seed=args.noise_seed, noise_std=args.noise_std)
    else:
        init.clear_logits(model)  # the noise-free variants set every logit for each task


def restore_initial_state(model: nn.Module, initial_state: dict[str, torch.Tensor]) -> None:
    """Reset the model to the run's initial state and restart the sharpness schedules (as theirs)."""
    state = model.state_dict()
    for k in state:
        state[k].copy_(initial_state[k])
    torch.cuda.empty_cache()
    for module in model.modules():
        if isinstance(module, DifferentiableMask):
            module.current_step = 0
    model.eval()


def train_loader(train_set: list[dict], batch_size: int, pad_token_id: int, data_seed: int,
                 task_index: int) -> DataLoader:
    """Return the authors' shuffled training DataLoader with its own generator (order = f(data_seed, task))."""
    return DataLoader(train_set, batch_size=min(batch_size, len(train_set)), shuffle=True,
                      collate_fn=partial(sft_data.collate_train, pad_token_id=pad_token_id), drop_last=True,
                      num_workers=0 if len(train_set) < 256 else 4,
                      generator=torch.Generator().manual_seed(1000 * data_seed + task_index))


@torch.enable_grad()
def train_task(model: nn.Module, loader: DataLoader, args: argparse.Namespace, accelerator: Accelerator,
               on_step: Callable[[int, torch.Tensor], None] | None = None) -> None:
    """Train one task for ``args.train_steps`` optimizer steps: the authors' ``train_task`` loop.

    DT trains the mask logits (the only parameters requiring gradients); FFT every weight. ``on_step(step, ce_loss)``
    runs after each optimizer step (logging, intermediate masks) and must not change the model. The optimizer is
    local, so it is freed when this returns.
    """
    if args.method == "fft":
        for p in model.parameters():
            p.requires_grad = True
    weight_reg = 0.0 if args.method == "fft" else args.weight_reg
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    optim.zero_grad()
    iters = args.train_steps

    model.train()
    curr_iter = 0
    while curr_iter < iters:
        for batch in loader:
            input_ids = batch["input_ids"].to(accelerator.device)
            attention_mask = batch["attention_mask"].to(accelerator.device)
            label_ids = batch["label_ids"].to(accelerator.device)
            with accelerator.autocast():
                # Left padding: positions count from the first real token.
                seq_len = input_ids.shape[1]
                seq_range = torch.arange(seq_len, device=input_ids.device, dtype=torch.int64)  # [seq_len]
                offsets = (seq_len - attention_mask.sum(dim=1)).unsqueeze(1)  # [B, 1]
                position_ids = (seq_range.unsqueeze(0) - offsets).clamp(min=0)  # [B, seq_len]
                ce_loss = model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=label_ids, position_ids=position_ids,
                ).loss
                loss = ce_loss
                if weight_reg > 0:
                    loss = loss - weight_reg * (1.0 - curr_iter / iters) * train_sft.sum_sparse_weight_norms(
                        model=model)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optim.step()
            optim.zero_grad()
            step_all_sparse_modules(model=model)
            curr_iter += 1
            if on_step is not None:
                on_step(curr_iter, ce_loss)
            if curr_iter >= iters:
                break


def init_dt_task(model: nn.Module, args: argparse.Namespace, task: str, train_set: list[dict], pad_token_id: int,
                 device: torch.device) -> dict:
    """Set a task's initial logits (Wanda calibration + ``--init``), save its Wanda and initial masks, check them.

    Returns the initial report (``init.initial_report``); raises if the initial sparsity is not as expected.
    """
    deletions = init.wanda_deletions(model, train_set, batch_size=args.batch_size, pad_token_id=pad_token_id,
                                     device=device, init_sparsity=args.init_sparsity)
    init.set_task_logits(model, args.init, deletions, prior_strength=args.prior_strength,
                         const_shift=args.const_shift, noise_seed=args.noise_seed)
    folder = paths.task_folder(task)
    masks.save(init.keep_mask(model, deletions), os.path.join(args.out, "masks_wanda", folder))
    masks.save(masks.from_logits(model), os.path.join(args.out, "masks_init", folder))
    report = init.initial_report(model, args.init, deletions, prior_strength=args.prior_strength,
                                 sharpness_start=args.sharpness_start)
    if not report["ok"]:
        raise RuntimeError(f"[{task}] initial sparsity outside the expected range: {report}")
    return report


def step_logger(model: nn.Module, args: argparse.Namespace, task: str) -> Callable[[int, torch.Tensor], None]:
    """Return the per-step callback: history.jsonl every LOG_EVERY steps, hard masks at ``--save_mask_steps`` (DT)."""
    def on_step(step: int, ce_loss: torch.Tensor) -> None:
        """Log and save without changing the model or its train/eval mode."""
        if step % LOG_EVERY == 0:
            entry = {"task": task, "step": step, "ce_loss": ce_loss.item()}
            if args.method == "dt":
                entry["sharpness"] = masks.sparse_layers(model)[0][1].diff_mask.current_sharpness
                entry["sparsity"] = masks.logit_sparsity(model)[0]
            with open(os.path.join(args.out, "history.jsonl"), "a") as f:
                f.write(json.dumps(entry) + "\n")
        if args.method == "dt" and step in args.save_mask_steps:
            masks.save(masks.from_logits(model), os.path.join(args.out, f"masks_step{step}", paths.task_folder(task)))
    return on_step


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the training command line (defaults: the paper's settings)."""
    parser = argparse.ArgumentParser(description="Deletion Tuning (dt) or full fine-tuning (fft) on MMLU-Pro, "
                                                 "one model per task, evaluated in process.")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--method", required=True, choices=["dt", "fft"])
    parser.add_argument("--split_seed", type=int, default=0, help="The authors' train/test split seed")
    parser.add_argument("--data_seed", type=int, default=0, help="Global seed and training data order")
    parser.add_argument("--noise_seed", type=int, default=0, help="DT: logit noise (and random_pos positions)")
    parser.add_argument("--init", choices=init.INIT_VARIANTS, default="paper", help="DT: initial logits")
    parser.add_argument("--noise_std", type=float, default=0.01, help="DT, init paper: logit noise std")
    parser.add_argument("--const_shift", type=float, default=0.03, help="DT, noise-free inits: +-logit")
    parser.add_argument("--prior_strength", type=float, default=3.0, help="DT, init paper: shift in noise stds")
    parser.add_argument("--init_sparsity", type=float, default=1 / 2048, help="DT: Wanda deletion fraction eta")
    parser.add_argument("--sharpness_start", type=float, default=100.0)
    parser.add_argument("--sharpness_end", type=float, default=1000.0)
    parser.add_argument("--weight_reg", type=float, default=1e-5, help="DT: initial sparse-weight term weight")
    parser.add_argument("--lr", type=float, default=None, help="Default: 5e-4 for dt, 3e-6 for fft")
    parser.add_argument("--train_steps", type=int, default=400, help="Optimizer steps per task")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--shuffle_questions", action="store_true",
                        help="Pair each training answer with another training question of its task")
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--save_mask_steps", default="100,200,300", help="DT: steps to save hard masks ('' = none)")
    parser.add_argument("--eval_variants", default="plain,null", help=f"Comma list from {data.VARIANTS}")
    parser.add_argument("--tasks", default="all", help="'all' or a comma list (tests and smoke test only)")
    parser.add_argument("--limit_train", type=int, default=None, help="First N training samples (tests only)")
    parser.add_argument("--limit_eval_per_task", type=int, default=None, help="First N test questions (tests only)")
    parser.add_argument("--model_path", default=paths.default_model_path())
    parser.add_argument("--mmlu_parquet", default=paths.default_mmlu_parquet())
    parser.add_argument("--mixed_precision", default="bf16", choices=["bf16", "no"])
    args = parser.parse_args(argv)
    if args.lr is None:
        args.lr = DEFAULT_LR[args.method]
    args.save_mask_steps = sorted({int(s) for s in args.save_mask_steps.split(",") if s.strip()})
    args.eval_variants = args.eval_variants.split(",")
    if unknown := set(args.eval_variants) - set(data.VARIANTS):
        parser.error(f"unknown eval variants {sorted(unknown)}")
    return args


def train_one_task(model: nn.Module, initial_state: dict[str, torch.Tensor], train_set: list[dict], task: str,
                   args: argparse.Namespace, accelerator: Accelerator, pad_token_id: int,
                   calibration_set: list[dict] | None = None) -> dict:
    """Reset the model to the run's initial state, initialise (DT) and train one task; return its run.json entry.

    DT's Wanda prior is calibrated on ``calibration_set`` (default: ``train_set``). A question-shuffled run passes the
    plain training samples, so its prior is the plain run's.
    """
    started = time.time()
    evaluate.reset_peak_memory()
    restore_initial_state(model, initial_state)
    result: dict = {"train_samples": len(train_set)}
    if args.method == "dt":
        calibration_set = train_set if calibration_set is None else calibration_set
        result["initial"] = init_dt_task(model, args, task, calibration_set, pad_token_id, accelerator.device)
    loader = train_loader(train_set, args.batch_size, pad_token_id, args.data_seed, paths.task_index(task))
    train_task(model, loader, args, accelerator, on_step=step_logger(model, args, task))
    gc.collect()  # frees the task's optimizer
    torch.cuda.empty_cache()
    result.update(train_seconds=round(time.time() - started, 1), peak_gpu_memory_gb_train=evaluate.peak_memory_gb())
    return result


def evaluate_one_task(model: nn.Module, evaluator: evaluate.Evaluator, samples: dict[str, list[dict]], task: str,
                      args: argparse.Namespace) -> tuple[dict, dict[str, dict]]:
    """Save a trained task's final mask (DT) or copy its weights (FFT) into the evaluator, and score its questions.

    ``samples`` maps each eval variant to the task's samples. Returns the run.json entries and the records.
    """
    started = time.time()
    evaluate.reset_peak_memory()
    result = {}
    if args.method == "dt":
        final_mask = extract_all_masks(model=model)
        save_mask(mask=final_mask, save_path=os.path.join(args.out, "masks", paths.task_folder(task)))
        result["final_sparsity"] = masks.deleted_fraction(final_mask)
        result["final_sparsity_per_layer"] = masks.deleted_fraction_per_layer(final_mask)
        evaluator.use_mask(final_mask)
    else:
        evaluator.use_weights(model.state_dict())
    index = paths.task_index(task)
    task_records = {variant: evaluator.score(variant_samples, mask_task=index)
                    for variant, variant_samples in samples.items()}
    result["accuracy"] = {variant: records.accuracy(rec)[(index, index)] for variant, rec in task_records.items()}
    result.update(eval_seconds=round(time.time() - started, 1), peak_gpu_memory_gb_eval=evaluate.peak_memory_gb())
    return result, task_records


def main(argv: list[str] | None = None) -> None:
    """Train and evaluate one model (DT mask or FFT weights) per task; write masks, records, history and run.json."""
    args = parse_args(argv)
    started = time.time()
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "history.jsonl"), "w").close()
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    if torch.cuda.is_available():
        assert accelerator.mixed_precision == "bf16", "GPU training runs in bf16, as the paper's"
    set_seed(args.data_seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = data.load_tokenizer(args.model_path)
    splits = data.build_splits(tokenizer, args.mmlu_parquet, seed=args.split_seed)
    tasks = paths.parse_tasks(args.tasks)
    model = load_train_model(args.model_path, accelerator)
    prepare_method(model, args)
    initial_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    evaluator = evaluate.Evaluator(args.model_path, accelerator, tokenizer.pad_token_id)
    eval_sets = evaluate.samples_by_task(splits, args.eval_variants, tasks, args.limit_eval_per_task)
    run = {"args": vars(args), "environment": paths.environment_info(), "mixed_precision": accelerator.mixed_precision,
           "tokenizer": data.tokenizer_info(tokenizer),
           "split": data.split_info(splits, args.mmlu_parquet, args.split_seed), "tasks": {}, "complete": False}
    record_meta = {"model_path": args.model_path, "method": args.method,
                   "limit_eval_per_task": args.limit_eval_per_task}
    record_parts: dict[str, list] = {variant: [] for variant in args.eval_variants}

    for task in tasks:
        train_set = data.train_set(splits, task, shuffle_questions=args.shuffle_questions,
                                   shuffle_seed=args.shuffle_seed)[:args.limit_train]
        # DT's Wanda prior comes from the plain samples, also when the questions are shuffled (DESIGN.md section 3).
        calibration_set = data.train_set(splits, task)[:args.limit_train] if args.shuffle_questions else train_set
        result = train_one_task(model, initial_state, train_set, task, args, accelerator, tokenizer.pad_token_id,
                                calibration_set=calibration_set)
        eval_result, task_records = evaluate_one_task(
            model, evaluator, {variant: eval_sets[variant][task] for variant in args.eval_variants}, task, args)
        result.update(eval_result)
        for variant, rec in task_records.items():  # all tasks so far, rewritten after every task
            record_parts[variant].append(rec)
            records.save(records.concat(record_parts[variant]), os.path.join(args.out, "eval"), variant, record_meta)
        run["tasks"][task] = result
        records.write_json(os.path.join(args.out, "run.json"), run)
        sparsity = f"sparsity {result['final_sparsity']:.4%}  " if args.method == "dt" else ""
        scores = "  ".join(f"{variant} {acc:.2f}" for variant, acc in result["accuracy"].items())
        print(f"{task:<18} {sparsity}{scores}  train {result['train_seconds']:.0f} s  "
              f"eval {result['eval_seconds']:.0f} s", flush=True)

    run["mean_accuracy"] = {variant: records.macro_mean(records.accuracy(records.concat(parts)))
                            for variant, parts in record_parts.items()}
    run.update(complete=True, seconds=round(time.time() - started, 1))
    records.write_json(os.path.join(args.out, "run.json"), run)
    print("mean  " + "  ".join(f"{variant} {acc:.2f}" for variant, acc in run["mean_accuracy"].items()), flush=True)


if __name__ == "__main__":
    main()
