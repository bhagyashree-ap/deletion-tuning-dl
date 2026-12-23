"""Train and score one Deletion Tuning condition on MMLU-Pro, on top of the authors' unmodified SFT code.

Each category is trained from a fresh copy of the pretrained model, scored on its test split and written to disk before
the next one starts, so a stopped run continues where it left off.

  --method dt        train a mask per category (--init wanda | random)
  --method fft       full fine-tuning baseline; the model of each category is deleted after scoring
  --method base      score the untouched model
  --method released  score saved masks without training (--masks_dir): the authors' published ones or our own.
                     --shuffle_masks moves the deletions of each layer to random positions (same count).
  --steps 0          with --method dt: score the start masks without any training

The test split depends only on --split_seed. --train_seed sets the logit noise, the random scores and the batch order.
Needs the authors' src folder on PYTHONPATH (github.com/agentic-learning-ai-lab/deleting-weights).
"""

import argparse
import csv
import json
import logging
import re
import shutil
import time
import zlib
from argparse import Namespace
from functools import partial
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

import apply_mask
import evaluate_sft
import sft_data
import train_sft
import wanda_calibration
from learnable_sparsity.sparse_linear import SparseLinear

LOSS_LINE = re.compile(r"\] iter (\d+)/\d+ \| loss=(\S+)")
FIELDS = ["run", "method", "init", "init_sparsity", "steps", "split_seed", "train_seed", "category", "n_test", "correct",
          "accuracy", "start_deleted", "end_deleted", "train_seconds", "eval_seconds", "gpu"]


class LossLog(logging.Handler):
    """Collect the losses that train_sft logs every LOG_EVERY iterations."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.rows = []

    def emit(self, record):
        match = LOSS_LINE.search(record.getMessage())
        if match:
            self.rows.append([int(match[1]), float(match[2])])


def random_scores(model, seed, dataloader, **_):
    """Uniform random scores in place of Wanda scores. The prior is then applied by the authors' own code."""
    iter(dataloader)  # Wanda's calibration pass draws one number from the global generator; keep the batch order equal
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.rand(module.weight.shape, generator=generator).to(module.weight.device)
            for name, module in model.named_modules() if isinstance(module, SparseLinear)}


def score(model, data, pad_token_id, accelerator):
    """Same scoring as evaluate_sft.eval_mmlu_pro (same batches, lowest mean answer loss), but keep every question."""
    questions = {}
    size = evaluate_sft.BATCH_SIZE["mmlu_pro"]
    for start in range(0, len(data), size):
        batch = sft_data.collate_mmlu_pro_test(data[start:start + size], pad_token_id=pad_token_id)
        with torch.no_grad(), accelerator.autocast():
            logits = model(input_ids=batch["input_ids"].to(accelerator.device),
                           attention_mask=batch["attention_mask"].to(accelerator.device)).logits
            losses = evaluate_sft.answer_loss(logits=logits, label_ids=batch["label_ids"].to(accelerator.device))
        for loss, idx, option, answer in zip(losses.tolist(), batch["test_idx"], batch["option"],
                                             batch["correct_option"]):
            q = questions.setdefault(idx, {"test_idx": idx, "answer": answer, "losses": [], "options": []})
            q["losses"].append(round(loss, 5))
            q["options"].append(option)
    for q in questions.values():
        q["picked"] = q["options"][min(range(len(q["losses"])), key=q["losses"].__getitem__)]
        q["correct"] = q["picked"].strip().lower() == q["answer"].strip().lower()
    return list(questions.values())


def deleted_fraction(masks):
    return sum(int((~m.bool()).sum()) for m in masks) / sum(m.numel() for m in masks)


def shuffle_mask(keep, seed):
    """Move the deletions of one layer to random positions."""
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.ones(keep.numel(), dtype=torch.bool)
    shuffled[torch.randperm(keep.numel(), generator=generator)[:int((~keep.bool()).sum())]] = False
    return shuffled.reshape(keep.shape)


def train_category(args, task, splits, accelerator, work):
    """Train one category from the pretrained model with the authors' train_all_tasks. Return start sparsity, losses."""
    set_seed(args.train_seed)
    model = evaluate_sft.load_model(train_sft.MODEL_NAME_TO_PATH[args.model_name], accelerator)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad = False
    start = []

    def record_start(model, **kwargs):
        original_init(model=model, **kwargs)
        start.append(deleted_fraction([m.diff_mask.gate.detach() > 0 for m in model.modules()
                                       if isinstance(m, SparseLinear)]))

    original_scores, original_init = wanda_calibration.compute_wanda_scores, wanda_calibration.init_masks_from_wanda
    log = LossLog()
    logging.getLogger("train_sft").addHandler(log)
    wanda_calibration.init_masks_from_wanda = record_start
    if args.init == "random":
        wanda_calibration.compute_wanda_scores = partial(random_scores, seed=args.train_seed * 1000003
                                                         + zlib.crc32(task.encode()))
    all_tasks = splits.tasks
    splits.tasks = [task]
    try:
        train_sft.train_all_tasks(
            args=Namespace(output_dir=str(work), train_steps=args.steps, train_batch_size=4, grad_accum_steps=1,
                           learning_rate=3e-6 if args.method == "fft" else 5e-4, weight_decay=0.0, max_grad_norm=1.0,
                           fullparam=args.method == "fft", init_sparsity=args.init_sparsity, prior_strength=3.0,
                           sharpness_start=100.0, sharpness_end=1000.0, weight_reg=1e-5),
            model=model, splits=splits, accelerator=accelerator)
    finally:
        splits.tasks = all_tasks
        wanda_calibration.compute_wanda_scores = original_scores
        wanda_calibration.init_masks_from_wanda = original_init
        logging.getLogger("train_sft").removeHandler(log)
    assert log.rows or args.steps < train_sft.LOG_EVERY, "no losses were logged"
    assert start or args.method == "fft", "the mask init was not recorded"
    return start[0] if start else None, log.rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run name; results go to <out>/<run>/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["dt", "fft", "base", "released"], required=True)
    parser.add_argument("--init", choices=["wanda", "random"], default="wanda")
    parser.add_argument("--init_sparsity", type=float, default=1 / 2048)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--train_seed", type=int, default=0)
    parser.add_argument("--model_name", default="llama1b")
    parser.add_argument("--masks_dir", type=Path)
    parser.add_argument("--shuffle_masks", action="store_true", help="released: control with random positions")
    parser.add_argument("--max_categories", type=int, help="smoke test: only the first N categories")
    parser.add_argument("--max_questions", type=int, help="smoke test: score only the first N questions per category")
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = args.out / args.run
    out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_file = out / "config.json"
    if config_file.exists():
        assert {"shuffle_masks": False, **json.loads(config_file.read_text())} == config, f"{out} holds a run with other settings"
    config_file.write_text(json.dumps(config, indent=2))

    accelerator = Accelerator(mixed_precision="bf16")
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    tokenizer = train_sft.load_tokenizer(args.model_name)
    splits = train_sft.build_splits("mmlu_pro", tokenizer, seed=args.split_seed, data_dir=None)
    rows = []
    for task in splits.tasks[:args.max_categories]:
        folder = train_sft.task_folder(task)
        result_file = out / f"{folder}.json"
        if result_file.exists():
            rows.append(json.loads(result_file.read_text())["row"])
            continue
        start_deleted = end_deleted = None
        losses, t0 = [], time.time()
        if args.method in ("dt", "fft"):
            start_deleted, losses = train_category(args, task, splits, accelerator, out)
        train_seconds = time.time() - t0
        accelerator.free_memory()  # accelerate keeps every prepared model until this call

        t0 = time.time()
        fft_dir = out / "models" / folder
        base_path = train_sft.MODEL_NAME_TO_PATH[args.model_name]
        model = evaluate_sft.load_model(str(fft_dir) if args.method == "fft" else base_path, accelerator)
        if args.method in ("dt", "released"):
            masks = apply_mask.load_mask(mask_dir=str((args.masks_dir or out / "masks") / folder))
            if args.shuffle_masks:
                masks = {name: shuffle_mask(keep, zlib.crc32(f"{args.train_seed} {task} {name}".encode()))
                         for name, keep in masks.items()}
            end_deleted = deleted_fraction(list(masks.values()))
            apply_mask.apply_mask(model=model, masks=masks)
        data = [d for d in splits.test if d["task"] == task]
        if args.max_questions:
            keep = sorted({d["test_idx"] for d in data})[:args.max_questions]
            data = [d for d in data if d["test_idx"] in keep]
        questions = score(model, data, tokenizer.pad_token_id, accelerator)
        del model
        accelerator.free_memory()  # accelerate keeps every prepared model until this call

        correct = sum(q["correct"] for q in questions)
        row = dict(zip(FIELDS, [
            args.run, args.method, args.init if args.method == "dt" else "", args.init_sparsity if args.method == "dt"
            else "", args.steps if args.method in ("dt", "fft") else "", args.split_seed, args.train_seed, task,
            len(questions), correct, 100 * correct / len(questions), start_deleted, end_deleted,
            round(train_seconds, 1), round(time.time() - t0, 1), gpu]))
        result_file.write_text(json.dumps({"row": row, "losses": losses, "questions": questions}))
        if args.method == "fft":
            shutil.rmtree(fft_dir)  # 2.5 GB per category, written by this run a moment ago
        rows.append(row)
        print(f"{task:<20} acc {row['accuracy']:.2f} ({correct}/{len(questions)}) deleted {start_deleted} -> "
              f"{end_deleted} train {row['train_seconds']}s eval {row['eval_seconds']}s", flush=True)

    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"RUN DONE {args.run} mean {sum(r['accuracy'] for r in rows) / len(rows):.2f} over {len(rows)} categories")


if __name__ == "__main__":
    main()
