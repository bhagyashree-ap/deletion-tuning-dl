"""Score the mask of every category on the test set of every category (14 x 14), to see how specific a mask is.

  python src/transfer.py --masks_dir runs/wanda_s0/masks --out runs_transfer/wanda_s0
Writes <out>/<mask category>.json with the ids of the correct questions per test category. Finished masks are skipped.
"""

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator

import apply_mask
import evaluate_sft
import train_sft
from run_dt import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model_name", default="llama1b")
    parser.add_argument("--split_seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(mixed_precision="bf16")
    tokenizer = train_sft.load_tokenizer(args.model_name)
    splits = train_sft.build_splits("mmlu_pro", tokenizer, seed=args.split_seed, data_dir=None)
    model = evaluate_sft.load_model(train_sft.MODEL_NAME_TO_PATH[args.model_name], accelerator)
    params = dict(model.named_parameters())
    for source in splits.tasks:
        result_file = args.out / f"{train_sft.task_folder(source)}.json"
        if result_file.exists():
            continue
        masks = apply_mask.load_mask(mask_dir=str(args.masks_dir / train_sft.task_folder(source)))
        original = {name: params[name].detach().clone() for name in masks}
        apply_mask.apply_mask(model=model, masks=masks)
        result = {}
        for target in splits.tasks:
            questions = score(model, [d for d in splits.test if d["task"] == target], tokenizer.pad_token_id, accelerator)
            result[target] = {"n": len(questions), "correct_ids": [q["test_idx"] for q in questions if q["correct"]]}
        with torch.no_grad():
            for name, weight in original.items():
                params[name].copy_(weight)
        result_file.write_text(json.dumps(result))
        print(source, {t: round(100 * len(r["correct_ids"]) / r["n"], 1) for t, r in result.items()}, flush=True)
    print("TRANSFER DONE")


if __name__ == "__main__":
    main()
