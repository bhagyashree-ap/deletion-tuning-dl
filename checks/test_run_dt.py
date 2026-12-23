"""End-to-end test of src/run_dt.py on a tiny random Llama and made-up questions (CPU, no downloads).

  python checks/test_run_dt.py <authors' src folder>
"""

import csv
import gc
import json
import random
import sys
import tempfile
import weakref
from pathlib import Path

import torch

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parents[1] / "src")]

import evaluate_sft
import run_dt
import sft_data
import train_sft
import transfer
from accelerate import Accelerator
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

WORDS = [f"w{i}" for i in range(200)]


def fake_mmlu_pro(_name):
    rng = random.Random(1)
    rows = []
    for category in ("biology", "computer science"):
        for _ in range(60):
            q = rng.sample(WORDS, 8)
            rows.append({"category": category, "question": " ".join(q), "options": [q[0], *rng.sample(WORDS, 3)],
                         "answer_index": 0})

    class Rows(list):
        def __getitem__(self, key):
            return [r[key] for r in self] if isinstance(key, str) else super().__getitem__(key)

    return {"test": Rows(rows)}


def save_tiny_model(folder):
    vocab = {w: i for i, w in enumerate(["<bos>", "<eos>", "<unk>", *WORDS])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 0)])
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>",
                            unk_token="<unk>").save_pretrained(folder)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=256, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, bos_token_id=0,
                                 eos_token_id=1)).to(torch.bfloat16).save_pretrained(folder)


def run(out, name, *flags):
    sys.argv = ["run_dt.py", "--run", name, "--out", str(out), "--steps", "20", *flags]
    run_dt.main()
    return list(csv.DictReader(open(out / name / "results.csv")))


def masks(out, name):
    import apply_mask
    return torch.cat([m.bool().flatten() for t in sorted((out / name / "masks").iterdir())
                      for m in apply_mask.load_mask(mask_dir=str(t)).values()])


def watch_live_models():
    """Fail when a model from an earlier category is still in memory (this filled the GPU on Dec 21)."""
    seen, load = [], evaluate_sft.load_model

    def load_model(path, accelerator):
        gc.collect()
        alive = sum(ref() is not None for ref in seen)
        assert alive == 0, f"{alive} old models are still in memory"
        model = load(path, accelerator)
        seen.append(weakref.ref(model))
        return model

    evaluate_sft.load_model = load_model


def main():
    watch_live_models()
    sft_data.load_dataset = fake_mmlu_pro
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save_tiny_model(tmp / "model")
        train_sft.MODEL_NAME_TO_PATH["llama1b"] = str(tmp / "model")
        sparsity = ["--init_sparsity", "0.01"]
        base = run(tmp, "base", "--method", "base")
        wanda = run(tmp, "wanda", "--method", "dt", *sparsity)
        rand0 = run(tmp, "rand0", "--method", "dt", "--init", "random", *sparsity)
        run(tmp, "rand1", "--method", "dt", "--init", "random", "--train_seed", "1", *sparsity)
        run(tmp, "wanda_again", "--method", "dt", *sparsity)
        fft = run(tmp, "fft", "--method", "fft")
        copy = run(tmp, "released", "--method", "released", "--masks_dir", str(tmp / "wanda" / "masks"))

        assert len(base) == len(wanda) == len(fft) == 2

        # Same seed: Wanda and random must see the same batches, so the first losses are almost equal.
        first = [json.loads((tmp / r / "biology.json").read_text())["losses"][0][1] for r in ("wanda", "rand0", "rand1")]
        assert abs(first[0] - first[1]) < 0.1 * abs(first[0] - first[2]), f"batch order differs: {first}"

        start = run(tmp, "untrained", "--method", "dt", "--steps", "0", *sparsity)
        assert all(r["start_deleted"] == r["end_deleted"] for r in start), "no training must keep the start masks"
        assert [r["start_deleted"] for r in start] == [r["start_deleted"] for r in wanda]
        moved = run(tmp, "shuffled", "--method", "released", "--shuffle_masks", "--masks_dir", str(tmp / "wanda" / "masks"))
        assert [r["end_deleted"] for r in moved] == [r["end_deleted"] for r in wanda], "shuffling must keep the count"

        # Transfer matrix: its diagonal must equal the normal score.
        sys.argv = ["transfer.py", "--masks_dir", str(tmp / "wanda" / "masks"), "--out", str(tmp / "transfer")]
        transfer.main()
        for row in wanda:
            cell = json.loads((tmp / "transfer" / f"{row['category'].replace(' ', '_')}.json").read_text())[row["category"]]
            assert len(cell["correct_ids"]) == int(row["correct"]), "transfer diagonal differs from the normal score"
        assert torch.equal(masks(tmp, "wanda"), masks(tmp, "wanda_again")), "same seed must give the same masks"
        assert not torch.equal(masks(tmp, "wanda"), masks(tmp, "rand0")), "random init must differ from Wanda"
        assert not torch.equal(masks(tmp, "rand0"), masks(tmp, "rand1")), "training seed must change the masks"
        starts = [float(r["start_deleted"]) for r in (*wanda, *rand0)]
        assert max(starts) - min(starts) < 1e-3, f"Wanda and random must start equally sparse: {starts}"
        assert [r["accuracy"] for r in copy] == [r["accuracy"] for r in wanda], "saved masks must score the same"
        assert not any((tmp / "fft" / "models").iterdir()), "fine-tuned models must be deleted"
        result = json.loads((tmp / "wanda" / "biology.json").read_text())
        assert [step for step, _ in result["losses"]] == [10, 20]

        # Our per-question scoring against the authors' scorer on the same model and split.
        accelerator = Accelerator(mixed_precision="bf16")
        tok = train_sft.load_tokenizer("llama1b")
        splits = train_sft.build_splits("mmlu_pro", tok, seed=0, data_dir=None)
        model = evaluate_sft.load_model(str(tmp / "model"), accelerator)
        for row in base:
            data = [d for d in splits.test if d["task"] == row["category"]]
            with torch.no_grad():
                theirs = evaluate_sft.eval_mmlu_pro(
                    model=model, data=data, accelerator=accelerator,
                    collate_fn=lambda b: sft_data.collate_mmlu_pro_test(b, pad_token_id=tok.pad_token_id))
            assert abs(theirs - float(row["accuracy"])) < 1e-9, (theirs, row["accuracy"])

        before = (tmp / "wanda" / "biology.json").stat().st_mtime_ns
        run(tmp, "wanda", "--method", "dt", *sparsity)
        assert before == (tmp / "wanda" / "biology.json").stat().st_mtime_ns, "a finished category must be skipped"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
