"""Offline CPU checks of the data directory assembled by ``python -m dmask.fetch``.

    python -m dmask.check_setup [--data DIR] [--hash]

DIR defaults to ``$DL3_DATA``, else ``~/dl3_data``. Five checks, each printing PASS or FAIL with its numbers:

1. files: every file of configs/pins.json is present with its pinned size (with ``--hash`` also its sha256 and git
   blob id; this reads 2.5 GB), ``model/`` holds no other file, and ``model/.complete`` (written by fetch) exists.
2. model and tokenizer: 16 layers with gate_proj weights of shape [8192, 2048] in bf16; Meta's tokenizer files:
   ``tokenizer(text)`` prepends BOS (128000), no pad token is set, eos is <|eot_id|> (128009).
3. token ids: every string of configs/token_ids.json encodes to its stored ids.
4. MMLU-Pro: 12,032 rows in 14 categories, and the paper's seed-0 split (DESIGN.md section 2, the paper's Table 9)
   rebuilt with the authors' algorithm: per category, the rows in data order are shuffled after ``random.seed(0)``
   and the first ceil(25%) are the test set. Test membership is compared with a fingerprint.
5. masks: each of the 14 released masks decodes with the authors' ``apply_mask.load_mask`` into 16 gate_proj keep
   masks of shape [8192, 2048], deletes 0.70-1.00% of the weights, and matches the counts in its config.json.

The last line is ``CHECK_SETUP OK`` only if every check passed (exit code 0), else ``CHECK_SETUP FAILED``.
The module is self-contained on purpose (no other dmask module): it checks what the other modules rely on.
Needs third_party/deleting_weights/src on PYTHONPATH (for apply_mask).
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
PINS = REPO_ROOT / "configs" / "pins.json"
TOKEN_IDS = REPO_ROOT / "configs" / "token_ids.json"

N_LAYERS = 16
GATE_SHAPE = (8192, 2048)  # gate_proj weight: [intermediate_size, hidden_size]
BOS_ID, EOS_TOKEN, EOS_ID = 128000, "<|eot_id|>", 128009
DELETED_FRACTION_RANGE = (0.0070, 0.0100)  # per released mask (observed: 0.75-0.98%)
N_ROWS = 12032
EVAL_RATIO = 0.25  # the authors' test fraction per category
# (test, train) questions per category for split seed 0: DESIGN.md section 2 = the paper's Table 9.
SPLIT0_COUNTS = {
    "biology": (180, 537), "business": (198, 591), "chemistry": (283, 849), "computer science": (103, 307),
    "economics": (211, 633), "engineering": (243, 726), "health": (205, 613), "history": (96, 285),
    "law": (276, 825), "math": (338, 1013), "other": (231, 693), "philosophy": (125, 374),
    "physics": (325, 974), "psychology": (200, 598),
}
TASKS = sorted(SPLIT0_COUNTS)
# sha256 of the seed-0 test question_ids, in split order, one per line (categories in TASKS order). Computed on the
# pinned parquet and cross-checked against the authors' sft_data.MMLUProSplits (tests/test_fetch.py).
SPLIT0_TEST_IDS_SHA256 = "209956194e26c7195430e26db7a321d5cdf6bca0a228b3bc17732bb5a194badc"


class CheckFailed(Exception):
    """A setup check found a problem."""


def require(condition: bool, message: str) -> None:
    """Raise CheckFailed(message) unless the condition holds."""
    if not condition:
        raise CheckFailed(message)


def describe(exc: Exception) -> str:
    """A one-line message for a failed check: the CheckFailed text, or the type and text of a crash."""
    return str(exc) if isinstance(exc, CheckFailed) else f"{type(exc).__name__}: {exc}"


def default_data() -> Path:
    """The data directory: ``$DL3_DATA`` if set, else ``~/dl3_data`` (DESIGN.md section 2)."""
    return Path(os.environ.get("DL3_DATA") or Path.home() / "dl3_data")


def file_hashes(path: Path, chunk_size: int = 1 << 24) -> dict:
    """Return the sha256 and the git blob id (sha1 of ``b"blob <size>\\0" + content``) of a file."""
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return {"sha256": sha256.hexdigest(), "git_sha1": git_sha1.hexdigest()}


def authors_split(rows: list[dict], seed: int = 0, eval_ratio: float = EVAL_RATIO) -> dict[str, tuple[list, list]]:
    """Split rows per category as the authors' ``sft_data.MMLUProSplits`` does; return {category: (test, train)}.

    Categories in sorted order; per category, the rows in data order are shuffled by a generator seeded with
    ``seed`` (the same permutation as the authors' ``random.seed(seed); random.shuffle(rows)``), and the first
    ``ceil(len * eval_ratio)`` rows are the test set.
    """
    split = {}
    for task in sorted({row["category"] for row in rows}):
        task_rows = [row for row in rows if row["category"] == task]
        random.Random(seed).shuffle(task_rows)
        num_test = math.ceil(len(task_rows) * eval_ratio)
        split[task] = (task_rows[:num_test], task_rows[num_test:])
    return split


def split_fingerprint(split: dict[str, tuple[list, list]]) -> str:
    """sha256 of the test question_ids in split order, one per line, categories in sorted order."""
    ids = [str(row["question_id"]) for task in sorted(split) for row in split[task][0]]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def check_files(data: Path, pins: dict, with_hash: bool) -> str:
    """Pinned files present with pinned sizes (and hashes), nothing else in model/, model/.complete present."""
    problems = []
    for entry in pins["files"]:
        path = data / entry["dest"]
        if not path.is_file():
            problems.append(f"{entry['dest']} missing")
        elif path.stat().st_size != entry["size"]:
            problems.append(f"{entry['dest']} has {path.stat().st_size} bytes, pinned {entry['size']}")
        elif with_hash:
            actual = file_hashes(path)
            problems += [f"{entry['dest']} {key} {actual[key]} != pinned {entry[key]}"
                         for key in ("sha256", "git_sha1") if key in entry and actual[key] != entry[key]]
    more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
    require(not problems, f"{'; '.join(problems[:5])}{more} (run python -m dmask.fetch)")
    pinned = {entry["dest"] for entry in pins["files"]}
    extra = sorted(p.name for p in (data / "model").iterdir() if not p.name.startswith(".")
                   and f"model/{p.name}" not in pinned)
    require(not extra, f"model/ holds files that are not pinned: {extra}")
    require((data / "model" / ".complete").is_file(), "model/.complete missing (run python -m dmask.fetch)")
    hashes = "sizes, sha256 and git blob ids" if with_hash else "sizes (use --hash to check hashes)"
    return f"{len(pins['files'])} pinned files present with pinned {hashes}; model/.complete present"


def check_model(model_dir: Path) -> str:
    """Config and weight shapes of the 16 gate_proj layers; BOS, pad and eos of Meta's tokenizer files."""
    config = json.loads((model_dir / "config.json").read_text())
    shape = (config["intermediate_size"], config["hidden_size"])
    require(config["num_hidden_layers"] == N_LAYERS and shape == GATE_SHAPE,
            f"config: {config['num_hidden_layers']} layers, gate_proj {shape}")
    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
        for i in range(N_LAYERS):
            weight = f.get_slice(f"model.layers.{i}.mlp.gate_proj.weight")
            require(tuple(weight.get_shape()) == GATE_SHAPE and weight.get_dtype() == "BF16",
                    f"layer {i} gate_proj: {weight.get_shape()} {weight.get_dtype()}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    first_id = tokenizer("x")["input_ids"][0]
    require(first_id == tokenizer.bos_token_id == BOS_ID, f"BOS not prepended: first id {first_id}")
    require(tokenizer.pad_token is None, f"pad token set ({tokenizer.pad_token!r}): not Meta's tokenizer files")
    require((tokenizer.eos_token, tokenizer.eos_token_id) == (EOS_TOKEN, EOS_ID),
            f"eos {tokenizer.eos_token!r} ({tokenizer.eos_token_id})")
    return (f"{N_LAYERS} gate_proj {list(GATE_SHAPE)} bf16; tokenizer prepends BOS {BOS_ID}, no pad token, "
            f"eos {EOS_TOKEN} {EOS_ID}")


def check_token_ids(model_dir: Path, token_ids_path: Path) -> str:
    """Every string of configs/token_ids.json encodes to its stored ids."""
    strings = json.loads(token_ids_path.read_text())["strings"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    wrong = [s["text"] for s in strings if tokenizer(s["text"])["input_ids"] != s["ids"]]
    require(not wrong, f"{len(wrong)} of {len(strings)} strings encode differently: {wrong}")
    return f"{len(strings)} strings encode to the stored ids"


def check_mmlu_pro(parquet: Path) -> str:
    """Row count, categories and the seed-0 split (counts per category and test membership)."""
    rows = pq.read_table(parquet, columns=["question_id", "category"]).to_pylist()
    require(len(rows) == N_ROWS, f"{len(rows)} rows, expected {N_ROWS}")
    split = authors_split(rows, seed=0)
    require(list(split) == TASKS, f"categories {list(split)}")
    counts = {task: (len(test), len(train)) for task, (test, train) in split.items()}
    wrong = {task: (counts[task], SPLIT0_COUNTS[task]) for task in TASKS if counts[task] != SPLIT0_COUNTS[task]}
    require(not wrong, f"(test, train) counts differ from Table 9: {wrong}")
    require(split_fingerprint(split) == SPLIT0_TEST_IDS_SHA256, "seed-0 test membership differs")
    n_test = sum(test for test, _ in counts.values())
    return (f"{len(rows):,} rows, {len(TASKS)} categories; seed-0 split {n_test:,} test / {len(rows) - n_test:,} "
            "train, per-category counts = Table 9, test membership fingerprint matches")


def mask_deleted_fraction(folder: Path, load_mask) -> float:
    """Decode one mask folder with ``load_mask``, check its entries, shapes and config.json counts, and return the
    fraction of gate_proj weights it deletes."""
    keep = load_mask(str(folder))
    names = {f"model.layers.{i}.mlp.gate_proj.weight" for i in range(N_LAYERS)}
    require(set(keep) == names, f"mask entries {sorted(keep)[:3]}... are not the {N_LAYERS} gate_proj weights")
    require(all(tuple(k.shape) == GATE_SHAPE for k in keep.values()), f"mask shapes are not {list(GATE_SHAPE)}")
    total = sum(k.numel() for k in keep.values())
    deleted = sum(int((~k).sum()) for k in keep.values())
    config = json.loads((folder / "config.json").read_text())
    require((config["total_params"], config["zero_params"]) == (total, deleted),
            f"config.json counts {config['total_params']}/{config['zero_params']} != decoded {total}/{deleted}")
    return deleted / total


def check_masks(mask_root: Path) -> str:
    """The 14 released masks decode with the authors' load_mask: 16 gate_proj [8192, 2048], 0.70-1.00% deleted."""
    from apply_mask import load_mask  # the authors' vendored code (third_party/deleting_weights/src)

    fractions = {}
    for task in TASKS:
        try:
            fractions[task] = mask_deleted_fraction(mask_root / task.replace(" ", "_"), load_mask)
        except Exception as exc:  # name the mask that failed
            raise CheckFailed(f"{task}: {describe(exc)}") from exc
    low, high = DELETED_FRACTION_RANGE
    outside = {task: f"{fraction:.4%}" for task, fraction in fractions.items() if not low <= fraction <= high}
    require(not outside, f"deleted fraction outside {low:.2%}-{high:.2%}: {outside}")
    return (f"{len(TASKS)} masks x {N_LAYERS} gate_proj {list(GATE_SHAPE)}; deleted "
            f"{min(fractions.values()):.2%}-{max(fractions.values()):.2%} each; counts match config.json")


def main() -> None:
    """Command-line entry point: run every check, print PASS/FAIL lines, exit 1 if any check failed."""
    parser = argparse.ArgumentParser(description="Offline CPU checks of the data assembled by dmask.fetch.")
    parser.add_argument("--data", type=Path, default=default_data(),
                        help="data directory (default: $DL3_DATA, else ~/dl3_data)")
    parser.add_argument("--hash", action="store_true",
                        help="also check the sha256 and git blob id of every pinned file (reads 2.5 GB)")
    args = parser.parse_args()
    data = args.data.expanduser()
    pins = json.loads(PINS.read_text())
    checks = [
        ("files", lambda: check_files(data, pins, args.hash)),
        ("model and tokenizer", lambda: check_model(data / "model")),
        ("token ids", lambda: check_token_ids(data / "model", TOKEN_IDS)),
        ("MMLU-Pro", lambda: check_mmlu_pro(data / "mmlu_pro" / "test.parquet")),
        ("authors' masks", lambda: check_masks(data / "authors_masks")),
    ]
    print(f"check_setup: data={data} hash={args.hash}", flush=True)
    failed = 0
    for name, check in checks:
        try:
            print(f"PASS {name}: {check()}", flush=True)
        except Exception as exc:  # a crash is a failed check too
            failed += 1
            print(f"FAIL {name}: {describe(exc)}", flush=True)
    if failed:
        print(f"CHECK_SETUP FAILED ({failed} of {len(checks)} checks)")
        sys.exit(1)
    print("CHECK_SETUP OK")


if __name__ == "__main__":
    main()
