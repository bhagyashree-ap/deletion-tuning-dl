"""MMLU-Pro data: the authors' split from a local parquet, training sets, and the four evaluation variants.

Everything is built with the authors' code (deleting-weights, ``src/sft_data.py``, MIT; vendored in ``third_party/``):

- The split is their ``sft_data.MMLUProSplits``, run on a local copy of the TIGER-Lab/MMLU-Pro test parquet: while it
  is built, ``sft_data.load_dataset`` is replaced by a function that returns the parquet's rows, in file order, as an
  in-memory ``datasets.Dataset``. Their code then shuffles each category with ``random.seed(seed)`` (note: this
  reseeds Python's global ``random``), keeps the first 25% (rounded up) as test questions and tokenizes every option.
- Training samples are their ``{question}\\n{answer}`` encoding (``encode_mmlu_pro``, loss on the answer tokens) with
  their length filter. The question-shuffled control keeps exactly those answers in their order and pairs each with the
  question of another kept training example of the same task (a random derangement), without filtering again.
- Evaluation samples are their test samples (``splits.test``, one per question and option) and three variants of them
  that remove the question or prepend the BOS token (``eval_samples``).
"""

import hashlib
import random
from unittest import mock

import datasets
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

import sft_data
import train_sft

from dmask import paths

VARIANTS = ("plain", "null", "bos", "bos_null")
HUB_DATASET = "TIGER-Lab/MMLU-Pro"


def load_tokenizer(model_path: str) -> PreTrainedTokenizerFast:
    """Load the tokenizer as the authors do (``train_sft.load_tokenizer``): left padding, EOS as the pad token.

    The authors assert that the files define no pad token (Meta's do not). Some mirrors (unsloth's) define one; it is
    overridden in the same way, and the files' value is kept in ``tokenizer.file_pad_token`` for the run records.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    assert isinstance(tokenizer, PreTrainedTokenizerFast), type(tokenizer)
    tokenizer.file_pad_token = tokenizer.pad_token  # None in Meta's files
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    # The authors' sft_data.tokenize() asserts that the encoding starts with BOS, then strips it.
    assert tokenizer("x")["input_ids"][0] == tokenizer.bos_token_id, "the tokenizer must prepend BOS"
    return tokenizer


def tokenizer_info(tokenizer: PreTrainedTokenizerFast) -> dict:
    """Return the tokenizer facts a run records: path, special tokens with their ids, and the files' own pad token."""
    return {
        "path": tokenizer.name_or_path,
        "bos": [tokenizer.bos_token, tokenizer.bos_token_id],
        "eos": [tokenizer.eos_token, tokenizer.eos_token_id],
        "pad": [tokenizer.pad_token, tokenizer.pad_token_id],
        "file_pad_token": getattr(tokenizer, "file_pad_token", None),
        "padding_side": tokenizer.padding_side,
    }


def read_parquet_rows(parquet_path: str) -> list[dict]:
    """Return the rows of the MMLU-Pro parquet as dicts, in file order."""
    return pq.read_table(parquet_path).to_pylist()


def build_splits(tokenizer: PreTrainedTokenizerFast, parquet_path: str, seed: int = 0) -> sft_data.MMLUProSplits:
    """Build the authors' MMLU-Pro split (``sft_data.MMLUProSplits``) from a local parquet instead of the Hub.

    Uses the authors' settings (``train_sft.MAX_SEQ_LEN["mmlu_pro"]``, ``train_sft.EVAL_RATIO``). ``seed`` is the
    split seed (always 0 in our runs, as in the paper).
    """
    rows = read_parquet_rows(parquet_path)

    def load_local(path: str) -> dict[str, datasets.Dataset]:
        """Stand-in for ``datasets.load_dataset("TIGER-Lab/MMLU-Pro")``: the local rows as the test split."""
        assert path == HUB_DATASET, path
        return {"test": datasets.Dataset.from_list(rows)}

    with mock.patch.object(sft_data, "load_dataset", load_local):
        splits = sft_data.MMLUProSplits(seed=seed, tokenizer=tokenizer, max_seq_len=train_sft.MAX_SEQ_LEN["mmlu_pro"],
                                        eval_ratio=train_sft.EVAL_RATIO)
    assert tuple(splits.tasks) == paths.TASKS, splits.tasks
    return splits


def split_info(splits: sft_data.MMLUProSplits, parquet_path: str, seed: int) -> dict:
    """Return what a run records about its split: parquet hash, seed, questions per task, sample counts."""
    with open(parquet_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    test_questions = {task: len({d["test_idx"] for d in splits.test if d["task"] == task}) for task in splits.tasks}
    return {
        "parquet": parquet_path,
        "parquet_sha256": sha256,
        "split_seed": seed,
        "test_questions": test_questions,
        "train_questions": {task: len(splits.train_pairs[task]) for task in splits.tasks},
        "test_samples": len(splits.test),
        "max_seq_len": splits.max_seq_len,
    }


def derangement(n: int, rng: random.Random) -> list[int]:
    """Return a uniformly random permutation of ``range(n)`` without fixed points (rejection sampling, ~e tries)."""
    if n < 2:
        raise ValueError(f"a set of {n} element(s) has no derangement")
    perm = list(range(n))
    while True:
        rng.shuffle(perm)
        if all(i != p for i, p in enumerate(perm)):
            return perm


def kept_train_pairs(splits: sft_data.MMLUProSplits, task: str) -> list[dict]:
    """Return the task's training pairs that the authors' length filter keeps, in order.

    These are the pairs behind ``splits.train_set(task)``: their ``encode_mmlu_pro`` encoding has at most
    ``splits.max_seq_len`` tokens.
    """
    return [p for p in splits.train_pairs[task]
            if len(sft_data.encode_mmlu_pro(question=p["input"], answer=p["output"], tokenizer=splits.tokenizer,
                                            delimiter_ids=splits.delimiter_ids)["input_ids"]) <= splits.max_seq_len]


def train_set(splits: sft_data.MMLUProSplits, task: str, shuffle_questions: bool = False,
              shuffle_seed: int = 0) -> list[dict]:
    """Return a task's training samples: the authors' ``splits.train_set(task)``, or the question-shuffled control.

    The control keeps exactly the authors' training answers, in their order: among the pairs their length filter keeps
    (``kept_train_pairs``), answer i is paired with the question of kept pair ``perm[i]``, where ``perm`` is a random
    derangement of them drawn from ``random.Random(shuffle_seed)`` (no answer keeps its own question). The samples are
    encoded with the authors' ``encode_mmlu_pro`` and not filtered again, so a re-paired sample can be longer than
    ``splits.max_seq_len``.
    """
    if not shuffle_questions:
        return splits.train_set(task=task)
    pairs = kept_train_pairs(splits, task)
    perm = derangement(len(pairs), random.Random(shuffle_seed))
    return [sft_data.encode_mmlu_pro(question=pairs[q]["input"], answer=pair["output"], tokenizer=splits.tokenizer,
                                     delimiter_ids=splits.delimiter_ids)
            for pair, q in zip(pairs, perm)]


def prepend_bos(sample: dict[str, torch.Tensor], bos_id: int) -> dict[str, torch.Tensor]:
    """Return a copy of an encoded sample with the BOS token prepended (attended to, never a label)."""
    return {
        "input_ids": torch.cat([torch.tensor([bos_id], dtype=sample["input_ids"].dtype), sample["input_ids"]]),
        "attention_mask": torch.cat([torch.ones(1, dtype=sample["attention_mask"].dtype), sample["attention_mask"]]),
        "label_ids": torch.cat([torch.tensor([-100], dtype=sample["label_ids"].dtype), sample["label_ids"]]),
    }


def eval_samples(splits: sft_data.MMLUProSplits, variant: str) -> list[dict]:
    """Return one evaluation sample per entry of the authors' ``splits.test`` (same order), in one variant.

    - ``plain``: the authors' sample unchanged: ``{question}\\n{option}`` without BOS, loss on the option tokens.
    - ``null``: the delimiter ``\\n`` alone as the prompt, then the option's tokens (``sft_data.tokenize``, as the
      authors encode it): the option's likelihood without the question.
    - ``bos``: ``plain`` with the BOS token prepended.
    - ``bos_null``: ``null`` with the BOS token prepended.

    Each sample keeps task, test_idx, option and correct_option, and gets ``opt_idx``, the option's position among
    its question's options (the options of a question are consecutive in ``splits.test``).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    samples = []
    previous, opt_idx = None, 0
    for d in splits.test:
        question = (d["task"], d["test_idx"])
        opt_idx = opt_idx + 1 if question == previous else 0
        previous = question
        if variant in ("plain", "bos"):
            encoded = {key: d[key] for key in ("input_ids", "attention_mask", "label_ids")}
        else:
            option_ids = sft_data.tokenize(text=d["option"], tokenizer=splits.tokenizer,
                                           max_length=sft_data.MAX_PART_LEN)
            encoded = sft_data.encode(prompt_ids=splits.delimiter_ids, answer_ids=option_ids)
        if variant in ("bos", "bos_null"):
            encoded = prepend_bos(encoded, bos_id=splits.tokenizer.bos_token_id)
        samples.append({**encoded, "task": d["task"], "test_idx": d["test_idx"], "opt_idx": opt_idx,
                        "option": d["option"], "correct_option": d["correct_option"]})
    return samples


def first_questions(samples: list[dict], n: int) -> list[dict]:
    """Keep the samples (all options) of the first ``n`` test questions of each task (tests and smoke test only)."""
    kept: dict[str, set] = {}
    out = []
    for d in samples:
        questions = kept.setdefault(d["task"], set())
        if d["test_idx"] not in questions and len(questions) < n:
            questions.add(d["test_idx"])
        if d["test_idx"] in questions:
            out.append(d)
    return out


def task_samples(samples: list[dict], task: str) -> list[dict]:
    """Return one task's samples in data order, selected as the authors do (``d["task"] == task``)."""
    return [d for d in samples if d["task"] == task]
