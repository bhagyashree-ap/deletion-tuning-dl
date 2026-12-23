"""Tests for dmask.data: the authors' split from the local parquet, training sets and evaluation variants."""

import math
import random
from collections import Counter
from unittest import mock

import datasets
import pyarrow.parquet as pq
import pytest
import sft_data
import torch
import train_sft

from dmask import data, paths


def assert_same_samples(ours: list[dict], theirs: list[dict]) -> None:
    """Assert that two lists of encoded samples are identical (tensors and metadata)."""
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert a.keys() == b.keys()
        for key in a:
            if isinstance(a[key], torch.Tensor):
                assert torch.equal(a[key], b[key]), key
            else:
                assert a[key] == b[key], key


def test_split_equals_the_authors_hub_loading_path(splits, tokenizer, parquet_path, tmp_path):
    """Our in-memory rows give exactly what the authors' code builds from a datasets.load_dataset() call.

    The Hub serves MMLU-Pro as parquet through the packaged parquet builder; here that builder reads the same file.
    """
    def hub_like_load_dataset(path):
        assert path == "TIGER-Lab/MMLU-Pro"
        return datasets.load_dataset("parquet", data_files={"test": parquet_path}, cache_dir=str(tmp_path))

    with mock.patch.object(sft_data, "load_dataset", hub_like_load_dataset):
        theirs = sft_data.MMLUProSplits(seed=0, tokenizer=tokenizer, max_seq_len=train_sft.MAX_SEQ_LEN["mmlu_pro"],
                                        eval_ratio=train_sft.EVAL_RATIO)
    assert splits.tasks == theirs.tasks == list(paths.TASKS)
    assert splits.train_pairs == theirs.train_pairs
    assert splits.max_seq_len == theirs.max_seq_len
    assert torch.equal(splits.delimiter_ids, theirs.delimiter_ids)
    assert_same_samples(splits.test, theirs.test)


def test_split_matches_a_direct_reading_of_the_algorithm(splits, parquet_path):
    """Per task: seeded shuffle, first ceil(25%) are test questions, the rest (shuffled again) the train pairs."""
    rows = pq.read_table(parquet_path).to_pylist()
    expected_test = []  # (task, test_idx, option, correct option) in data order
    for task in paths.TASKS:
        questions = [r for r in rows if r["category"] == task]
        random.seed(0)
        random.shuffle(questions)
        num_test = math.ceil(len(questions) * 0.25)
        train = questions[num_test:]
        random.seed(0)
        random.shuffle(train)
        assert [(p["input"], p["output"]) for p in splits.train_pairs[task]] == [
            (q["question"], q["options"][q["answer_index"]]) for q in train]
        for test_idx, q in enumerate(questions[:num_test]):
            expected_test += [(task, test_idx, option, q["options"][q["answer_index"]]) for option in q["options"]]
    assert [(d["task"], d["test_idx"], d["option"], d["correct_option"]) for d in splits.test] == expected_test


def test_table9_counts(splits, parquet_path):
    info = data.split_info(splits, parquet_path, seed=0)
    for task in paths.TASKS:
        assert (info["test_questions"][task], info["train_questions"][task]) == paths.TABLE9_SPLIT[task], task
    assert info["parquet_sha256"] == paths.MMLU_PRO_SHA256


def test_tokenizer_follows_the_authors(tokenizer):
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token == tokenizer.eos_token
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert tokenizer("Hello")["input_ids"][0] == tokenizer.bos_token_id
    info = data.tokenizer_info(tokenizer)
    assert info["pad"] == info["eos"]
    # Meta's files define no pad token (the authors assert it); unsloth's define one, which is recorded.
    assert info["file_pad_token"] in (None, "<|finetune_right_pad_id|>")


def test_eval_variants_token_layout(splits, tokenizer):
    variants = {v: data.eval_samples(splits, v) for v in data.VARIANTS}
    delimiter = splits.delimiter_ids.tolist()
    bos = tokenizer.bos_token_id
    assert delimiter == tokenizer("\n")["input_ids"][1:]
    for i, d in enumerate(splits.test):
        plain, null, bos_plain, bos_null = (variants[v][i] for v in data.VARIANTS)
        answer = d["input_ids"][d["label_ids"] != -100].tolist()
        for sample in (plain, null, bos_plain, bos_null):
            assert sample["input_ids"][sample["label_ids"] != -100].tolist() == answer
            assert sample["attention_mask"].tolist() == [1] * len(sample["input_ids"])
            assert (sample["task"], sample["test_idx"], sample["option"], sample["correct_option"]) == (
                d["task"], d["test_idx"], d["option"], d["correct_option"])
        assert plain["input_ids"] is d["input_ids"] and plain["label_ids"] is d["label_ids"]
        assert null["input_ids"].tolist() == delimiter + answer
        assert null["label_ids"].tolist() == [-100] * len(delimiter) + answer
        assert bos_plain["input_ids"].tolist() == [bos] + d["input_ids"].tolist()
        assert bos_plain["label_ids"].tolist() == [-100] + d["label_ids"].tolist()
        assert bos_null["input_ids"].tolist() == [bos] + null["input_ids"].tolist()
        assert bos_null["label_ids"].tolist() == [-100] + null["label_ids"].tolist()
    # The option tokens are the authors' tokenize(option), as in the plain sample.
    d = splits.test[0]
    option_ids = sft_data.tokenize(text=d["option"], tokenizer=tokenizer, max_length=sft_data.MAX_PART_LEN)
    assert variants["null"][0]["input_ids"].tolist() == delimiter + option_ids.tolist()


def test_opt_idx_numbers_the_options_of_each_question(splits):
    samples = data.eval_samples(splits, "plain")
    by_question: dict[tuple, list[int]] = {}
    for d in samples:
        by_question.setdefault((d["task"], d["test_idx"]), []).append(d["opt_idx"])
    assert all(opt == list(range(len(opt))) for opt in by_question.values())
    assert len(by_question) == 3014
    # Options of a question are consecutive in splits.test, so the numbering above saw each question once.
    keys = [(d["task"], d["test_idx"]) for d in samples]
    assert sum(1 for i in range(1, len(keys)) if keys[i] != keys[i - 1]) + 1 == len(by_question)


def test_first_questions_and_task_samples(splits):
    samples = data.eval_samples(splits, "plain")
    kept = data.first_questions(samples, 2)
    for task in paths.TASKS:
        task_kept = data.task_samples(kept, task)
        all_questions = list(dict.fromkeys(d["test_idx"] for d in data.task_samples(samples, task)))
        assert list(dict.fromkeys(d["test_idx"] for d in task_kept)) == all_questions[:2]
        assert [d["opt_idx"] for d in task_kept if d["test_idx"] == all_questions[0]] == list(
            range(sum(d["test_idx"] == all_questions[0] for d in task_kept)))


def test_derangement_properties():
    for n in (2, 3, 10, 500):
        for seed in range(5):
            perm = data.derangement(n, random.Random(seed))
            assert sorted(perm) == list(range(n))
            assert all(i != p for i, p in enumerate(perm))
    assert data.derangement(100, random.Random(1)) == data.derangement(100, random.Random(1))
    assert data.derangement(100, random.Random(1)) != data.derangement(100, random.Random(2))
    # Uniform over derangements: the two derangements of 3 elements are about equally likely.
    counts = Counter(tuple(data.derangement(3, random.Random(seed))) for seed in range(2000))
    assert set(counts) == {(1, 2, 0), (2, 0, 1)}
    assert abs(counts[(1, 2, 0)] - 1000) < 150
    with pytest.raises(ValueError):
        data.derangement(1, random.Random(0))


def prompt_and_answer(sample: dict) -> tuple[list[int], list[int]]:
    """Return a training sample's prompt ids (question + delimiter) and answer ids."""
    return (sample["input_ids"][sample["label_ids"] == -100].tolist(),
            sample["input_ids"][sample["label_ids"] != -100].tolist())


DROPPED_BY_LENGTH = {"engineering": 5, "health": 2, "history": 2, "law": 1}  # training pairs the length filter drops


@pytest.mark.parametrize("task", ["other", *DROPPED_BY_LENGTH])
def test_question_shuffled_train_set(splits, task):
    """The control trains on the plain set's answers, in their order, each with another kept training question.

    The derangement runs over the pairs the length filter keeps, so in the tasks where it drops pairs the shuffled
    set still has exactly the plain answers (and the DataLoader draws the same answers as in the plain run).
    """
    plain = data.train_set(splits, task)
    assert len(splits.train_pairs[task]) - len(plain) == DROPPED_BY_LENGTH.get(task, 0)
    shuffled = data.train_set(splits, task, shuffle_questions=True, shuffle_seed=0)
    plain_parts = [prompt_and_answer(s) for s in plain]
    shuffled_parts = [prompt_and_answer(s) for s in shuffled]
    assert [answer for _, answer in shuffled_parts] == [answer for _, answer in plain_parts]  # same answers, order
    perm = data.derangement(len(plain), random.Random(0))
    for i, (prompt, _) in enumerate(shuffled_parts):
        assert prompt == plain_parts[perm[i]][0]  # the question of another kept training example of the task,
        assert prompt != plain_parts[i][0]  # never the answer's own question
    # Not filtered again, but with seed 0 (the runs' setting) no re-paired sample is longer than the authors' limit:
    # the longest has 575 tokens (engineering; the longest plain sample has 573).
    assert max(len(s["input_ids"]) for s in shuffled) <= splits.max_seq_len


def test_question_shuffled_samples_are_not_filtered_again(splits):
    """A re-paired sample longer than the authors' limit is kept: shuffle seed 5 makes one in engineering."""
    plain = data.train_set(splits, "engineering")
    shuffled = data.train_set(splits, "engineering", shuffle_questions=True, shuffle_seed=5)
    assert [prompt_and_answer(s)[1] for s in shuffled] == [prompt_and_answer(s)[1] for s in plain]
    lengths = sorted(len(s["input_ids"]) for s in shuffled)
    assert lengths[-1] == 627 > splits.max_seq_len >= lengths[-2]


def test_question_shuffle_seed(splits):
    """The re-pairing depends on shuffle_seed alone; without shuffling, the set is the authors' train_set itself."""
    task = "other"
    shuffled = data.train_set(splits, task, shuffle_questions=True, shuffle_seed=0)
    assert_same_samples(data.train_set(splits, task, shuffle_questions=True, shuffle_seed=0), shuffled)
    other_seed = data.train_set(splits, task, shuffle_questions=True, shuffle_seed=1)
    assert any(not torch.equal(a["input_ids"], b["input_ids"]) for a, b in zip(shuffled, other_seed))
    assert_same_samples(data.train_set(splits, task), splits.train_set(task=task))
