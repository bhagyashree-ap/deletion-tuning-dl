"""Tests for analysis.questions and analysis.shortcut: the rebuilt split, option lengths, the length rules."""

import pandas as pd
import pytest

from analysis import questions, shortcut
from dmask import paths


def tiny_options() -> pd.DataFrame:
    """Two questions with known rule outcomes (built like questions.option_table)."""
    rows = []
    for test_idx, (options, answer) in enumerate([(["aa", "bbb", "ccc", "d"], 1), (["X", "x ", "longer"], 0)]):
        for opt_idx, option in enumerate(options):
            rows.append({"task": "biology", "task_index": 0, "test_idx": test_idx, "opt_idx": opt_idx,
                         "question_id": test_idx, "question": "q", "option": option, "answer_index": answer,
                         "is_answer": opt_idx == answer,
                         "correct": option.strip().lower() == options[answer].strip().lower(),
                         "n_options": len(options), "n_char": len(option)})
    return pd.DataFrame(rows)


def test_rules_on_known_questions():
    rules = shortcut.question_rules(tiny_options()).set_index("test_idx")
    q0, q1 = rules.loc[0], rules.loc[1]
    # q0: "bbb" (answer) and "ccc" tie for longest; "d" is the shortest
    assert (q0["longest_char"], q0["longest_first_char"], q0["shortest_char"]) == (0.5, 1.0, 0.0)
    assert q0["rel_char"] == "tied_longest" and q0["n_longest_char"] == 2
    assert q0["chance"] == 0.25 == q0["chance_authors"]
    # q1: "X" and "x " are both correct under the authors' rule; "longer" is the unique longest
    assert (q1["longest_char"], q1["longest_first_char"], q1["shortest_char"]) == (0.0, 0.0, 1.0)
    assert q1["rel_char"] == "shorter"
    assert q1["chance_authors"] == pytest.approx(2 / 3) and q1["chance"] == pytest.approx(1 / 3)
    summary = shortcut.summarize(shortcut.question_rules(tiny_options()))
    assert summary.loc["biology", "longest_char"] == pytest.approx(25.0)
    assert summary.loc["macro", "share_tied_longest_char"] == pytest.approx(50.0)
    assert summary.loc["pooled", "n_questions"] == 2


def test_split_sizes_equal_table9(parquet_rows):
    assert questions.split_sizes(parquet_rows, seed=0) == paths.TABLE9_SPLIT
    assert len(parquet_rows) == paths.MMLU_PRO_ROWS


def test_constants_equal_the_authors():
    import sft_data
    import train_sft
    assert questions.EVAL_RATIO == train_sft.EVAL_RATIO
    assert questions.MAX_PART_LEN == sft_data.MAX_PART_LEN


def test_split_and_lengths_equal_the_authors_split(parquet_rows, length_tokenizer):
    """The rebuilt split equals dmask.data.build_splits (the authors' MMLUProSplits), option by option, and the
    token lengths equal the evaluation's label counts."""
    from dmask import data
    tokenizer = data.load_tokenizer(paths.default_model_path())
    splits = data.build_splits(tokenizer, paths.default_mmlu_parquet(), seed=0)
    table = questions.option_table(seed=0, rows=parquet_rows, tokenizer=length_tokenizer)
    theirs = [(d["task"], d["test_idx"], d["option"], d["correct_option"]) for d in splits.test]
    answers = table[table["is_answer"]].set_index(["task", "test_idx"])["option"]
    ours = [(r.task, r.test_idx, r.option, answers[(r.task, r.test_idx)]) for r in table.itertuples()]
    assert ours == theirs
    split = questions.split(parquet_rows, seed=0)
    for task in paths.TASKS:
        assert [(r["question"], r["options"][r["answer_index"]]) for r in split[task][1]] == \
            [(p["input"], p["output"]) for p in splits.train_pairs[task]]
    labels = [int((d["label_ids"][1:] != -100).sum()) for d in data.eval_samples(splits, "plain")]
    assert table["n_tok"].tolist() == labels
    correct = [d["option"].strip().lower() == d["correct_option"].strip().lower() for d in splits.test]
    assert table["correct"].tolist() == correct


def test_known_shortcut_values(parquet_rows):
    """The numbers in docs/plan.md and NOTES.md (characters, seed-0 split)."""
    summary = shortcut.seed_summary(0, parquet_rows, tokenizer=None)
    macro, pooled = summary.loc["macro"], summary.loc["pooled"]
    assert round(macro["longest_char_index"], 2) == 19.97  # random tie-break, dataset answer
    assert round(macro["longest_first_char_index"], 2) == 20.28
    assert round(macro["longest_char"], 2) == 20.01  # the authors' text rule (repeated options)
    assert round(macro["longest_first_char"], 2) == 20.32
    assert round(macro["chance"], 2) == 11.28
    assert round(pooled["share_shorter_char"], 1) == 58.3
    assert round(pooled["share_unique_longest_char"], 1) == 14.9
    assert pooled["n_questions"] == 3014
    assert round(summary.loc["biology", "longest_char_index"]) == 43
    assert round(summary.loc["psychology", "longest_char_index"]) == 38
    assert round(summary.loc["math", "longest_char_index"], 1) == 10.7
    for seed, expected in ((1, 18.65), (2, 18.28)):
        assert round(shortcut.seed_summary(seed, parquet_rows, None).loc["macro", "longest_char_index"], 2) == expected


def test_cli_writes_csv(tmp_path, parquet_rows):
    shortcut.main(["--seeds", "0", "--no_tokens", "--out", str(tmp_path)])
    table = pd.read_csv(tmp_path / "shortcut_seed0.csv", index_col="task")
    assert list(table.index) == [*paths.TASKS, "macro", "pooled"]
    assert round(table.loc["macro", "longest_char_index"], 2) == 19.97
    assert (tmp_path / "shortcut_seeds.csv").is_file()


def test_repeated_test_questions(parquet_rows):
    """The seed-0 test questions that repeat a training question of their category (review finding STATS-1)."""
    counts = questions.repeat_counts(0, parquet_rows)
    assert counts["repeats"] == {"n": 92, "per_task": {"health": 46, "law": 46}}
    assert counts["repeated_questions"] == {"n": 128, "per_task": {
        "biology": 22, "business": 2, "economics": 2, "health": 49, "law": 46, "math": 1, "philosophy": 1,
        "physics": 4, "psychology": 1}}
    assert counts["verbatim_repeats"] == {"n": 38, "per_task": {"health": 11, "law": 27}}
    assert counts["verbatim_questions"]["n"] == 74
    assert counts == questions.repeat_counts()  # the cached default parquet gives the same
    # Independent check: the keys point at test questions whose stripped text and answer appear in the training
    # questions of the same category (and no other test question does).
    keys = set(questions.repeated_test_keys("repeats", 0, parquet_rows).tolist())
    found = set()
    for task, (test, train) in questions.split(parquet_rows, 0).items():
        seen = {(row["question"].strip(), row["options"][row["answer_index"]].strip()) for row in train}
        found |= {(paths.task_index(task), i) for i, row in enumerate(test)
                  if (row["question"].strip(), row["options"][row["answer_index"]].strip()) in seen}
    assert found == keys
    with pytest.raises(ValueError):
        questions.repeated_test_keys("all_of_them")
