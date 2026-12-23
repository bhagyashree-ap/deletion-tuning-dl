"""Tests for dmask.paths: environment defaults, the task list and its helpers."""

import json

import pyarrow.parquet as pq
import pytest
import train_sft

from dmask import paths, records


def test_paths_follow_dl3_data(monkeypatch, tmp_path):
    monkeypatch.setenv("DL3_DATA", str(tmp_path))
    assert paths.data_dir() == str(tmp_path)
    assert paths.default_model_path() == str(tmp_path / "model")
    assert paths.default_mmlu_parquet() == str(tmp_path / "mmlu_pro" / "test.parquet")
    assert paths.default_authors_masks() == str(tmp_path / "authors_masks")
    monkeypatch.delenv("DL3_DATA")
    assert paths.data_dir().endswith("dl3_data")


def test_tasks_are_the_sorted_parquet_categories(parquet_path):
    categories = pq.read_table(parquet_path, columns=["category"]).column("category").to_pylist()
    assert len(categories) == paths.MMLU_PRO_ROWS
    assert paths.TASKS == tuple(sorted(set(categories)))
    assert set(paths.TABLE9_SPLIT) == set(paths.TASKS)
    assert sum(test for test, _ in paths.TABLE9_SPLIT.values()) == 3014
    assert sum(train for _, train in paths.TABLE9_SPLIT.values()) == 9018


def test_task_folder_is_the_authors_rule():
    for task in paths.TASKS:
        assert paths.task_folder(task) == train_sft.task_folder(task)
    assert paths.task_folder("computer science") == "computer_science"
    assert paths.task_index("biology") == 0 and paths.task_index("psychology") == 13


def test_parse_tasks():
    assert paths.parse_tasks("all") == list(paths.TASKS)
    # Task order, not argument order; folder names accepted; duplicates dropped.
    assert paths.parse_tasks("psychology,computer_science,biology,biology") == [
        "biology", "computer science", "psychology"]
    assert paths.parse_tasks("computer science") == ["computer science"]
    with pytest.raises(ValueError):
        paths.parse_tasks("astronomy")


def test_recorded_paths_do_not_name_the_user(monkeypatch, tmp_path):
    monkeypatch.setattr(paths.getpass, "getuser", lambda: "ab1234")
    run = {"out": "/scratch/ab1234/dl3/runs/x", "roots": ["/home/ab1234/m=label", "/home/ab1234"], "user": "ab1234",
           "error": 'File "/scratch/ab1234/code/src/dmask/smoke.py", line 3\n  cd /home/ab1234\n',
           "near_misses": ["/x/ab12345/y", "/x/ab1234.old/y", "/x/xab1234/y"], "steps": [100, 200]}
    expected = {"out": "/scratch/$USER/dl3/runs/x", "roots": ["/home/$USER/m=label", "/home/$USER"], "user": "ab1234",
                "error": 'File "/scratch/$USER/code/src/dmask/smoke.py", line 3\n  cd /home/$USER\n',
                "near_misses": ["/x/ab12345/y", "/x/ab1234.old/y", "/x/xab1234/y"], "steps": [100, 200]}
    assert paths.public(run) == expected
    records.write_json(str(tmp_path / "run.json"), run)  # every JSON file a run writes goes through it
    assert json.loads((tmp_path / "run.json").read_text()) == expected


def test_environment_info_is_json(monkeypatch):
    monkeypatch.setenv("DL3_CODE_COMMIT", "abc123")
    info = paths.environment_info()
    assert info["code_commit"] == "abc123"
    assert {"python", "torch", "transformers", "accelerate", "datasets", "numpy", "gpu"} <= set(info)
    json.dumps(info)
