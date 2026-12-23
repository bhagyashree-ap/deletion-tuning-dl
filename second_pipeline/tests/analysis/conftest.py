"""Fixtures for the analysis tests (CPU, fast unless marked slow): real data paths and synthetic run trees.

Runs alone with ``python -m pytest tests/analysis -q`` (tests/conftest.py, which builds the dmask fixtures, is loaded
too; nothing here needs it). The real-data tests need ``$DL3_DATA`` (dmask's default ``~/dl3_data`` if unset) with
the MMLU-Pro parquet, the tokenizer under ``model/`` and the authors' masks; they skip when a file is missing. Tests
marked ``slow`` read all 14 released masks (about 10 s).
"""

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for _path in (REPO / "third_party" / "deleting_weights" / "src", REPO / "src", REPO, Path(__file__).parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pytest_configure(config):
    """Register the ``slow`` marker."""
    config.addinivalue_line("markers", "slow: reads the 14 released masks (about 10 s)")


@pytest.fixture(scope="session")
def parquet_rows():
    """The MMLU-Pro parquet rows (skips if missing)."""
    from analysis import questions
    from dmask import paths
    if not os.path.exists(paths.default_mmlu_parquet()):
        pytest.skip(f"missing {paths.default_mmlu_parquet()}")
    return questions.read_rows()


@pytest.fixture(scope="session")
def length_tokenizer():
    """The real tokenizer for option lengths (skips if missing)."""
    from analysis import questions
    tokenizer = questions.load_length_tokenizer()
    if tokenizer is None:
        pytest.skip("no tokenizer under $DL3_DATA/model")
    return tokenizer


@pytest.fixture(scope="session")
def context(parquet_rows, length_tokenizer):
    """The seed-0 option table (with token lengths) and its question rules, as ``analysis.records`` caches them."""
    from analysis import records
    return records.question_context(True)


@pytest.fixture(scope="session")
def authors_masks_root() -> Path:
    """The authors' released masks (skips if missing)."""
    from dmask import paths
    root = Path(paths.default_authors_masks())
    if not (root / "biology" / "config.json").is_file():
        pytest.skip(f"missing released masks under {root}")
    return root


@pytest.fixture(scope="session")
def synthetic_tree(tmp_path_factory, context):
    """A full synthetic results tree (every run of the run list, records + masks + history + run.json)."""
    import analysis_synthetic
    root = tmp_path_factory.mktemp("results") / "runs"
    analysis_synthetic.build_tree(root, context[0])
    return root


@pytest.fixture(scope="session")
def synthetic_tree_t4(tmp_path_factory, synthetic_tree, context):
    """A copy of ``synthetic_tree`` plus the Kaggle T4 runs (``-t4``, no DONE) and the partial ``dt-math-t4``."""
    import shutil

    import analysis_synthetic
    root = tmp_path_factory.mktemp("results_t4") / "runs"
    shutil.copytree(synthetic_tree, root, symlinks=True)
    analysis_synthetic.build_t4_runs(root, context[0])
    return root
