"""Fixtures for the tests of the HPC scripts (scripts/hpc/, scripts/pull_results.sh): a stand-in cluster per test.

These tests need bash, git, GNU coreutils/tar/findutils and flock, but neither torch nor the data; the static check
also needs shellcheck (on PATH or in ``$SHELLCHECK``; skipped without it). Run them alone from the repository root:
    python -m pytest tests/hpc -q --confcutdir=tests/hpc
(--confcutdir skips tests/conftest.py, which loads torch for the dmask tests).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for hpc_harness, whatever pytest's import mode


@pytest.fixture
def cluster(tmp_path: Path):
    """A fresh stand-in cluster (hpc_harness.Cluster) in a temp folder."""
    from hpc_harness import Cluster

    return Cluster(tmp_path)
