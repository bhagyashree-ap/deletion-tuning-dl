"""Shared fixtures for the dmask tests (CPU only): the real tokenizer, the real MMLU-Pro split, a tiny random Llama.

Data: ``$DL3_DATA`` (dmask's default ``~/dl3_data`` if unset) must hold ``mmlu_pro/test.parquet``. The tokenizer
comes from ``$DL3_DATA/model`` once ``dmask.fetch`` has completed it (``.complete``), else from the unsloth tokenizer
files in ``$DL3_DATA/tok_unsloth`` (which define a pad token; ``data.load_tokenizer`` overrides it like the authors).

The tiny model is a randomly initialised Llama (2 layers, hidden 64, the real 128,256-token vocabulary) saved in bf16
with the real tokenizer files, so ``--model_path`` works for both, as with the real model.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOURCE_DIRS = [REPO / "src", REPO / "third_party" / "deleting_weights" / "src"]
for _dir in reversed(SOURCE_DIRS):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from dmask import data, paths  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def find_tokenizer_dir() -> Path | None:
    """Return the real model directory once fetched, else the unsloth tokenizer files, else None."""
    model_dir = Path(paths.default_model_path())
    if (model_dir / ".complete").exists():
        return model_dir
    unsloth_dir = Path(paths.data_dir()) / "tok_unsloth"
    if (unsloth_dir / "tokenizer.json").exists():
        return unsloth_dir
    return None


def subprocess_env() -> dict:
    """Return the environment for running a dmask CLI in a subprocess (PYTHONPATH = src + the authors' src)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(d) for d in SOURCE_DIRS)
    return env


def tiny_llama_config(num_hidden_layers: int = 2) -> LlamaConfig:
    """Return a tiny Llama config with the real vocabulary and special token ids (2 layers, hidden 64)."""
    return LlamaConfig(
        vocab_size=128256, hidden_size=64, intermediate_size=256, num_hidden_layers=num_hidden_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        rope_theta=500000.0, tie_word_embeddings=True, bos_token_id=128000, eos_token_id=128009,
        torch_dtype="bfloat16",
    )


@pytest.fixture(scope="session")
def tokenizer_path() -> Path:
    """The directory of the real tokenizer files (skips the test if none is available)."""
    path = find_tokenizer_dir()
    if path is None:
        pytest.skip("no tokenizer files: run dmask.fetch, or download the unsloth tokenizer files to tok_unsloth/")
    return path


@pytest.fixture(scope="session")
def tokenizer(tokenizer_path):
    """The real tokenizer, loaded as the authors do."""
    return data.load_tokenizer(str(tokenizer_path))


@pytest.fixture(scope="session")
def parquet_path() -> str:
    """The local MMLU-Pro test parquet (skips the test if missing)."""
    path = paths.default_mmlu_parquet()
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    return path


@pytest.fixture(scope="session")
def splits(tokenizer, parquet_path):
    """The authors' seed-0 split of the real MMLU-Pro parquet."""
    return data.build_splits(tokenizer, parquet_path, seed=0)


@pytest.fixture(scope="session")
def tiny_config() -> LlamaConfig:
    """The tiny Llama config (treat as read-only)."""
    return tiny_llama_config()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tokenizer_path) -> Path:
    """A tiny random Llama saved in bf16, with the real tokenizer files next to it."""
    out = tmp_path_factory.mktemp("tiny_llama")
    torch.manual_seed(0)
    LlamaForCausalLM(tiny_llama_config()).to(torch.bfloat16).save_pretrained(out)
    for name in TOKENIZER_FILES:
        shutil.copy(tokenizer_path / name, out / name)
    return out


@pytest.fixture(scope="session")
def accelerator() -> Accelerator:
    """The in-process accelerator: CPU, no mixed precision (accelerate allows one setting per process)."""
    return Accelerator(mixed_precision="no", cpu=True)


@pytest.fixture(scope="session")
def run_cli():
    """Return ``run(module, *args)``: run ``python -m dmask.<module>`` in a subprocess; fail with its output."""
    def run(module: str, *args: str) -> subprocess.CompletedProcess:
        result = subprocess.run([sys.executable, "-m", f"dmask.{module}", *map(str, args)], env=subprocess_env(),
                                capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, f"dmask.{module} failed:\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}"
        return result
    return run
