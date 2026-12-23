"""Default paths, the 14 MMLU-Pro tasks and the constants shared by every part of dmask.

Data paths derive from the ``DL3_DATA`` environment variable (default ``~/dl3_data``), read when a function is called,
so tests and the HPC scripts can point it elsewhere. ``train``, ``evaluate`` and ``smoke`` also accept
``--model_path`` and ``--mmlu_parquet`` overrides (``evaluate`` and ``smoke`` also ``--authors_masks``); ``fetch`` and
``check_setup`` take the data folder as ``--dest`` and ``--data``. Layout written by ``python -m dmask.fetch``::

    $DL3_DATA/model/                        Llama 3.2 1B Instruct (HF model directory)
    $DL3_DATA/mmlu_pro/test.parquet         TIGER-Lab/MMLU-Pro, test split (12,032 rows)
    $DL3_DATA/authors_masks/<task_folder>/  the authors' released SFT masks (config.json, model.safetensors)
"""

import getpass
import os
import platform
import re
from pathlib import Path

DATA_ENV = "DL3_DATA"
DEFAULT_DATA_DIR = "~/dl3_data"
CODE_COMMIT_ENV = "DL3_CODE_COMMIT"

# The 14 MMLU-Pro categories in the authors' order, sorted(set(category)); a task's index is its position here.
TASKS = (
    "biology", "business", "chemistry", "computer science", "economics", "engineering", "health", "history", "law",
    "math", "other", "philosophy", "physics", "psychology",
)

# (test, train) questions per task for split seed 0 (paper Table 9; test = ceil(25%), train = the rest).
TABLE9_SPLIT = {
    "biology": (180, 537), "business": (198, 591), "chemistry": (283, 849), "computer science": (103, 307),
    "economics": (211, 633), "engineering": (243, 726), "health": (205, 613), "history": (96, 285),
    "law": (276, 825), "math": (338, 1013), "other": (231, 693), "philosophy": (125, 374), "physics": (325, 974),
    "psychology": (200, 598),
}

MMLU_PRO_ROWS = 12032
MMLU_PRO_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"

# Llama 3.2 1B: one gate_proj per decoder layer, each [intermediate_size, hidden_size].
GATE_LAYERS = 16
GATE_SHAPE = (8192, 2048)

# Meta's Llama 3 tokenizer: <|begin_of_text|> is prepended to every encoding; <|eot_id|> is the authors' pad token.
BOS_ID = 128000
EOS_ID = 128009

# Expected token ids of a few strings under Meta's tokenizer (read by check_setup and the smoke test).
TOKEN_IDS_FILE = str(Path(__file__).resolve().parents[2] / "configs" / "token_ids.json")


def data_dir() -> str:
    """Return the data root: ``$DL3_DATA``, or ``~/dl3_data`` when the variable is unset."""
    return os.path.expanduser(os.environ.get(DATA_ENV, DEFAULT_DATA_DIR))


def default_model_path() -> str:
    """Return the default model directory, ``$DL3_DATA/model``."""
    return os.path.join(data_dir(), "model")


def default_mmlu_parquet() -> str:
    """Return the default MMLU-Pro test parquet, ``$DL3_DATA/mmlu_pro/test.parquet``."""
    return os.path.join(data_dir(), "mmlu_pro", "test.parquet")


def default_authors_masks() -> str:
    """Return the default root of the authors' released masks, ``$DL3_DATA/authors_masks``."""
    return os.path.join(data_dir(), "authors_masks")


def task_folder(task: str) -> str:
    """Return a task's folder name, with spaces replaced by underscores (the authors' rule, train_sft.task_folder)."""
    return task.replace(" ", "_")


def task_index(task: str) -> int:
    """Return a task's index, its position in TASKS."""
    return TASKS.index(task)


def parse_tasks(text: str) -> list[str]:
    """Parse ``--tasks``: "all", or a comma list of task names or folder names (e.g. "computer_science").

    Returns the tasks in TASKS order, without duplicates.
    """
    if text == "all":
        return list(TASKS)
    by_name = {task: task for task in TASKS} | {task_folder(task): task for task in TASKS}
    wanted = set()
    for name in text.split(","):
        name = name.strip()
        if name not in by_name:
            raise ValueError(f"unknown task {name!r}; expected 'all' or names from {TASKS}")
        wanted.add(by_name[name])
    return [task for task in TASKS if task in wanted]


def public(obj):
    """Return a copy of a JSON-like object in which no string names the user's login.

    Run files may be published, and HPC paths contain the login name (``/scratch/<netid>/...``): in every string
    (paths, commands, tracebacks), a path segment equal to it becomes ``$USER``. Other text is unchanged.
    """
    if isinstance(obj, dict):
        return {key: public(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [public(value) for value in obj]
    if isinstance(obj, str) and "/" in obj:
        try:
            user = getpass.getuser()
        except OSError:  # no login name available
            return obj
        return re.sub(rf"/{re.escape(user)}(?![\w.-])", "/$USER", obj)
    return obj


def environment_info() -> dict:
    """Return what every run.json records about the environment: versions, code commit and device."""
    import accelerate
    import datasets
    import numpy
    import torch
    import transformers

    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "datasets": datasets.__version__,
        "numpy": numpy.__version__,
        "code_commit": os.environ.get(CODE_COMMIT_ENV),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "cuda": torch.version.cuda if cuda else None,
    }
