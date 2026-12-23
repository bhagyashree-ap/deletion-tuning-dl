#!/usr/bin/env bash
# One-time setup. Run from the repo root on a Linux machine with an NVIDIA GPU (we used one A100 40GB).
# Before you start: accept Meta's licence at huggingface.co/meta-llama/Llama-3.2-1B-Instruct and run `hf auth login`.
set -euo pipefail
command -v uv > /dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
[ -d deleting-weights ] || git clone https://github.com/agentic-learning-ai-lab/deleting-weights.git
git -C deleting-weights checkout -q 94f0340   # the authors' code, used without changes
[ -d env ] || uv venv --python 3.10 env
uv pip install --python env/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python env/bin/python -r deleting-weights/requirements_sft.txt matplotlib
env/bin/python - <<'P'
from datasets import load_dataset
from huggingface_hub import snapshot_download
load_dataset("TIGER-Lab/MMLU-Pro")
snapshot_download("meta-llama/Llama-3.2-1B-Instruct", ignore_patterns=["original/*"])
snapshot_download("Jacklu0831/deletion-tuning-masks", allow_patterns="sft/llama-3.2-1b-instruct-mmlu-pro/*", local_dir="released_masks")
P
echo "setup done"
