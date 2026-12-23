#!/usr/bin/env bash
# Regenerate notebooks/results.ipynb and execute it in place (scripts/make_notebook.py; PYTHON picks the interpreter).
cd "$(dirname "$0")/.." && exec "${PYTHON:-python3}" scripts/make_notebook.py --execute "$@"
