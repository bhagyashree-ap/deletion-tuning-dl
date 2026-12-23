#!/bin/bash
# One-time setup on a CPU node, from the code checkout, in the terminal of an Open OnDemand Jupyter session
# (about 10 minutes; safe to run again: finished downloads are kept):
#   bash scripts/hpc/setup.sh
# 1. Project 2's environment (overlay and image, used read-only) and the container runtime (lib.sh: in_env says what
#    is missing);
# 2. zstandard 0.25.0 into $DL3_ROOT/pylib (pip install --target, inside the container: the overlay is read-only);
# 3. python -m dmask.fetch, online: the model, the MMLU-Pro parquet and the authors' masks into $DL3_ROOT/data;
# 4. python -m dmask.check_setup, offline, as the jobs run;
# 5. Kaggle: the CLI, Project 2's key, and a test upload that creates the private dataset $DL3_DATASET (or adds a
#    version to it) with a small README.
# Each failure says what to do next. The last line is READY only if every step passed ($DL3_ROOT/SETUP_OK, which
# submit.sh checks). Logs of steps 3 and 4: $DL3_LOGS/setup-*.log.
set -eo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
rm -f "$DL3_ROOT/SETUP_OK"
[ -d "$CODE/src/dmask" ] || fail "$CODE is not a complete code checkout (no src/dmask)" \
    "clone the repository again (scripts/hpc/README.md) and run setup.sh from there"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
note "setup on $(hostname) from code $(code_commit "$CODE") ($CODE); everything new goes to $DL3_ROOT"

note "1/5 Project 2's environment: overlay $DL3_OVERLAY (read-only), image $DL3_SIF"
mkdir -p "$DL3_HF" "$DL3_DATA" "$DL3_PYLIB" "$DL3_RUNS" "$DL3_LOGS" "$DL3_UPLOAD" "$DL3_CODE_DIR"
in_env "$CODE" "python -c 'import sys, torch, transformers, accelerate, datasets; print(\"python\", \
sys.version.split()[0], \"torch\", torch.__version__, \"transformers\", transformers.__version__, \"accelerate\", \
accelerate.__version__, \"datasets\", datasets.__version__)'" \
    || fail "the container does not start, or lacks torch/transformers/accelerate/datasets (output above)" \
        "send Claude the output above"

note "2/5 zstandard 0.25.0 in $DL3_PYLIB"
ZCHECK="python -c 'import zstandard as z; assert z.__version__ == \"0.25.0\", z.__version__; print(\"zstandard\", \
z.__version__, z.__file__)'"
if ! in_env "$CODE" "$ZCHECK" 2>/dev/null; then
    in_env_online "$CODE" "python -m pip install --no-cache-dir --upgrade --target $(printf %q "$DL3_PYLIB") \
zstandard==0.25.0" || fail "pip could not install zstandard 0.25.0 (output above)" \
        "check the network (pip needs pypi.org) and run setup.sh again; if it fails again, send Claude the output"
    in_env "$CODE" "$ZCHECK" || fail "zstandard 0.25.0 is not importable from $DL3_PYLIB after the install" \
        "send Claude the output above"
fi

note "3/5 the model, MMLU-Pro and the authors' masks (python -m dmask.fetch; about 5-10 minutes)"
LOG=$DL3_LOGS/setup-fetch-$STAMP.log
in_env_online "$CODE" "python -u -m dmask.fetch" 2>&1 | tee "$LOG" \
    || fail "the download or its checks failed (python -m dmask.fetch; log: $LOG)" \
        "run setup.sh again (finished files are kept); if it fails the same way, send Claude the end of the log"

note "4/5 offline checks (python -m dmask.check_setup)"
LOG=$DL3_LOGS/setup-check-$STAMP.log
in_env "$CODE" "python -u -m dmask.check_setup" 2>&1 | tee "$LOG" \
    || fail "the offline checks failed (python -m dmask.check_setup; log: $LOG)" "send Claude the output above"

note "5/5 Kaggle: a test upload to the private dataset $DL3_DATASET"
[ -f "$KAGGLE_CONFIG_DIR/kaggle.json" ] || fail "no Kaggle key at $KAGGLE_CONFIG_DIR/kaggle.json" \
    "copy Project 2's kaggle.json there (mkdir -p $KAGGLE_CONFIG_DIR; chmod 600 the file), then run setup.sh again"
chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json" 2>/dev/null || true
find_kaggle || fail "no kaggle CLI, and installing one into $DL3_ROOT/kaggle-venv failed (output above)" \
    "send Claude the output above"
write_upload_meta
kaggle_upload "$DL3_UPLOAD" "setup test upload $STAMP" \
    || fail "Kaggle did not confirm the test upload (its answer is above)" \
        "check the key in $KAGGLE_CONFIG_DIR/kaggle.json and the network, then run setup.sh again"

echo "code=$(code_commit "$CODE") host=$(hostname) time=$STAMP" > "$DL3_ROOT/SETUP_OK"
note "setup passed: data in $DL3_DATA, zstandard in $DL3_PYLIB, Kaggle dataset $DL3_DATASET"
note "next: bash scripts/hpc/submit.sh"
echo READY
