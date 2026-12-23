#!/bin/bash
# One run, inside a chain job (chain.sbatch runs it; by hand only to test):
#   bash scripts/hpc/run.sh <run name> <code checkout> <mode> [arguments]
# Modes, each in the container (lib.sh: in_env) with --out $DL3_RUNS/<run name> and the arguments:
#   smoke   python -u -m dmask.smoke     (the GPU smoke test; every other run needs it)
#   train   python -u -m dmask.train     (DT or FFT training with in-process evaluation)
#   eval    python -u -m dmask.evaluate  (evaluation only)
# Writes gpu.txt, command.txt (code commit, mode, arguments, command, job, node, start, then seconds), run.log (the
# program's output) and, only if the program exits 0, DONE. Never runs over an existing folder: chain.sbatch moves an
# unfinished attempt aside first, so the files of two attempts never mix.
set -eo pipefail
NAME=$1; CODE=$2; MODE=$3; shift 3
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
case $MODE in
    smoke) MODULE=dmask.smoke ;;
    train) MODULE=dmask.train ;;
    eval)  MODULE=dmask.evaluate ;;
    *) die "unknown mode '$MODE' (smoke, train or eval)" ;;
esac
OUT=$DL3_RUNS/$NAME
if [ -f "$OUT/DONE" ]; then note "$NAME has finished already"; exit 0; fi
[ ! -e "$OUT" ] || die "$OUT exists (an unfinished attempt): move it aside first (chain.sbatch does)"
mkdir -p "$OUT"
COMMIT=$(code_commit "$CODE")
COMMAND="python -u -m $MODULE --out$(qargs "$OUT" "$@")"
note "job ${SLURM_JOB_ID:-none} on $(hostname): $NAME ($MODE) with code $COMMIT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | tee "$OUT/gpu.txt" || true
START=$(date +%s)
{
    echo "code=$COMMIT"
    echo "mode=$MODE"
    echo "args=$(qargs "$@" | cut -c2-)"
    echo "command=$COMMAND"
    echo "job=${SLURM_JOB_ID:-none}"
    echo "node=$(hostname)"
    echo "start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/command.txt"
in_env "$CODE" "$COMMAND" 2>&1 | tee -a "$OUT/run.log"
echo "seconds=$(( $(date +%s) - START ))" >> "$OUT/command.txt"
touch "$OUT/DONE"
note "$NAME finished in $(( ($(date +%s) - START) / 60 )) min"
