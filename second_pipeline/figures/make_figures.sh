#!/usr/bin/env bash
# Rebuild every analysis output (CPU only): the tables in <out>/data/, the figures F1-F6 and F6b in <out>/, and
# <out>/data/report_numbers.{json,md}. Each step reads what exists and skips or lists as missing what does not:
# the shortcut tables and F4 need only the data; everything else fills in as runs are pulled
# (scripts/pull_results.sh). docs/analysis.md describes every output.
#
#   figures/make_figures.sh                     # everything, into figures/
#   figures/make_figures.sh --out /tmp/figs     # into another folder (also: DL3_FIGURES_OUT=/tmp/figs)
#   N_BOOT=2000 figures/make_figures.sh         # faster, less precise intervals (the report uses the default, 10,000)
#   figures/make_figures.sh --dry-run           # print the commands without running them
#
# Inputs: $DL3_DATA (parquet, tokenizer under model/, authors_masks/; default ~/dl3_data) and $DL3_RESULTS/runs/<run>/
# (A100 runs and their Kaggle T4 copies, named <run>-t4; $DL3_RESULTS defaults to ~/dl3_results). $PYTHON picks the
# interpreter (default python3). The shared-start null (forensics, a few minutes the first time) is cached in
# <out>/data/shared_start_null_<run>.json and recomputed when its masks change.
set -euo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${DL3_FIGURES_OUT:-$REPO/figures}
DRY_RUN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out) [ $# -ge 2 ] || { echo "--out needs a folder" >&2; exit 2; }; OUT=$2; shift 2 ;;
        --out=*) OUT=${1#--out=}; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac  # absolute: the steps run from the repository
[ "$DRY_RUN" = 1 ] || mkdir -p "$OUT/data"

export DL3_DATA=${DL3_DATA:-$HOME/dl3_data}
export DL3_RESULTS=${DL3_RESULTS:-$HOME/dl3_results}
export PYTHONPATH="$REPO/src:$REPO/third_party/deleting_weights/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
PYTHON=${PYTHON:-python3}
N_BOOT=${N_BOOT:-10000}
run() {
    echo "+ $*" >&2
    [ "$DRY_RUN" = 1 ] || nice -n 10 "$PYTHON" "$@"
}

cd "$REPO"
echo "outputs: $OUT; runs: $DL3_RESULTS/runs; data: $DL3_DATA" >&2
run -m analysis.shortcut --seeds 0,1,2 --out "$OUT/data"
run -m analysis.forensics authors --root "$DL3_RESULTS/runs" --out "$OUT/data"
run -m analysis.forensics runs --root "$DL3_RESULTS/runs" --out "$OUT/data"

# Per-source records analyses (accuracies under every scoring, subsets, bootstrap, failure cases), each against the
# base model on the same GPU type and data (results.baseline_for; e-base:base where that is not available).
pairs=$("$PYTHON" -c "
from analysis import report_numbers, results
baseline_for = getattr(results, 'baseline_for', lambda source: 'e-base:base')
for source in report_numbers.record_sources():
    if results.has_records(source):
        baseline = baseline_for(source)
        print(source, '' if baseline == source else baseline)")
while read -r source baseline; do
    [ -n "$source" ] || continue
    run -m analysis.records "$source" --baseline "$baseline" --n_boot "$N_BOOT" --out "$OUT/data"
done <<< "$pairs"

run -m analysis.figures --root "$DL3_RESULTS/runs" --out "$OUT" --n_boot "$N_BOOT"
run -m analysis.report_numbers --out "$OUT/data" --n_boot "$N_BOOT"
