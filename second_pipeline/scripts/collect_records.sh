#!/bin/bash
# Copy the small, shareable part of every run folder from a results root into results/runs/ of this repository:
# run.json, history.jsonl, summary.json / smoke.json, DONE, gpu.txt, run.log, command.txt and the evaluation records
# under eval/ (per-question option losses, about 2 MB per run). Masks stay out: about 1.4 GB in all (du -sb on
# 2026-12-22: masks/, masks_init/, masks_wanda/ and masks_step*/ of the 17 DT runs, 14-253 MB per run; the released
# masks under $DL3_DATA add 59 MB).
# Absolute /scratch/<user>/ paths become /scratch/$USER/. The analyses that need only records (accuracies, PMI,
# bootstrap intervals, length subsets, repeated questions, failure cases) run on results/ as DL3_RESULTS; the mask
# forensics need the full run folders, and their outputs are in figures/data/.
#   bash scripts/collect_records.sh [results root]   # default: $DL3_RESULTS, else ~/dl3_results
set -euo pipefail
SRC=${1:-${DL3_RESULTS:-$HOME/dl3_results}}/runs
DEST=$(cd "$(dirname "$0")/.." && pwd)/results/runs
[ -d "$SRC" ] || { echo "error: no run folders in $SRC" >&2; exit 1; }
mkdir -p "$DEST"
for run in "$SRC"/*/; do
    [ -d "$run" ] || continue  # no run folder: the pattern stays as written
    name=$(basename "$run")
    case $name in *.replaced-*|.*) continue ;; esac
    out=$DEST/$name
    rm -rf "$out" && mkdir -p "$out"
    for f in run.json history.jsonl summary.json smoke.json DONE gpu.txt run.log command.txt; do
        if [ -e "$run/$f" ]; then cp "$run/$f" "$out/"; fi
    done
    if [ -d "$run/eval" ]; then cp -r "$run/eval" "$out/"; fi
    for f in "$out/command.txt" "$out/run.log"; do
        # shellcheck disable=SC2016  # the literal $USER is wanted
        if [ -f "$f" ]; then sed -i -E 's#/scratch/[^/$ ]+/#/scratch/$USER/#g' "$f"; fi
    done
done
if grep -rIlE '/scratch/[^/$ ]+/' "$DEST" | xargs -r grep -IlE '/scratch/[a-z]+[0-9]+/'; then
    echo "error: a personal /scratch path is left in the files above" >&2; exit 1
fi
echo "$(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l) runs, $(du -sh "$DEST" | cut -f1) in $DEST"
