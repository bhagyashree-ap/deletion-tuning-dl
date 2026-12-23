#!/bin/bash
# Export results to the private Kaggle dataset $DL3_DATASET, one new version per export, so that Claude can download
# them (Claude cannot reach the cluster and the cluster cannot push to GitHub; both reach Kaggle). Run by the export
# jobs (export.sbatch), or by hand at any time from a code checkout:
#   bash scripts/hpc/export.sh
# Packs ONE archive, $DL3_OUTBOX/upload/export-<UTC stamp>.tar.gz.part (a .tar.gz; the .part suffix keeps Kaggle from
# unpacking it, so it stays one file), holding
#   runs/<run>/        every finished run (DONE) not exported before (listed in $DL3_ROOT/exported.txt): *.json,
#                      *.jsonl, *.txt, *.log, *.npz, DONE (up to 256 MB each) and the masks (*.safetensors in masks*/
#                      folders, up to 64 MB each: about 4 MB per task); never model weights or anything else
#   unfinished/<dir>/  the text files (*.json, *.jsonl, *.txt, *.log, FAILED) of every attempt without DONE
#   logs/              every log in $DL3_LOGS;  sacct.txt, squeue.txt: the job records;  export.txt: what is inside
# and MANIFEST-<stamp>.txt beside it: the archive's md5, then the md5 of every file in it. Then it uploads the whole
# upload folder (every archive so far: a Kaggle version holds only the files uploaded with it) and checks that Kaggle
# answered "is being created". A failed upload loses nothing: the archive stays in the upload folder and goes up with
# the next export (or run this script again). Exports run one at a time (a lock), each in its own staging folder.
set -eo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
[ $# -eq 0 ] || fail "export.sh takes no arguments" "bash scripts/hpc/export.sh"
mkdir -p "$DL3_RUNS" "$DL3_LOGS" "$DL3_UPLOAD"
touch "$DL3_ROOT/exported.txt"
exec 9> "$DL3_OUTBOX/.lock"
flock -w 3600 9 || note "could not lock $DL3_OUTBOX/.lock (another export running?): going on"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
while [ -e "$DL3_UPLOAD/export-$STAMP.tar.gz.part" ]; do sleep 1; STAMP=$(date -u +%Y%m%dT%H%M%SZ); done
ARCHIVE=export-$STAMP.tar.gz.part
STAGE=$DL3_OUTBOX/staging-$STAMP-${SLURM_JOB_ID:-$$}
PACK=$STAGE/pack
mkdir -p "$PACK/runs" "$PACK/unfinished" "$PACK/logs"
trap 'rm -rf "$STAGE"' EXIT

# The run folders: finished and not exported yet, or unfinished (no DONE; also the attempts moved aside).
NEW=(); OPEN=()
shopt -s nullglob
for d in "$DL3_RUNS"/*/; do
    r=$(basename "$d")
    if [ ! -f "$d/DONE" ]; then OPEN+=("$r")
    elif ! awk -v r="$r" '$1 == r {found = 1} END {exit !found}' "$DL3_ROOT/exported.txt"; then NEW+=("$r"); fi
done

cd "$DL3_RUNS"
LEFT_OUT=()
for r in "${NEW[@]}"; do
    find "$r" -type f \( \( \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.log' -o -name '*.npz' \
        -o -name DONE -o -name FAILED \) -size -256M \) -o \( -path "$r/masks*/*.safetensors" -size -64M \) \) -print0 \
        | xargs -0 -r cp --parents -t "$PACK/runs"
    mapfile -t -O "${#LEFT_OUT[@]}" LEFT_OUT < <(comm -23 <(find "$r" -type f | sort) \
        <(cd "$PACK/runs" && find "$r" -type f | sort))
done
for r in "${OPEN[@]}"; do
    find "$r" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.log' -o -name FAILED \) \
        -size -64M -print0 | xargs -0 -r cp --parents -t "$PACK/unfinished"
done
find "$DL3_LOGS" -maxdepth 1 -type f -size -256M -exec cp -p -t "$PACK/logs" {} +
FIELDS=JobID,JobName%30,Partition,State,ExitCode,Elapsed,Timelimit,Submit,Start,End,NodeList,AllocTRES%60
sacct -u "$USER" -D -S "$DL3_SACCT_START" -P --format="$FIELDS" > "$PACK/sacct.txt" 2>&1 \
    || echo "(sacct failed)" >> "$PACK/sacct.txt"
squeue -u "$USER" -o '%i %j %T %M %l %S %R' > "$PACK/squeue.txt" 2>&1 || echo "(squeue failed)" >> "$PACK/squeue.txt"
{
    echo "export $STAMP by ${USER:-?} on $(hostname), job ${SLURM_JOB_ID:-none}, code $(code_commit "$CODE")"
    echo "new finished runs (${#NEW[@]}): ${NEW[*]:-none}"
    echo "unfinished attempts (${#OPEN[@]}; text files only): ${OPEN[*]:-none}"
    echo "left out of the new runs (not a result file, or too big): ${#LEFT_OUT[@]}"
    for f in "${LEFT_OUT[@]}"; do echo "  $f ($(du -h "$f" | cut -f1))"; done
} > "$PACK/export.txt"

# The archive and its manifest, moved into the upload folder only once both are complete.
(cd "$PACK" && find . -type f -print0 | sort -z | xargs -0 -r md5sum) > "$STAGE/files.md5"
tar -czf "$STAGE/$ARCHIVE" -C "$PACK" .
{
    echo "# dl3 export $STAMP (scripts/hpc/export.sh): the archive's md5, then the md5 of every file in it"
    sed 's/^/# /' "$PACK/export.txt"
    echo "$(md5sum < "$STAGE/$ARCHIVE" | cut -d' ' -f1)  $ARCHIVE"
    cat "$STAGE/files.md5"
} > "$STAGE/MANIFEST-$STAMP.txt"
mv "$STAGE/MANIFEST-$STAMP.txt" "$STAGE/$ARCHIVE" "$DL3_UPLOAD/"
for r in "${NEW[@]}"; do echo "$r $ARCHIVE" >> "$DL3_ROOT/exported.txt"; done
note "packed $ARCHIVE ($(du -h "$DL3_UPLOAD/$ARCHIVE" | cut -f1)): ${#NEW[@]} new finished run(s)," \
     "${#OPEN[@]} unfinished attempt(s), the logs; left out: ${#LEFT_OUT[@]} file(s)"

# The upload: the whole folder, as a new version of the dataset.
KEPT="nothing is lost: $ARCHIVE stays in $DL3_UPLOAD and goes up with the next export"
[ -f "$KAGGLE_CONFIG_DIR/kaggle.json" ] || fail "no Kaggle key at $KAGGLE_CONFIG_DIR/kaggle.json; $KEPT" \
    "copy Project 2's kaggle.json there (chmod 600), then run bash scripts/hpc/export.sh"
chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json" 2>/dev/null || true
find_kaggle || fail "no kaggle CLI, and installing one failed; $KEPT" "send Claude the output above"
write_upload_meta
N=$(find "$DL3_UPLOAD" -maxdepth 1 -name 'export-*.tar.gz.part' | wc -l)
note "uploading $DL3_UPLOAD ($N archive(s), $(du -sh "$DL3_UPLOAD" | cut -f1)) as a new version of $DL3_DATASET"
kaggle_upload "$DL3_UPLOAD" "export $STAMP: ${NEW[*]:-no new runs}" \
    || fail "Kaggle did not confirm the upload (its answer is above); $KEPT" \
        "run bash scripts/hpc/export.sh again later (it uploads every archive in the folder)"
note "uploaded: a new version of $DL3_DATASET with $ARCHIVE. Claude can pull it once Kaggle has processed it" \
     "(a few minutes)."
