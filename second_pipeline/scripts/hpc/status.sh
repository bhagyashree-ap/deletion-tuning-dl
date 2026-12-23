#!/bin/bash
# What the cluster is doing for this project: the dl3 jobs, each run's state, the exports and the watchdog.
#   bash scripts/hpc/status.sh
# A run is: finished (DONE), running (its job is running), failed (FAILED says why), cut (no DONE or FAILED and its
# job has ended: the time limit or a node failure), or not started. Earlier attempts moved aside are counted.
set -o pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"

echo "== dl3 jobs (squeue)"
if Q=$(squeue -u "$USER" -o '%.10i %.12j %.9T %.10M %.10l %R' 2>&1); then
    awk 'NR == 1 || $2 ~ /^dl3-/' <<< "$Q"
    grep -q ' dl3-' <<< "$Q" || echo "  (none queued or running)"
else
    echo "  squeue failed: $Q"
fi
RUNNING=" $(squeue -h -u "$USER" -t RUNNING -o %i 2>/dev/null | tr '\n' ' ')"

echo "== runs in $DL3_RUNS (priority order)"
for r in "${RUNS[@]}"; do
    d=$DL3_RUNS/$r
    job=$(sed -n 's/^job=//p' "$d/command.txt" 2>/dev/null)
    secs=$(sed -n 's/^seconds=//p' "$d/command.txt" 2>/dev/null)
    if run_done "$r"; then state="finished in $(( ${secs:-0} / 60 )) min (job $job)"
    elif [ -f "$d/FAILED" ]; then state="failed: $(cat "$d/FAILED")"
    elif [ -d "$d" ] && [[ $RUNNING == *" $job "* ]]; then
        state="running (job $job): $(tail -n 1 "$d/run.log" 2>/dev/null | cut -c1-100)"
    elif [ -d "$d" ]; then state="cut: no DONE or FAILED, and job ${job:-?} has ended (time limit or node failure)"
    else state="not started"; fi
    aside=0
    for p in "$d".partial-*; do [ -d "$p" ] && aside=$((aside + 1)); done
    if [ "$aside" -gt 0 ]; then state="$state; $aside earlier attempt(s) moved aside"; fi
    printf '  %-19s %s\n' "$r" "$state"
done

echo "== exports and the watchdog"
N=$(find "$DL3_UPLOAD" -maxdepth 1 -name 'export-*.tar.gz.part' 2>/dev/null | wc -l)
E=$(grep -c . "$DL3_ROOT/exported.txt" 2>/dev/null)
echo "  $N archive(s) in $DL3_UPLOAD; ${E:-0} run(s) exported"
for f in "$DL3_LOGS"/export-*.out; do  # one log per export job
    [ -f "$f" ] || continue
    if grep -q "uploaded:" "$f"; then echo "  ${f##*/}: uploaded"
    else echo "  ${f##*/}: not uploaded (yet): tail -n 20 $f"; fi
done
echo "  automatic resubmissions: $(auto_count) of at most $DL3_MAX_AUTO; the watchdog's last decision:"
if [ -f "$DL3_LOGS/watchdog.txt" ]; then tail -n 1 "$DL3_LOGS/watchdog.txt" | sed 's/^/    /'
else echo "    (none yet)"; fi
echo "== how each job ended: sacct -X -u $USER -S $DL3_SACCT_START --format=JobID,JobName%14,State,Elapsed,Start,End"
