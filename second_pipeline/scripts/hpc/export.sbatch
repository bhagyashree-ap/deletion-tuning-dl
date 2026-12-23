#!/bin/bash
# CPU follow-up job (submitted by submit.sh, afterany: it runs however the jobs before it ended):
#   sbatch <slurm options> scripts/hpc/export.sbatch <code checkout> [--watchdog]
# Runs export.sh. With --watchdog (the final export of a submission) it is also the watchdog: before the export it
# decides whether to resubmit, writes the decision to $DL3_LOGS/watchdog.txt (so the export carries it to Claude), and
# after the export runs submit.sh --auto if all of these hold:
#   - some run can still run: not finished, fewer than $DL3_MAX_FAILS (2) failed attempts with this code (lib.sh
#     failed_attempts), and the run it needs can still finish (a chain cancelled before it started, e.g.
#     "CANCELLED by 0" while pending, costs no attempt);
#   - no other dl3 job is queued or running (if squeue fails, nothing is resubmitted);
#   - fewer than $DL3_MAX_AUTO (3) automatic resubmissions so far ($DL3_ROOT/auto_resubmits.txt, one line each);
#   - it is before $DL3_CUTOFF_UTC (default 2026-12-22T10:00:00Z = Tue 5 am ET).
# Without --watchdog (dl3-export after chain 1, dl3-export2 after chain 2) it only exports.
#SBATCH --job-name=dl3-export
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -o pipefail
CODE=$1; WATCH=${2:-}
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
[ -z "$WATCH" ] || [ "$WATCH" = --watchdog ] || die "unknown argument: $WATCH"

watchdog_check() {  # prints the decision; true if a resubmission is due
    local r q n cut can=()
    for r in "${RUNS[@]}"; do if can_run "$r"; then can+=("$r"); fi; done
    if [ ${#can[@]} -eq 0 ]; then
        echo "no resubmission: every run has finished, failed twice, or needs a run that failed twice"; return 1
    fi
    if ! q=$(squeue -h -u "$USER" -o '%i %j' 2>&1); then
        echo "no resubmission: squeue failed ($q); runs left: ${can[*]}"; return 1
    fi
    q=$(awk -v me="${SLURM_JOB_ID:-}" '$2 ~ /^dl3-/ && $1 != me {printf "%s%s %s", s, $1, $2; s = ", "}' <<< "$q")
    if [ -n "$q" ]; then echo "no resubmission: dl3 jobs are still queued or running ($q)"; return 1; fi
    n=$(auto_count)
    if [ "$n" -ge "$DL3_MAX_AUTO" ]; then
        echo "no resubmission: $n automatic resubmissions already (at most $DL3_MAX_AUTO); runs left: ${can[*]}"
        return 1
    fi
    if ! cut=$(date -u -d "$DL3_CUTOFF_UTC" +%s 2>/dev/null); then
        echo "no resubmission: DL3_CUTOFF_UTC=$DL3_CUTOFF_UTC is not a date"; return 1
    fi
    if [ "$(date -u +%s)" -ge "$cut" ]; then
        echo "no resubmission: it is past the cutoff $DL3_CUTOFF_UTC; runs left: ${can[*]}"; return 1
    fi
    echo "resubmitting (automatic resubmission $((n + 1)) of $DL3_MAX_AUTO); ${#can[@]} run(s) left: ${can[*]}"
}

RESUBMIT=0
if [ "$WATCH" = --watchdog ]; then
    mkdir -p "$DL3_LOGS"
    if DECISION=$(watchdog_check); then RESUBMIT=1; fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job ${SLURM_JOB_ID:-none}: $DECISION" >> "$DL3_LOGS/watchdog.txt"
    note "watchdog: $DECISION"
fi
bash "$CODE/scripts/hpc/export.sh"
RC=$?
if [ "$RESUBMIT" = 1 ]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job ${SLURM_JOB_ID:-none}" >> "$DL3_ROOT/auto_resubmits.txt"
    bash "$CODE/scripts/hpc/submit.sh" --auto || { note "watchdog: the resubmission failed (above)"; RC=1; }
fi
exit "$RC"
