#!/bin/bash
# One GPU job that works through runs one after another on one node (submitted by submit.sh, never by hand):
#   sbatch <slurm options> scripts/hpc/chain.sbatch <code checkout> <time limit in minutes> <run>...
# One node request for many runs: the A100 partition has left a second request waiting for hours (Project 2). Each
# run, in the order given (scripts/hpc/runs.sh defines its MODE, ARGS, NEEDS and BUDGET):
#   - skipped if it has finished (DONE), if NEEDS has not finished, if it has failed twice with this code (two
#     attempts without DONE whose command.txt names this checkout's commit, or has none: lib.sh failed_attempts; new
#     code gets fresh attempts), or if the job has less than BUDGET minutes left (it is left to the next chain;
#     a run cut by the time limit would waste an attempt);
#   - otherwise the folder of an unfinished attempt is moved aside (<run>.partial-<time>), and the run goes through
#     run.sh with a timeout of 1.5 x BUDGET, so a hang cannot eat the chain. Its output also goes to
#     $DL3_LOGS/<run>-<job id>.out. A failed run gets a FAILED file (why) and does not stop the chain.
# Time left: Slurm's own count (squeue %L, which includes a cloud node's boot), else the limit less the time since the
# chain started. No GPU visible: the chain stops before any run, so no attempt is wasted. DL3_RUN_TIMEOUT (seconds)
# replaces every run's timeout (tests).
#SBATCH --job-name=dl3-chain
set -o pipefail
CODE=$1; LIMIT=$2; shift 2
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
T0=$(date +%s)

left() {  # the minutes this job has left
    local l
    if [ -n "${SLURM_JOB_ID:-}" ] && l=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) && l=$(to_min "$l"); then
        echo "$l"
    else
        echo $(( LIMIT - ($(date +%s) - T0) / 60 ))
    fi
}

note "job ${SLURM_JOB_ID:-none} on $(hostname), code $(code_commit "$CODE"), $(left) minutes left; runs: $*"
have_gpu || die "no GPU visible on $(hostname) (nvidia-smi): no run started; the next chain or the watchdog retries"
mkdir -p "$DL3_RUNS" "$DL3_LOGS"
for name in "$@"; do
    spec "$name"
    if run_done "$name"; then note "$name: finished already, skipped"; continue; fi
    if [ -n "$NEEDS" ] && ! run_done "$NEEDS"; then note "$name: skipped, $NEEDS has not finished"; continue; fi
    if [ "$(failed_attempts "$name")" -ge "$DL3_MAX_FAILS" ]; then
        note "$name: failed $DL3_MAX_FAILS times, not tried again with this code (logs: $DL3_LOGS/$name-*.out)"
        continue
    fi
    L=$(( $(left) - 5 ))
    if [ "$L" -lt "$BUDGET" ]; then note "$name: needs $BUDGET minutes, $L left: left to the next chain"; continue; fi
    if [ -e "$DL3_RUNS/$name" ]; then
        ASIDE=$name.partial-$(date -u +%Y%m%dT%H%M%SZ)
        while [ -e "$DL3_RUNS/$ASIDE" ]; do sleep 1; ASIDE=$name.partial-$(date -u +%Y%m%dT%H%M%SZ); done
        mv -T "$DL3_RUNS/$name" "$DL3_RUNS/$ASIDE"
        note "$name: the folder of an unfinished attempt was moved to $ASIDE"
    fi
    LOG=$DL3_LOGS/$name-${SLURM_JOB_ID:-0}.out
    LIMIT_S=${DL3_RUN_TIMEOUT:-$(( BUDGET * 90 ))}
    note "$name: starting ($MODE), $L minutes left, timeout $(( LIMIT_S / 60 )) min; output also in $LOG"
    timeout --kill-after=120 "$LIMIT_S" bash "$CODE/scripts/hpc/run.sh" "$name" "$CODE" "$MODE" "${ARGS[@]}" 2>&1 \
        | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    if [ "$RC" != 0 ]; then
        case $RC in
            124) WHY="timed out after $(( LIMIT_S / 60 )) min" ;;
            137) WHY="killed (exit code 137: out of memory, or the timeout's KILL after $(( LIMIT_S / 60 )) min)" ;;
            *) WHY="exit code $RC" ;;
        esac
        mkdir -p "$DL3_RUNS/$name"
        echo "$WHY (job ${SLURM_JOB_ID:-none}, $(date -u +%Y-%m-%dT%H:%M:%SZ); log $LOG)" > "$DL3_RUNS/$name/FAILED"
        note "$name FAILED: $WHY (see $LOG); the chain goes on"
    fi
done
note "chain finished"
