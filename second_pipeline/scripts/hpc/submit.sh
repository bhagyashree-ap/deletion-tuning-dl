#!/bin/bash
# Submit the GPU chains and the exports (DESIGN.md section 9). From a code checkout, in a cluster terminal:
#   bash scripts/hpc/submit.sh             # submit; refuses while dl3 jobs are queued or running
#   bash scripts/hpc/submit.sh --dry-run   # print the plan, the sbatch lines and each run's arguments; submit nothing
# (--auto: the watchdog's resubmission from the final export job; it skips the queue check. Not for use by hand.)
# The jobs, all named dl3-*. Each chain walks the run list (scripts/hpc/runs.sh) and skips what has finished, so a
# chain that never got a node costs nothing: the next one takes over its runs.
#   dl3-chain1   the first five runs (smoke .. fft-lr3e-6-d0); left out once none of them can run
#   dl3-export   the early export, once chain 1 has ended (afterany: however it ended)
#   dl3-chain2   every run not finished yet, once chain 1 has ended
#   dl3-export2  the second export, once chain 2 has ended
#   dl3-chain3   the same as chain 2, once chain 2 has ended
#   dl3-final    the final export once chain 3 and every export have ended; also the watchdog, which resubmits
#                with --auto if runs are left (export.sbatch says when)
# Hours per chain (all three: chain 1 needs them for FFT), from sinfo -h -p $DL3_GPU_PARTITION -o %l: 7 h if the
# partition allows 7:00:00 or more (or has no limit), else 4 h, never more than it allows; 4 h if sinfo's answer
# cannot be read. DL3_HOURS=<hours> overrides.
set -eo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
# shellcheck source=scripts/hpc/lib.sh
source "$CODE/scripts/hpc/lib.sh"
DRY=0; AUTO=0
for arg in "$@"; do
    case $arg in
        --dry-run) DRY=1 ;;
        --auto) AUTO=1 ;;
        *) fail "unknown argument: $arg" "bash scripts/hpc/submit.sh (or --dry-run)" ;;
    esac
done
for r in "${RUNS[@]}"; do spec "$r"; done  # a wrong name in runs.sh stops here, not on a node

if [ ! -f "$DL3_ROOT/SETUP_OK" ]; then
    MSG="setup has not passed yet ($DL3_ROOT/SETUP_OK is missing)"
    if [ "$DRY" = 1 ]; then note "$MSG: a real submission would stop here"
    else fail "$MSG" "run bash scripts/hpc/setup.sh first; its last line must be READY"; fi
fi
mkdir -p "$DL3_LOGS" "$DL3_RUNS"

# 1. Nothing of ours may be queued or running: the same runs would be submitted twice.
if [ "$AUTO" = 0 ]; then
    if ! Q=$(squeue -h -u "$USER" -o '%i %j' 2>&1); then
        MSG="squeue failed ($Q), so it is not known whether dl3 jobs are queued"
        if [ "$DRY" = 1 ]; then note "$MSG"; else fail "$MSG: nothing is submitted" "run this again in a minute"; fi
    fi
    Q=$(awk '$2 ~ /^dl3-/ {printf "%s%s %s", s, $1, $2; s = ", "}' <<< "$Q")
    if [ -n "$Q" ]; then
        MSG="dl3 jobs are queued or running: $Q"
        if [ "$DRY" = 1 ]; then note "$MSG (a real submission would stop here)"
        else fail "$MSG; nothing is submitted" "wait for them (bash scripts/hpc/status.sh), or cancel them by name \
(scripts/hpc/README.md), then run this again"; fi
    fi
fi
if [ "$AUTO" = 0 ] && CUT=$(date -u -d "$DL3_CUTOFF_UTC" +%s 2>/dev/null) && [ "$(date -u +%s)" -ge "$CUT" ]; then
    note "note: past DL3_CUTOFF_UTC ($DL3_CUTOFF_UTC), the end of automatic resubmission; submitting anyway (by hand)"
fi

# 2. The time limit per chain.
limit_from_sinfo() {  # limit_from_sinfo <sinfo's time limits>: MIN = minutes per chain (all three), WHY = the reason
    local t m low="" unlimited=0 shown
    read -r -a shown <<< "$1"
    for t in "${shown[@]}"; do
        case $t in
            UNLIMITED|infinite) unlimited=1 ;;
            *) if ! m=$(to_min "$t"); then
                   MIN=240; WHY="sinfo printed '$1' for $DL3_GPU_PARTITION, not a time limit: 4 h"; return
               fi
               if [ -z "$low" ] || [ "$m" -lt "$low" ]; then low=$m; fi ;;
        esac
    done
    if [ -z "$low" ] && [ "$unlimited" = 0 ]; then
        MIN=240; WHY="sinfo gave no time limit for $DL3_GPU_PARTITION (it failed or printed nothing): 4 h"
    elif [ -z "$low" ] || [ "$low" -ge 420 ]; then
        MIN=420; WHY="$DL3_GPU_PARTITION allows $1: 7 h"
    else
        MIN=$(( low < 240 ? low : 240 )); WHY="$DL3_GPU_PARTITION allows $1: $(hm "$MIN")"
    fi
}
if [ -n "${DL3_HOURS:-}" ]; then
    [[ $DL3_HOURS =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "DL3_HOURS=$DL3_HOURS is not a number of hours" "e.g. DL3_HOURS=2"
    MIN=$(awk -v h="$DL3_HOURS" 'BEGIN { printf "%d", h * 60 }')
    WHY="DL3_HOURS=$DL3_HOURS"
else
    SHOWN=$(sinfo -h -p "$DL3_GPU_PARTITION" -o %l 2>/dev/null | sort -u | paste -sd' ' -) || SHOWN=""
    limit_from_sinfo "$SHOWN"
fi
[ "$MIN" -ge 30 ] || fail "$WHY: less than 30 minutes per chain" "choose more, e.g. DL3_HOURS=2"

# 3. The runs left (a run that failed twice with other code gets fresh attempts: lib.sh failed_attempts).
LEFT=(); C1_LEFT=()
for r in "${RUNS[@]}"; do if can_run "$r"; then LEFT+=("$r"); fi; done
for r in "${CHAIN1[@]}"; do if can_run "$r"; then C1_LEFT+=("$r"); fi; done
note "code $(code_commit "$CODE") in $CODE; results in $DL3_RUNS"
note "time per chain (chain 1 too): $WHY"
if [ "$DRY" = 1 ]; then
    echo "The runs (priority order):"
    for r in "${RUNS[@]}"; do
        if run_done "$r"; then STATE="finished"
        elif can_run "$r"; then STATE="to run ($(failed_attempts "$r") failed attempt(s) with this code so far)"
        else STATE="cannot run (failed $DL3_MAX_FAILS times with this code, or needs a run that did)"; fi
        spec "$r"
        printf '  %-19s %s; %s%s%s, budget %s min\n' "$r" "$STATE" "$MODE" "$(qargs "${ARGS[@]}")" \
            "${NEEDS:+, needs $NEEDS}" "$BUDGET"
    done
fi
if [ ${#LEFT[@]} -eq 0 ]; then
    note "nothing to submit: every run has finished, failed twice with this code, or needs a run that did" \
         "(bash scripts/hpc/status.sh)"
    exit 0
fi
note "${#LEFT[@]} of ${#RUNS[@]} runs left: ${LEFT[*]}"

# 4. The jobs.
SUBMITTED=()
sb() {  # sb <job name> <sbatch options> <script> <arguments>: submit one job (print it with --dry-run); JOB = its id
    local name=$1; shift
    if [ "$DRY" = 1 ]; then echo "sbatch --job-name=$name $*"; JOB="<$name>"; return; fi
    if ! JOB=$(sbatch --parsable --job-name="$name" "$@"); then
        if [ ${#SUBMITTED[@]} -gt 0 ]; then scancel "${SUBMITTED[@]}" || true; fi
        fail "sbatch refused $name (its message is above)${SUBMITTED[*]:+; the jobs submitted before it were \
cancelled: ${SUBMITTED[*]}}" "if the message is about the time limit, run DL3_HOURS=2 bash scripts/hpc/submit.sh; \
otherwise send Claude the message"
    fi
    JOB=${JOB%%;*}
    SUBMITTED+=("$JOB")
    note "$name: job $JOB"
}
GPU=(--account="$DL3_ACCOUNT" --partition="$DL3_GPU_PARTITION" --cpus-per-task="$DL3_CPUS" --mem="$DL3_MEM"
     --open-mode=append)
if [ -n "$DL3_GRES" ]; then GPU+=(--gres="$DL3_GRES"); fi
CPU=(--account="$DL3_ACCOUNT" --partition="$DL3_CPU_PARTITION" --open-mode=append --output="$DL3_LOGS/export-%j.out")
CHAIN=("$CODE/scripts/hpc/chain.sbatch" "$CODE")
EXPORT=("$CODE/scripts/hpc/export.sbatch" "$CODE")
AFTER1=(); EXPORTS=""  # EXPORTS: ":<id>" of every export job, which dl3-final waits for
if [ ${#C1_LEFT[@]} -gt 0 ]; then
    sb dl3-chain1 "${GPU[@]}" --time="$(hm "$MIN")" --output="$DL3_LOGS/chain1-%j.out" "${CHAIN[@]}" "$MIN" \
        "${CHAIN1[@]}"
    AFTER1=(--dependency="afterany:$JOB")
    sb dl3-export "${CPU[@]}" "${AFTER1[@]}" "${EXPORT[@]}"
    EXPORTS=:$JOB
else
    note "chain 1 is left out: none of its runs can run (finished, or failed twice with this code)"
fi
sb dl3-chain2 "${GPU[@]}" --time="$(hm "$MIN")" "${AFTER1[@]}" --output="$DL3_LOGS/chain2-%j.out" "${CHAIN[@]}" \
    "$MIN" "${RUNS[@]}"
AFTER2=(--dependency="afterany:$JOB")
sb dl3-export2 "${CPU[@]}" "${AFTER2[@]}" "${EXPORT[@]}"
EXPORTS+=:$JOB
sb dl3-chain3 "${GPU[@]}" --time="$(hm "$MIN")" "${AFTER2[@]}" --output="$DL3_LOGS/chain3-%j.out" \
    "${CHAIN[@]}" "$MIN" "${RUNS[@]}"
sb dl3-final "${CPU[@]}" --dependency="afterany:$JOB$EXPORTS" "${EXPORT[@]}" --watchdog
if [ "$DRY" = 1 ]; then note "dry run: nothing was submitted"; exit 0; fi
note "submitted ${#SUBMITTED[@]} jobs: ${SUBMITTED[*]}"
if [ "$AUTO" = 0 ]; then
    note "next: look once after the next full hour: squeue -u $USER (or bash scripts/hpc/status.sh), and tell" \
         "Claude what it shows. A pending chain that ends CANCELLED needs nothing: the next chain takes over its runs."
fi
