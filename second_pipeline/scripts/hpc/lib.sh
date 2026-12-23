# shellcheck shell=bash disable=SC2034  # sourced: the settings are read by the scripts that source this file
# Settings and helpers shared by the NYU HPC (Slurm) scripts: sourced, never run. Adapted from Project 2's
# scripts/hpc/lib.sh, which ran on this cluster. Any setting below can be changed by exporting it first, e.g.
#   DL3_MEM=80G bash scripts/hpc/submit.sh
# Sourcing this file also sources runs.sh (the run list and spec).

die() { echo "error: $*" >&2; exit 1; }
fail() {  # fail <what went wrong> <what to do next>: stop, telling whoever runs the script how to go on
    echo "error: $1" >&2
    echo "next: $2" >&2
    exit 1
}
note() { echo "[dl3 $(date -u +%H:%M:%S)] $*"; }

# --- Settings ---
DL3_REPO_URL=${DL3_REPO_URL:-https://github.com/tarun802/deletion-mask-study.git}  # the code (get_code.sh)
DL3_ACCOUNT=${DL3_ACCOUNT:-cs_gy_6923-2026fa}          # the course's Slurm account
DL3_GPU_PARTITION=${DL3_GPU_PARTITION:-c12m85-a100-1}  # 1 x A100 40GB, 12 vCPUs
DL3_CPU_PARTITION=${DL3_CPU_PARTITION:-n2c48m24}       # CPU only: the export jobs
DL3_GRES=${DL3_GRES-gpu:1}                             # DL3_GRES= (empty) if the partition implies the GPU
DL3_CPUS=${DL3_CPUS:-12}
DL3_MEM=${DL3_MEM:-60G}
DL3_DATASET=${DL3_DATASET:-tarun802/dl3-hpc-results}   # the private Kaggle dataset that the exports go to
DL3_CUTOFF_UTC=${DL3_CUTOFF_UTC:-2026-12-22T10:00:00Z} # no automatic resubmission after this (Tue 5 am ET)
DL3_MAX_AUTO=${DL3_MAX_AUTO:-3}                        # automatic resubmissions (by the watchdog) at most
DL3_MAX_FAILS=${DL3_MAX_FAILS:-2}                      # a run that failed this many times with the same code is
                                                       # not tried again by that code (failed_attempts)
DL3_SACCT_START=${DL3_SACCT_START:-2026-12-20}         # the exports' job records start on this day

# Everything new lives under DL3_ROOT (/scratch/$USER/dl3 on the cluster).
if [ -z "${DL3_ROOT:-}" ]; then
    if [ -n "${USER:-}" ] && [ -d "/scratch/$USER" ]; then DL3_ROOT=/scratch/$USER/dl3; else DL3_ROOT=$HOME/dl3; fi
fi
DL3_HF=$DL3_ROOT/hf            # Hugging Face cache (HF_HOME)
DL3_DATA=$DL3_ROOT/data        # model, MMLU-Pro parquet, authors' masks (written by python -m dmask.fetch)
DL3_PYLIB=$DL3_ROOT/pylib      # zstandard (pip install --target: the overlay is read-only)
DL3_RUNS=$DL3_ROOT/runs        # one folder per run (an unfinished attempt is moved aside as <run>.partial-<time>)
DL3_LOGS=$DL3_ROOT/logs        # Slurm output files, one log per run attempt, setup logs, watchdog.txt
DL3_OUTBOX=$DL3_ROOT/outbox    # exports; outbox/upload holds every archive so far (what each Kaggle version holds)
DL3_UPLOAD=$DL3_OUTBOX/upload
DL3_CODE_DIR=$DL3_ROOT/code    # code checkouts, one per commit (get_code.sh)
export DL3_ROOT DL3_DATA DL3_RUNS
# Project 2's Python environment, used read-only: Python 3.12, torch 2.7.1 cu126, transformers 4.52.4,
# accelerate 1.7.0, datasets 3.6.0 in an ext3 overlay, with the image it was built with: the one its image.txt names,
# else the one Project 2's notes record.
DL3_ENV_DIR=${DL3_ENV_DIR:-/scratch/$USER/dl2/env}
DL3_OVERLAY=${DL3_OVERLAY:-$DL3_ENV_DIR/overlay.ext3}
if [ -z "${DL3_SIF:-}" ]; then
    if [ -s "$DL3_ENV_DIR/image.txt" ]; then DL3_SIF=$(head -n 1 "$DL3_ENV_DIR/image.txt" | tr -d '[:space:]')
    else DL3_SIF=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif; fi
fi
# Project 2's Kaggle API key (kaggle.json) is reused for the exports.
export KAGGLE_CONFIG_DIR=${KAGGLE_CONFIG_DIR:-/scratch/$USER/dl2/secrets}

# --- The container ---
container() {  # the container runtime: singularity or apptainer, whichever this node has
    if command -v singularity >/dev/null 2>&1; then echo singularity
    elif command -v apptainer >/dev/null 2>&1; then echo apptainer
    else return 1; fi
}

have_gpu() { command -v nvidia-smi >/dev/null 2>&1 && timeout 60 nvidia-smi -L >/dev/null 2>&1; }

code_commit() {  # code_commit <checkout>: its commit hash (with -dirty if tracked files were changed), else unknown
    local c
    c=$(git -C "$1" rev-parse HEAD 2>/dev/null) || { echo unknown; return 0; }
    if [ -n "$(git -C "$1" status --porcelain --untracked-files=no 2>/dev/null)" ]; then c=$c-dirty; fi
    echo "$c"
}

in_env() { container_run offline "$@"; }        # in_env <checkout> <command>: as the jobs run (offline)
in_env_online() { container_run online "$@"; }  # the same with downloads allowed (setup.sh only)

container_run() {  # container_run offline|online <checkout> <command string>: the command in the container, from
                   # the checkout, with the overlay read-only. /ext3/env.sh unsets PYTHONPATH, so it is set after it.
    local mode=$1 code=$2 cmd=$3 c hf nv=() binds=(--bind "$DL3_ROOT")
    c=$(container) || fail "neither singularity nor apptainer is available on $(hostname)" \
        "run this in the terminal of an Open OnDemand Jupyter session (ood.burst.hpc.nyu.edu), not on a login node"
    [ -f "$DL3_OVERLAY" ] || fail "Project 2's environment is not at $DL3_OVERLAY" \
        "check with ls $DL3_ENV_DIR and tell Claude what it shows"
    [ -f "$DL3_SIF" ] || fail "the container image $DL3_SIF is missing (it should be named in $DL3_ENV_DIR/image.txt)" \
        "tell Claude what ls $DL3_ENV_DIR shows; if you know Project 2's image, export DL3_SIF=<its path> and try again"
    if have_gpu; then nv=(--nv); fi
    case $code/ in "$DL3_ROOT"/*) ;; *) binds+=(--bind "$code") ;; esac
    if [ "$mode" = offline ]; then hf="export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
    else hf="unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE"; fi
    "$c" exec "${nv[@]}" "${binds[@]}" --overlay "$DL3_OVERLAY:ro" "$DL3_SIF" /bin/bash -c "source /ext3/env.sh \
&& export PYTHONPATH=$(printf %q "$code/src:$code/third_party/deleting_weights/src:$DL3_PYLIB") \
HF_HOME=$(printf %q "$DL3_HF") DL3_DATA=$(printf %q "$DL3_DATA") DL3_RUNS=$(printf %q "$DL3_RUNS") \
DL3_CODE_COMMIT=$(printf %q "$(code_commit "$code")") PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false && $hf && cd $(printf %q "$code") && $cmd"
}

qargs() {  # each argument with a leading space, shell-quoted only if it needs it (readable, and safe for bash -c)
    local a
    for a in "$@"; do
        if [[ $a =~ ^[A-Za-z0-9_./=:,+@%-]+$ ]]; then printf ' %s' "$a"; else printf ' %q' "$a"; fi
    done
}

# --- Slurm times ---
to_min() {  # to_min <Slurm time>: whole minutes of MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM or D-HH:MM:SS; fails otherwise
    local t=$1 d="" p x
    if [[ $t =~ ^([0-9]+)-(.+)$ ]]; then d=${BASH_REMATCH[1]}; t=${BASH_REMATCH[2]}; fi
    IFS=: read -r -a p <<< "$t"
    for x in "${p[@]}"; do [[ $x =~ ^[0-9]+$ ]] || return 1; done
    case ${#p[@]}${d:+d} in
        1) echo $(( 10#${p[0]} )) ;;
        2) echo $(( 10#${p[0]} )) ;;  # minutes:seconds
        3|3d) echo $(( 10#${d:-0} * 1440 + 10#${p[0]} * 60 + 10#${p[1]} )) ;;
        1d) echo $(( 10#$d * 1440 + 10#${p[0]} * 60 )) ;;
        2d) echo $(( 10#$d * 1440 + 10#${p[0]} * 60 + 10#${p[1]} )) ;;
        *) return 1 ;;
    esac
}

hm() { printf '%d:%02d:00' $(($1 / 60)) $(($1 % 60)); }  # hm <minutes>: H:MM:00, as sbatch --time takes it

# --- The state of a run (its folder in $DL3_RUNS) ---
run_done() { [ -f "$DL3_RUNS/$1/DONE" ]; }  # run_done <run>: has it finished?

# The commit of the checkout these scripts are in (code_commit; run.sh writes the same as code= into command.txt).
DL3_THIS_COMMIT=$(code_commit "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)")

failed_attempts() {  # failed_attempts <run>: its attempts that ended without DONE (moved aside, or left unfinished)
                     # with this code: command.txt says code=$DL3_THIS_COMMIT, or there is no command.txt. Attempts
                     # with other code do not count, so new code gets fresh attempts.
    local n=0 d code
    for d in "$DL3_RUNS/$1".partial-* "$DL3_RUNS/$1"; do
        if [ ! -d "$d" ] || [ -f "$d/DONE" ]; then continue; fi
        code=$(sed -n 's/^code=//p' "$d/command.txt" 2>/dev/null) || true
        if [ -z "$code" ] || [ "$code" = "$DL3_THIS_COMMIT" ]; then n=$((n + 1)); fi
    done
    echo "$n"
}

can_run() {  # can_run <run>: not finished, fewer than DL3_MAX_FAILS failed attempts with this code, and the run it
             # needs has finished or can still run. Calls spec, so MODE, ARGS, NEEDS and BUDGET change.
    local needs
    if run_done "$1" || [ "$(failed_attempts "$1")" -ge "$DL3_MAX_FAILS" ]; then return 1; fi
    spec "$1"
    needs=$NEEDS
    [ -z "$needs" ] || run_done "$needs" || can_run "$needs"
}

auto_count() {  # how many automatic resubmissions the watchdog has made so far
    if [ -f "$DL3_ROOT/auto_resubmits.txt" ]; then grep -c . "$DL3_ROOT/auto_resubmits.txt" || true; else echo 0; fi
}

# --- Kaggle (the exports' way to Claude: Claude cannot reach the cluster, both reach Kaggle) ---
find_kaggle() {  # KAGGLE = a kaggle CLI: from PATH, ~/.local/bin, $DL3_ROOT/kaggle-venv or Project 2's venv;
                 # if there is none, one is installed into $DL3_ROOT/kaggle-venv (once)
    local k
    KAGGLE=$(command -v kaggle 2>/dev/null || true)
    for k in "$HOME/.local/bin" "$DL3_ROOT/kaggle-venv/bin" "/scratch/$USER/dl2/kaggle-venv/bin"; do
        if [ -z "$KAGGLE" ] && [ -x "$k/kaggle" ]; then KAGGLE=$k/kaggle; fi
    done
    [ -z "$KAGGLE" ] || return 0
    note "no kaggle CLI found: installing it into $DL3_ROOT/kaggle-venv (once)"
    python3 -m venv "$DL3_ROOT/kaggle-venv" && "$DL3_ROOT/kaggle-venv/bin/pip" install -q kaggle || return 1
    KAGGLE=$DL3_ROOT/kaggle-venv/bin/kaggle
}

write_upload_meta() {  # the dataset's metadata and README in the upload folder (uploaded with every version)
    mkdir -p "$DL3_UPLOAD"
    printf '{"title": "dl3-hpc-results", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$DL3_DATASET" \
        > "$DL3_UPLOAD/dataset-metadata.json"
    cat > "$DL3_UPLOAD/README.md" <<'EOF'
# dl3-hpc-results

Results of the NYU HPC runs of DL Project 3 (a study of Deletion Tuning, Lu et al., NeurIPS 2026), written by
scripts/hpc/export.sh. Each export adds two files: export-<UTC time>.tar.gz.part, a .tar.gz archive (the .part
suffix keeps Kaggle from unpacking it), and MANIFEST-<UTC time>.txt, the archive's md5 and the md5 of every file in
it. Every version holds all archives so far. scripts/pull_results.sh downloads new archives, checks and unpacks them.
EOF
}

kaggle_upload() {  # kaggle_upload <folder> <message>: the folder's files become a new version of $DL3_DATASET (the
                   # dataset is created, private, if it does not exist). True only if Kaggle answered "is being
                   # created": the CLI can fail and still exit 0, so its message is what counts.
    local out s
    if "$KAGGLE" datasets status "$DL3_DATASET" >/dev/null 2>&1; then
        for _ in $(seq 30); do  # an earlier version still being processed: wait (up to 10 minutes)
            s=$("$KAGGLE" datasets status "$DL3_DATASET" 2>&1) || true
            [[ $s == *ready* ]] && break
            note "Kaggle dataset status: $s; waiting"
            sleep "${DL3_POLL_S:-20}"
        done
        out=$("$KAGGLE" datasets version -p "$1" -m "$2" 2>&1) || true
    else
        out=$("$KAGGLE" datasets create -p "$1" 2>&1) || true
    fi
    echo "$out"
    grep -q "is being created" <<< "$out"
}

# shellcheck source=scripts/hpc/runs.sh
source "$(dirname "${BASH_SOURCE[0]}")/runs.sh"
