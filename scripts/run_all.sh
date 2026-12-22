#!/usr/bin/env bash
# Every GPU run of the report, one after another. Times are for one A100 40GB.
#   bash scripts/run_all.sh smoke     1. test on a tiny model, then 20 training steps on Llama (about 5 min). Do this first.
#   bash scripts/run_all.sh main      2. base, released masks, Wanda, random, full fine-tuning (about 4.5 h)
#   bash scripts/run_all.sh sparsity  3. start sparsity levels, Wanda and random (about 5 h)
#   bash scripts/run_all.sh controls  4. untrained masks, moved masks, 14 x 14 transfer (about 1.5 h)
#   bash scripts/run_all.sh length    5. 100 and 200 training steps, Deletion Tuning and fine-tuning (about 4 h)
# Results go to rerun/runs/<name>/, so that our saved results stay as they are. To analyse them:
#   RUNS_DIR=rerun/runs python src/analyze.py && RUNS_DIR=rerun/runs python src/make_figures.py
# (random_s0 to s2 in results/ are not made again: they come from an older version with another batch order.)
# A stopped run continues with the first category that has no result file.
set -euo pipefail
export PYTHONPATH="$PWD/deleting-weights/src" TOKENIZERS_PARALLELISM=false
PY=env/bin/python
OUT=${OUT:-rerun/runs}
RELEASED=released_masks/sft/llama-3.2-1b-instruct-mmlu-pro
run() { $PY src/run_dt.py --run "$1" --out "$OUT" "${@:2}"; }

smoke() {
  $PY checks/test_run_dt.py deleting-weights/src
  OUT=rerun/smoke
  run wanda --method dt --steps 20 --max_categories 2 --max_questions 20
  run random --method dt --init random --steps 20 --max_categories 2 --max_questions 20
  run fft --method fft --steps 20 --max_categories 1 --max_questions 20
}
main() {
  run base --method base
  run released --method released --masks_dir $RELEASED
  for s in 0 1 2; do
    run wanda_s$s --method dt --train_seed $s
    run randomp_s$s --method dt --init random --train_seed $s
    run fft_s$s --method fft --train_seed $s
  done
}
sparsity() {
  frac() { $PY -c "print(1/$1)"; }
  for s in 0 1; do
    for k in 512 128 32; do run wanda_sp${k}_s$s --method dt --init_sparsity "$(frac $k)" --train_seed $s; done
    run random_sp32_s$s --method dt --init random --init_sparsity "$(frac 32)" --train_seed $s
  done
  for s in 0 1 2; do
    run wanda_sp8_s$s --method dt --init_sparsity 0.125 --train_seed $s
    run random_sp8_s$s --method dt --init random --init_sparsity 0.125 --train_seed $s
  done
}
controls() {
  run untrained_wanda --method dt --steps 0
  run untrained_random --method dt --init random --steps 0
  run untrained_wanda_sp8 --method dt --steps 0 --init_sparsity 0.125
  run untrained_random_sp8 --method dt --init random --steps 0 --init_sparsity 0.125
  for r in wanda_s0 randomp_s0; do
    run shuffled_$r --method released --shuffle_masks --masks_dir "$OUT/$r/masks"
  done
  $PY src/transfer.py --masks_dir "$OUT/wanda_s0/masks" --out "$(dirname "$OUT")/transfer/wanda_s0"
  PYTHONPATH="$PYTHONPATH:src" $PY src/mask_stats.py "$OUT"
}
length() {
  for m in dt fft; do for k in 100 200; do for s in 0 1 2; do
    run "${m/dt/wanda}_st${k}_s$s" --method $m --steps $k --train_seed $s
  done; done; done
}
case "${1:-}" in smoke|main|sparsity|controls|length) "$1" ;; *) sed -n 2,12p "$0"; exit 1 ;; esac
