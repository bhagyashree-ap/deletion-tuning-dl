#!/bin/bash
# Generic A100 door: when a Jupyter door session boots, every GPU on it pulls the next job from the
# staged queue and runs it. Called once per session by ~/.jupyter/jupyter_config.py.
#   queue/   *.job = bash scripts (sorted by name = priority). Each is claimed by an atomic mv into running/.
#   A job gets env GPU_IDS (comma list) and DOOR_JOB (Slurm id). 2-GPU jobs end in .2gpu.job; they run only on a
#   2-GPU door, and use both GPUs. Otherwise one worker per GPU.
#   done/ failed/ = finished jobs (exit code in logs/door_<name>.log). Kill switch: touch queue/STOP.
B=/scratch/gs4602/proj3
cd $B || exit 0
mkdir -p queue running done failed logs
NG=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
[ "$NG" -ge 1 ] || exit 0
echo "DOOR_UP job=$SLURM_JOB_ID part=$SLURM_JOB_PARTITION node=$(hostname) gpus=$NG $(date)" >> logs/door.log

claim() {  # $1 = allow 2-gpu jobs (1/0). Prints the claimed path in running/, or nothing.
  [ -e queue/STOP ] && return
  for j in $(ls queue/*.job 2>/dev/null | sort); do
    case $j in *.2gpu.job) [ "$1" = 1 ] || continue ;; *) [ "$1" = 1 ] && [ "$NG" -ge 2 ] && continue ;; esac
    n=$(basename $j)
    mv "$j" "running/$n" 2>/dev/null && { echo "running/$n"; return; }
  done
}

run_one() {  # $1 = job path in running/, $2 = GPU_IDS
  n=$(basename $1)
  echo "CLAIM $n gpus=$2 job=$SLURM_JOB_ID node=$(hostname) $(date)" >> logs/door.log
  GPU_IDS=$2 CUDA_VISIBLE_DEVICES=$2 DOOR_JOB=$SLURM_JOB_ID bash "$1" > logs/door_${n%.job}.log 2>&1
  rc=$?
  [ $rc = 0 ] && mv "$1" done/ || mv "$1" failed/
  echo "END $n rc=$rc $(date)" >> logs/door.log
}

worker() {  # $1 = GPU id
  while j=$(claim 0) && [ -n "$j" ]; do run_one "$j" "$1"; done
}

if [ "$NG" -ge 2 ]; then  # 2-GPU jobs first (one at a time, both GPUs), then per-GPU workers
  while j=$(claim 1) && [ -n "$j" ]; do run_one "$j" "0,1"; done
  worker 0 & worker 1 & wait
else
  worker 0
fi
echo "DOOR_IDLE job=$SLURM_JOB_ID queue empty $(date)" >> logs/door.log
