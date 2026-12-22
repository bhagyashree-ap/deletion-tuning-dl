# Sourced by every job in hpc/jobs. Everything lives on scratch.
export B=/scratch/gs4602/proj3
export HF_HOME=/scratch/gs4602/hf TOKENIZERS_PARALLELISM=false
export UV_CACHE_DIR=$B/.uv/cache UV_PYTHON_INSTALL_DIR=$B/.uv/python UV_LINK_MODE=copy
export PATH=$B/bin:$PATH PYTHONPATH=$B/deleting-weights/src PYTHONUNBUFFERED=1
PY=$B/env/bin/python
cd $B
run() {  # run <name> <run_dt.py flags>
  $PY src/run_dt.py --run "$1" --out "${OUT:-$B/runs}" "${@:2}"
}
need_smoke() { [ -e $B/smoke/OK ] || { echo "smoke test has not passed"; exit 1; }; export HF_HUB_OFFLINE=1; }
need_smoke2() {  # second code version (Dec 21, 22:50 ET): wait for its smoke test, which may run on the other GPU
  for _ in $(seq 90); do [ -e $B/smoke/OK2 ] && { export HF_HUB_OFFLINE=1; return; }; [ -e $B/queue/STOP ] && break; sleep 10; done
  echo "smoke test 2 has not passed"; exit 1; }
