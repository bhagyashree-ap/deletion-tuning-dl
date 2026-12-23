# What does a learned deletion mask learn?

**This folder is the second pipeline behind Section 6.10 of the team report** (scoring probes, question-shuffled training, transfer of the released masks, mask forensics and noise variants); the main experiments are in the rest of this repository. The Section 6.10 numbers, without the 96 duplicated test questions, are in [`analysis/section_6_10/numbers.md`](analysis/section_6_10/numbers.md) (regenerate them with [`analysis/section_6_10/compute.py`](analysis/section_6_10/compute.py)). A quick start for graders is [below](#for-graders).

This repository reproduces and analyses **Deletion Tuning** (DT; Lu, Yang, Lasby, Pote, Ioannou, Ren, *The Surprising
Effectiveness of Deleting Weights in LLM Post-Training*, NeurIPS 2026,
[arXiv:2611.10866](https://arxiv.org/abs/2611.10866)) in its supervised fine-tuning setting. It is a final project
for NYU's Deep Learning course (Fall 2026). DT keeps the pretrained weights fixed and learns which of them to delete.
Here, Llama 3.2 1B Instruct learns one deletion mask over its 16 `gate_proj` matrices for each of the 14 MMLU-Pro
categories. Full fine-tuning (FFT) on the same data and steps is the baseline. The study asks three questions:
**(a)** is the gain subject knowledge, or something task-agnostic, either format repair (the missing BOS token) or a
question-independent answer prior such as a preference for long options? **(b)** which deletions come from the Wanda
prior, which from the initial noise, and which from the training signal? **(c)** how does DT compare with FFT?

Pre-registered plan
and predictions P1-P7, committed before any GPU result (commit `1ffac4b`): [`docs/plan.md`](docs/plan.md).
Experiment log: [`NOTES.md`](NOTES.md). Executed results (numbers, intervals and plots recomputed on a CPU):
[`notebooks/results.ipynb`](notebooks/results.ipynb).

## For graders

```bash
git clone https://github.com/bhagyashree-ap/deletion-tuning-dl && cd deletion-tuning-dl/second_pipeline
python3 -m venv ~/venvs/dl3 && source ~/venvs/dl3/bin/activate   # Python 3.12 or 3.13 (torch 2.7.1 has no 3.14 wheels)
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
export PYTHONPATH=src:third_party/deleting_weights/src   # for python -m dmask.fetch and the commands below
scripts/run_notebook.sh   # re-executes notebooks/results.ipynb: about 5 min on a CPU; downloads 13 MB, sha256-checked
```

- **Notebook.** [`notebooks/results.ipynb`](notebooks/results.ipynb) is committed with its outputs and can be read as
  it is; it recomputes the main results from the run records in `results/runs/` ([(h)](#h-results-notebook-cpu)).
  Re-executing it rewrites this file; `git checkout notebooks/results.ipynb` restores the committed copy.
- **Tests.** The commands of [(a)](#a-cpu-tests), after `python -m dmask.fetch` ([Setup](#setup), 2.5 GB); without
  it, after the quick start's 13 MB download, 58 of the 349 tests skip (106 with an empty `$DL3_DATA`; one more in
  each case without `shellcheck`).
- **Report to files.** Table 1: [`scripts/hpc/runs.sh`](scripts/hpc/runs.sh). Every quoted number:
  [`figures/data/report_numbers.md`](figures/data/report_numbers.md) (and `.json`); Table 2 is in its sections
  "Accuracy (macro, 95% CI)", "Repeated test questions" and "Question-shuffled training ...", Table 3 in
  "Initialisation variants, A100 runs: summary" and [`variants_A100.csv`](figures/data/variants_A100.csv). Figure 1:
  `figures/F2_gain_vs_longest.pdf`, `F3_own_minus_others.pdf`; Figure 2: `F4_k_histogram.pdf`, `F6_learning_curve.pdf`.
- **Rebuilding from the repository alone.** Once the notebook has fetched its 13 MB,
  `DL3_RESULTS=results N_BOOT=200 figures/make_figures.sh --out /tmp/figs` (5-6 min) rebuilds F1-F3, F6 (without the
  saved masks), F6b and the record-based part of `report_numbers`. F4 needs the released masks
  (`python -m dmask.fetch`; it then shows only them); F5 and the mask forensics need the runs' mask folders (about
  1.4 GB, not in the repository). Keep `--out`: with the default, `figures/`, it would overwrite the committed figures
  and `figures/data/` (200-resample intervals, an empty `forensics_runs.json`, a partial `report_numbers.md`);
  `git checkout figures/` restores them.

## Key results

Mean of the 14 per-category accuracies (%) on the 3,014 test questions of the paper's split, A100 unless marked, with
95% CIs from a paired bootstrap of questions within category ([`report_numbers.md`](figures/data/report_numbers.md)).

| arm | accuracy [95% CI] | gain over base [95% CI] | paper (Table 5) |
|---|---|---|---|
| chance (uniform guess) | 11.34 [11.17, 11.53] | | |
| longest option (a rule, no model) | 20.01 [18.64, 21.36] | | |
| base model | 10.32 [9.18, 11.46] | | 10.37 |
| released DT masks (the authors') | 19.46 [17.98, 20.97] | +9.14 [+7.66, +10.66] | 18.62 |
| our DT (`dt-n0d0`) | 19.15 [17.65, 20.66] | +8.83 [+7.35, +10.35] | 18.62 |
| our DT, 4 noise/data seed settings | 19.09-19.16 (sd 0.03) | | |
| FFT, lr 3e-6 (`fft-lr3e-6-d0`) | 19.21 [17.78, 20.72] | +8.90 [+7.40, +10.45] | 16.97 |
| FFT, lr 3e-6, 3 data seeds | 18.91-19.21 (sd 0.16) | | |
| FFT, lr 1e-5 (`fft-lr1e-5-d0`) | 17.04 [15.66, 18.47] | | |
| DT minus FFT, same data seed (0; 1; 2) | -0.07 [-1.27, +1.11]; +0.12; +0.17 | | +1.65 |
| DT trained on question-shuffled pairs (`dt-shufq`) | 13.55 [12.29, 14.86] | +3.24 [+1.96, +4.52] | |
| released masks, T4: current / [older MMLU-Pro file](#deviations-from-the-authors-code) | 19.55 / 18.88 | +9.22 / +8.41 | 18.62 |

- **No advantage for DT over FFT here.** At the paper's learning rate FFT is level with DT over three data seeds. At
  1e-5 it falls to 17.04, near the paper's FFT (16.97): the higher rate opens the paper's gap instead of closing it.
- **Not format repair.** Adding the BOS token lifts the base model by 1.03 points: 11% [3%, 20%] of the released
  masks' gain (the pre-registered bar for "mostly format repair" was 50%). The masks lose about a point with BOS;
  FFT does not.
- **Not a length shortcut.** The longest-option rule scores as high as the models, yet where the answer is strictly
  shorter than the longest option the gain is as large as overall (ratio 1.15-1.21; shortcut: < 0.33).
- **About 2 points are recall** of 92 test questions that repeat a same-category training question with the same
  answer (health 46, law 46): the base model answers 10 of them, the released masks and DT 82, FFT 91. Without them
  the gains are +7.09 (released), +6.78 (DT) and +6.70 (FFT).
- **Most of the rest is specific to the category and to the question-answer pairs.** Without the repeats, the
  released masks gain on average 4.99 [3.79, 6.21] points more on their own category than the other 13 masks gain
  there (7.01 [5.77, 8.28] with the repeats; mean over the 14 categories; only the released masks were evaluated
  across categories). DT trained on answers paired with other questions keeps 37% [23%, 50%] of the gain (bar for
  "mainly question-independent": 2/3) and scores about as well without the question: it learns an answer prior.
- **The Wanda prior's core adds almost nothing.** Cut to their shared core (127,669 weights deleted by all 14), the
  released masks score 0.28 [0.03, 0.58] points above the base model; without it they keep their accuracy.
- **The initial noise decides which weights can be deleted.** 95.5% of the weights DT newly deletes started at noise
  z < -1 (15.9% of all weights did). Outside the Wanda sets, two categories trained from one noise draw share
  deletions at 22.5 times chance, one category trained from two draws at 7.5 times, and two categories from two draws
  at 1.1 times; the two draws score the same (19.15 and 19.16).
- **The noise scale sets the final sparsity:** 4.19% of the gate weights at noise std 0.005, 0.96% at 0.01 (the
  paper's), 0.40% at 0.02 and 0.15% without noise (mean over the 14 masks). Accuracy is highest at 0.01: 19.15,
  against 18.22, 14.19 and 14.75.
- **The sharpness schedule matters too, the prior's starting deletions do not.** With the mask sharpness fixed at 1000
  from the start, the masks end at 0.50% (pre-registered noise-driven reading: stay near the start, 0.14-0.23%) and
  score 15.46, 3.69 [2.61, 4.82] points below `dt-n0d0`. Started with nothing deleted and no noise, DT deletes 0.10%
  and scores 14.69, level with the noise-free start from the Wanda prior (14.75; +0.06 [-0.34, +0.48] for the prior).

## Repository layout

| path | contents |
|---|---|
| `src/dmask/train.py` | DT and FFT training, one model per category, each evaluated in the same process (CLI) |
| `src/dmask/evaluate.py` | the one evaluation engine for every arm, and the evaluation-only CLI (base model, released or saved masks, mask transforms, 14 x 14 transfer) |
| `src/dmask/init.py`, `masks.py` | initial mask logits (the paper's noisy Wanda prior and noise-free controls); masks in the authors' format, transforms, statistics |
| `src/dmask/data.py`, `records.py` | the authors' MMLU-Pro split and the four input variants; per-option evaluation records and accuracies |
| `src/dmask/fetch.py`, `check_setup.py`, `smoke.py`, `paths.py` | download and verify the pinned model, data and masks; offline checks; the GPU smoke test; paths, the 14 categories and shared constants |
| `analysis/` | CPU analyses of the run outputs: `questions` (the split, its repeated questions), `results` (reading the pulled runs), `stats` (bootstrap, Spearman), `shortcut` (answer-length rules), `records` (accuracies, paired differences, subsets), `forensics` (mask overlaps, shared-start null), `figures`, `report_numbers` and `review` (every number the report quotes); `plan.py` holds the pre-registered thresholds |
| `figures/` | figures F1-F6 and F6b (`F6_learning_curve`: dt-n0d0's accuracy over training steps, beside F4 in the report's Figure 2), as PDF and PNG; `data/` (every plotted and quoted number, including `report_numbers.md`); `make_figures.sh` |
| `docs/` | `plan.md` (pre-registration), `DESIGN.md` (code design and exact behaviour), `analysis.md` (every number and figure), `model_files.md` (file provenance) |
| `configs/` | `pins.json` (every downloaded file: repository, commit, size, sha256 and, for plain git files, the git blob id), `token_ids.json` (token ids the checks expect) |
| `scripts/hpc/` | NYU HPC Slurm scripts: setup, the run list (`runs.sh`), chains, exports |
| `scripts/kaggle/make_kernel.py` | builds a Kaggle GPU kernel (2 x T4) that runs this code |
| `scripts/pull_results.sh` | downloads exported results from Kaggle and verifies them |
| `results/runs/<run>/` | every pulled run without its masks (`run.json`, `history.jsonl`, the A100 runs' logs, evaluation records), copied by `scripts/collect_records.sh` |
| `notebooks/results.ipynb` | the executed results notebook: main numbers with 95% CIs, diagnostics and plots, recomputed on a CPU from `results/`; `scripts/make_notebook.py` writes and runs it, `scripts/run_notebook.sh` is the short form ([(h)](#h-results-notebook-cpu)) |
| `tests/` | CPU tests: `tests/` (dmask), `tests/hpc/` (the scripts against a stand-in Slurm), `tests/analysis/` |
| `third_party/deleting_weights/` | the authors' SFT code, vendored unchanged |

## Setup

Versions used (the GPU columns as each run's `run.json` records them, except zstandard, which the HPC setup and the
Kaggle kernels install at 0.25.0):

| | A100 runs (NYU HPC) | T4 runs (Kaggle) | CPU tests and analysis |
|---|---|---|---|
| Python | 3.12.16 | 3.13.16 | 3.13.18 |
| PyTorch (CUDA) | 2.7.1+cu126 (12.6) | 2.11.0+cu130 (13.0) | 2.7.1+cpu |
| transformers / accelerate / datasets | 4.52.4 / 1.7.0 / 3.6.0 | 4.52.4 / 1.7.0 / 3.6.0 | 4.52.4 / 1.7.0 / 3.6.0 |
| numpy / zstandard | 2.5.5 / 0.25.0 | 2.1.3 / 0.25.0 | 2.5.5 / 0.25.0 |
| analysis, tests, Kaggle CLI | | | pandas 3.1.2, matplotlib 3.11.2, pyarrow 26.0.1, huggingface_hub 0.36.2, pytest 9.2.0, kaggle 2.2.5 |
| code commit | `1c652fc` | `6f0cb04` (evaluations, `dt-math-t4`), `5fb938c` (DT runs) | this checkout |

At the two T4 commits, `src/` differs from `1c652fc` only in the question-shuffled control and in download retries,
which the T4 runs do not use.

```bash
git clone https://github.com/bhagyashree-ap/deletion-tuning-dl && cd deletion-tuning-dl/second_pipeline
python3 -m venv ~/venvs/dl3 && source ~/venvs/dl3/bin/activate   # Python 3.12 or 3.13 (torch 2.7.1 has no 3.14 wheels)
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu   # CPU; on a GPU, the build for its CUDA
pip install -r requirements.txt                          # the pinned versions above (plus nbclient, ruff, ...)
pip install kaggle==2.2.5                                # only for (d) and (e)
export PYTHONPATH=src:third_party/deleting_weights/src   # every command below runs from the repository root
export DL3_DATA=$HOME/dl3_data                           # model, MMLU-Pro and released masks (about 2.5 GB)
```

For the A100 runs' build, the PyTorch index is `https://download.pytorch.org/whl/cu126`. `requirements.txt` pins
`torch==2.7.1`, which the build installed first satisfies, so pip keeps it.

**Model, data and masks.** `dmask.fetch` downloads the pinned files into `$DL3_DATA` and verifies each one against
[`configs/pins.json`](configs/pins.json). Access to Hugging Face is anonymous: no token is needed.

```bash
python -m dmask.fetch                                  # model/, mmlu_pro/test.parquet, authors_masks/<category>/
HF_HUB_OFFLINE=1 python -m dmask.check_setup --hash    # offline; the last line must be CHECK_SETUP OK
(cd third_party/deleting_weights/src && sha256sum -c ../SHA256SUMS)   # the vendored code is unchanged
```

`check_setup` checks each file's size and sha256 (and git blob id where pinned), the model's shapes, Meta's tokenizer,
the token ids, the seed-0 split and the 14 released masks. The pins (evidence in
[`docs/model_files.md`](docs/model_files.md)):

- **Model.** Meta's `meta-llama/Llama-3.2-1B-Instruct` (revision `9213176`) is gated, so the six files the code reads
  come from byte-identical ungated copies: `model.safetensors` from `unsloth/Llama-3.2-1B-Instruct` @ `5a8abab4` (sha256
  confirmed through the git-LFS pointer in Meta's public file tree), the five config and tokenizer files from
  `alpindale/Llama-3.2-1B-Instruct` @ `f92201d8` (git blob ids equal to Meta's). `pins.json` also lists
  byte-identical fallback copies, which `dmask.fetch` tries if a source fails. The Llama 3.2 Community License applies.
- **MMLU-Pro.** `TIGER-Lab/MMLU-Pro` @ `b189ec76`, `data/test-00000-of-00001.parquet` (sha256 `0e24a191...9ad8`). The
  authors' code splits it per category, seed 0: 25% for testing, 75% for training.
- **Released masks.** `Jacklu0831/deletion-tuning-masks` @ `dfe80f9f`, `sft/llama-3.2-1b-instruct-mmlu-pro/<category>/`.

**Environment variables.**

| variable | used by | meaning |
|---|---|---|
| `DL3_DATA` | dmask, tests, analysis, `make_figures.sh`, the notebook | the data folder (default `~/dl3_data` everywhere) |
| `DL3_RESULTS` | analysis, `make_figures.sh`, `pull_results.sh`, `collect_records.sh`, the notebook | the results root; the analyses read `$DL3_RESULTS/runs/<run>/` (default `~/dl3_results`; the notebook reads the committed `results/` unless it is set) |
| `PYTHON`, `KAGGLE` | `make_figures.sh` and `run_notebook.sh`; `pull_results.sh` | the interpreter (default `python3`); the kaggle CLI (default: `kaggle` on the PATH) |
| `DL3_RUNS` | shell only (commands below, HPC scripts, Kaggle kernels) | where runs write; Python sees only `--out` |
| `DL3_CODE_COMMIT` | dmask | the code version recorded in each `run.json` (null if unset; the HPC scripts and Kaggle kernels set it) |
| `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | libraries | the HPC runs set these; they are recommended for GPU runs |
| `DL3_ROOT`, `DL3_REPO_URL`, `DL3_ACCOUNT`, `DL3_GPU_PARTITION`, `DL3_ENV_DIR`, `DL3_OVERLAY`, `DL3_SIF`, `DL3_DATASET`, `DL3_CUTOFF_UTC`, `KAGGLE_CONFIG_DIR`, ... | `scripts/hpc/` | cluster settings, listed with their defaults in [`scripts/hpc/lib.sh`](scripts/hpc/lib.sh); `DL3_HOURS` sets the time per chain (`submit.sh`) |

**GPU.** Training and evaluation run under bf16 autocast. DT fits a 16 GB T4 (peak 12.1 GiB), but a 14-category run
takes about 10 times as long as on an A100 (4.4-4.8 h against 28 min; training alone about 12 times; the T4 has no
native bf16). FFT needs a 40 GB A100 (peak 25.8 GiB); it runs out of memory on the T4. Evaluation-only runs need about
6 GiB. Memory figures are PyTorch's peak allocation in GiB (2^30 bytes).

## Reproducing

### (a) CPU tests

```bash
python -m pytest tests -q --ignore=tests/hpc --ignore=tests/analysis   # dmask, about 5 min
python -m pytest tests/hpc -q --confcutdir=tests/hpc                  # cluster and pull scripts, about 1.5 min
python -m pytest tests/analysis -q                                    # analyses, about 4 min
ruff check .                                                           # lint (settings in ruff.toml)
```

Without the data, 243 of the 349 tests pass and 106 skip (those that read the MMLU-Pro parquet, the tokenizer, the
model or the released masks); with only the notebook's 13 MB download (the quick start for graders), 291 pass and 58
skip; after `python -m dmask.fetch` all 349 pass. All three counts assume `shellcheck` on the PATH or in
`$SHELLCHECK` (`pip install shellcheck-py==0.11.0.1`); without it, the static check of the HPC scripts skips.

- **dmask:** on a tiny random Llama (2 layers, hidden size 64, real tokenizer), DT and FFT training states are
  bit-identical to the authors' `train_task`, and evaluation losses to their `eval_mmlu_pro`; also the split, input
  variants, masks, initial sparsities, both CLIs end to end and a CPU smoke test. Once the model is fetched, one more
  test checks the real 1B model on CPU (about 30 s) against the authors' evaluation.
- **tests/hpc:** every cluster script and `pull_results.sh` against a stand-in Slurm and Kaggle (needs bash, git, GNU
  coreutils and tar, and flock; no torch). **tests/analysis:** the analyses on synthetic runs and on the real data.

### (b) Single runs on one GPU

These commands repeat the runs of [`scripts/hpc/runs.sh`](scripts/hpc/runs.sh) with the same arguments:

```bash
export DL3_RESULTS=$HOME/dl3_results DL3_RUNS=$HOME/dl3_results/runs   # outputs go where the analyses look
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DL3_CODE_COMMIT=$(git rev-parse --short HEAD)   # recorded in run.json
python -u -m dmask.smoke --out $DL3_RUNS/smoke        # GPU smoke test, about 2 min on an A100
# DT with the paper's settings (noise seed 0, data seed 0), keeping the masks at steps 100-300:
python -u -m dmask.train --out $DL3_RUNS/dt-n0d0 --method dt --noise_seed 0 --data_seed 0 \
    --save_mask_steps 100,200,300 --eval_variants plain,null,bos,bos_null
# FFT at the paper's learning rate:
python -u -m dmask.train --out $DL3_RUNS/fft-lr3e-6-d0 --method fft --lr 3e-6 --data_seed 0 \
    --eval_variants plain,null,bos,bos_null
```

Every training run writes `history.jsonl`, `eval/<variant>.npz` and `.json` (per-option losses) and `run.json`
(arguments, versions, per-category accuracy, time, memory). DT runs also write `masks/`, `masks_wanda/` and
`masks_init/`, and `dt-n0d0` its step masks `masks_step100/` to `masks_step300/`. The other training runs pass only
the flags below, so they keep the default `--eval_variants plain,null`; every DT run except `dt-n0d0` also passes
`--save_mask_steps ''` (no step masks):

| runs | flags |
|---|---|
| `dt-n1d0`, `dt-n0d1`, `dt-n2d2`, `dt-n0d0-rep` | `--method dt --noise_seed N --data_seed D` (the repeat measures GPU nondeterminism) |
| `dt-shufq`, `fft-shufq` | `--method dt --shuffle_questions`; `--method fft --lr 3e-6 --shuffle_questions` |
| `fft-lr1e-5-d0`, `fft-lr3e-6-d1`, `fft-lr3e-6-d2` | `--method fft --lr 1e-5 --data_seed 0`; `--method fft --lr 3e-6 --data_seed 1` (or `2`) |
| `dt-nonoise`, `dt-randpos`, `dt-keepall` | `--method dt --init wanda_nonoise` (or `random_pos`, `keep_all`) |
| `dt-sigma0.005`, `dt-sigma0.02` | `--method dt --noise_std 0.005` (or `0.02`) |
| `dt-sharp1000` | `--method dt --sharpness_start 1000 --sharpness_end 1000` |

Evaluation-only runs (each writes `eval/<label>[/<transform>]/<variant>.npz` and `.json`, `summary.json` and
`run.json`):

```bash
A=$DL3_DATA/authors_masks=authors   # a mask folder and its label (the default of --what masks)
python -u -m dmask.evaluate --out $DL3_RUNS/e-base --what base --variants plain,null,bos,bos_null
python -u -m dmask.evaluate --out $DL3_RUNS/e-authors --what masks --mask_root $A --pairs own \
    --variants plain,null,bos,bos_null
python -u -m dmask.evaluate --out $DL3_RUNS/e-authors-parts --what masks --mask_root $A --pairs own \
    --transforms core_only,tail_only,half,random_count --variants plain
python -u -m dmask.evaluate --out $DL3_RUNS/e-authors-transfer --what masks --mask_root $A --pairs all --variants plain
S=$DL3_RUNS/dt-n0d0/masks_step   # needs dt-n0d0
python -u -m dmask.evaluate --out $DL3_RUNS/e-dt-steps --what masks --mask_root ${S}100=step100 \
    --mask_root ${S}200=step200 --mask_root ${S}300=step300 --pairs own --variants plain
```

The two runs on the older MMLU-Pro file (revision `95f42cf8`) are not in `runs.sh`. They ran on a T4 only, in the
check kernel of (d). The commands below write the folder names the analyses read, `e-base-oldpq-t4` and
`e-authors-oldpq-t4` (the analyses take the GPU type from the `-t4` suffix and measure the masks' gain against
`e-base-oldpq-t4`). The download needs the network, hence `HF_HUB_OFFLINE=0`:

```bash
HF_HUB_OFFLINE=0 python -c "import huggingface_hub as h; print(h.hf_hub_download('TIGER-Lab/MMLU-Pro', \
  'data/test-00000-of-00001.parquet', repo_type='dataset', revision='95f42cf8724c53413b8a5535f80c6c4e5381d40a', \
  local_dir='$DL3_DATA/mmlu_pro_old'))"
OLD=$DL3_DATA/mmlu_pro_old/data/test-00000-of-00001.parquet
echo "88bae2ff3b298bfaba228461d4ad4ee3033107329d2548ae3e3b27a34e6c0e2a  $OLD" | sha256sum -c   # must print OK
python -u -m dmask.evaluate --out $DL3_RUNS/e-base-oldpq-t4 --what base --variants plain --mmlu_parquet $OLD
python -u -m dmask.evaluate --out $DL3_RUNS/e-authors-oldpq-t4 --what masks --pairs own --variants plain \
    --mmlu_parquet $OLD
```

### (c) All runs on NYU HPC

Step by step in [`scripts/hpc/README.md`](scripts/hpc/README.md) (Open OnDemand at ood.burst.hpc.nyu.edu, NYU VPN):

```bash
bash scripts/hpc/setup.sh             # once, on a CPU node (about 10 min); the last line must be READY
bash scripts/hpc/submit.sh --dry-run  # print the jobs without submitting anything
bash scripts/hpc/submit.sh            # submit the chains and the exports
bash scripts/hpc/status.sh            # queued jobs, each run's state, the exports
```

- **`setup.sh`** checks the environment, installs zstandard, runs `dmask.fetch` and `dmask.check_setup`, and makes a
  test upload to the Kaggle dataset. **`submit.sh`** submits `dl3-chain1` (the first five runs of `runs.sh`),
  `dl3-export`, `dl3-chain2`, `dl3-export2`, `dl3-chain3` and `dl3-final` (last export, plus a watchdog that resubmits
  at most 3 times before `DL3_CUTOFF_UTC`, a date in this study's schedule: set a later one); chains get 7 h if the
  partition allows it (`sinfo`), else 4 h or the partition's lower limit (`DL3_HOURS` overrides).
- **`chain.sbatch`** (one A100 job) skips runs that are finished, lack a prerequisite, failed twice with the same code
  or do not fit the remaining time; each run gets 1.5 times its budget. **`run.sh`** runs the module in a Singularity
  or Apptainer container. **`export.sh`** uploads every newly finished run (results and masks, never model weights)
  with an md5 manifest as a new version of a private Kaggle dataset.
- **Elsewhere:** the scripts reuse a Singularity overlay with the Python environment from an earlier project
  (`DL3_ENV_DIR`, `DL3_OVERLAY`, `DL3_SIF`) and a Kaggle key (`KAGGLE_CONFIG_DIR`); point these at your own, set
  `DL3_DATASET` to your own Kaggle dataset, `DL3_REPO_URL` to the repository `get_code.sh` clones the code from, and
  `DL3_ACCOUNT` and the partitions to your cluster's.

### (d) Kaggle T4 runs

`scripts/kaggle/make_kernel.py` builds a private Kaggle script kernel that embeds `src/`, `third_party/` and
`configs/`. On Kaggle it installs transformers 4.52.4, accelerate 1.7.0, datasets 3.6.0 and zstandard 0.25.0 over
Kaggle's PyTorch, checks bf16, runs `dmask.fetch` and `dmask.check_setup`, then runs each `--cmd` in turn with bash
from the code folder, with `DL3_RUNS=/kaggle/working/runs` (logs and `status.json` go to `/kaggle/working/`).
`--max_hours` (default 6) caps the session; the T4 training kernels used 10. Pushing needs the kaggle CLI with your
API credentials, and Kaggle gives GPUs and internet access only to phone-verified accounts.

```bash
KAGGLE_USER=your-kaggle-username
python scripts/kaggle/make_kernel.py --slug dl3-t4-a --owner $KAGGLE_USER --out /tmp/dl3-t4-a --max_hours 10 \
    --cmd 'python -u -m dmask.train --out $DL3_RUNS/dt-n0d0-t4 --method dt --noise_seed 0 --data_seed 0 --save_mask_steps ""'
kaggle kernels push -p /tmp/dl3-t4-a --accelerator NvidiaTeslaT4   # uploads it and starts a GPU session (2 x T4)
kaggle kernels status $KAGGLE_USER/dl3-t4-a
kaggle kernels output $KAGGLE_USER/dl3-t4-a -p /tmp/dl3-t4-a-out   # then copy its runs/<run>/ to $DL3_RESULTS/runs/
```

The T4 training runs are the `runs.sh` runs of the same name plus `-t4`, all with `--save_mask_steps ''`; unlike
`dt-n0d0`, `dt-n0d0-t4` keeps the default `--eval_variants plain,null`. Each of the kernels `dl3-t4-a` to `dl3-t4-d`
runs two of them at once, one per GPU, with a single `--cmd` of this form:

```text
(CUDA_VISIBLE_DEVICES=0 <command of run 1> > /kaggle/working/logs/<run 1>.log 2>&1) &
(CUDA_VISIBLE_DEVICES=1 <command of run 2> > /kaggle/working/logs/<run 2>.log 2>&1) & wait
```

| kernel | GPU 0 | GPU 1 |
|---|---|---|
| `dl3-t4-a` | `dt-n0d0-t4` | `dt-sigma0.005-t4` |
| `dl3-t4-b` | `dt-sigma0.02-t4` | `dt-nonoise-t4` |
| `dl3-t4-c` | `dt-randpos-t4` | `dt-keepall-t4` |
| `dl3-t4-d` | `dt-sharp1000-t4` | `dt-n0d0-rep-t4` |

`dl3-t4-c` and `dl3-t4-d` ran to the end, but their outputs were never downloaded (Kaggle answered HTTP 429): their
four runs are not pulled, so they are not part of the results. Their A100 runs are.

An earlier check kernel (`dl3-gpu-smoke`, `--max_hours 8`) ran, one after another, the smoke test (its FFT part ran
out of memory), `e-authors` (as in (b), with the default `--mask_root`) and `e-base`, the two older-file runs of
(b), and `dt-math` (`--method dt --tasks math`); their folders got the `-t4` suffix when copied to the results.

### (e) Pulling exported results

```bash
DL3_DATASET=your-kaggle-username/dl3-hpc-results bash scripts/pull_results.sh   # the dataset the exports of (c) went to
```

It pulls into the folder given as its argument, else `$DL3_RESULTS`, else `~/dl3_results`. It downloads the archives
not yet pulled, checks their md5s and members against the manifests, moves `runs/<run>/` to `runs/` there and the rest
(logs, manifest) to `exports/<stamp>/`; it only reads from Kaggle. `KAGGLE` picks the kaggle CLI (default: `kaggle`
on the PATH). Export `KAGGLE_USERNAME` and `KAGGLE_KEY` first (the values in your `kaggle.json`), or set
`KAGGLE_API_TOKEN`: if the first two are unset, the script sets placeholders for a proxy that adds the key, and these
override `kaggle.json`. This study's exports are in a private dataset; every number derived from them is in
`figures/data/`.

### (f) Analysis and figures (CPU)

```bash
export DL3_RESULTS=$HOME/dl3_results                    # the runs from (b) to (e); DL3_DATA as in Setup
figures/make_figures.sh                                 # everything, into figures/
figures/make_figures.sh --dry-run                       # print the steps without running them
N_BOOT=2000 figures/make_figures.sh --out /tmp/figs     # fewer bootstrap resamples, into another folder
```

Steps, in order: answer-length rules (`analysis.shortcut`), mask forensics (`analysis.forensics`), each run's records
against the base model on the same GPU and data (`analysis.records`), figures F1-F6 and F6b (`analysis.figures`; F6b,
`F6_learning_curve`, is F6's accuracy panel alone, drawn beside F4 in the report's Figure 2), and
[`figures/data/report_numbers.md`](figures/data/report_numbers.md) / `.json` (`analysis.report_numbers`). Missing
inputs are skipped and listed; `PYTHON` picks the interpreter (otherwise `python3` on the PATH); the script sets
`PYTHONPATH` itself; the shared-start null takes a few minutes once, then is cached. With `DL3_RESULTS=results` it
reads the committed records, which lack the masks (see [For graders](#for-graders)).
[`docs/analysis.md`](docs/analysis.md) explains every output; each module has `--help`.

### (h) Results notebook (CPU)

[`notebooks/results.ipynb`](notebooks/results.ipynb) is committed with its outputs (10,000 resamples, so the values
equal `report_numbers.md`). It recomputes the main results from the records in `results/runs/` with the `analysis`
package. Sections: 1 setup; 2 the data; 3 the runs: the 33 pulled, and the four Kaggle T4 copies that ran but were not
pulled (`dt-randpos-t4`, `dt-keepall-t4`, `dt-sharp1000-t4`, `dt-n0d0-rep-t4`; see (d)); 4 accuracy with 95%
paired-bootstrap intervals, under each scoring, the seed runs, DT minus FFT per data seed and FFT at lr 1e-5 (P1, P7);
5 per category; 6 where the gain comes from: BOS (P2), answer length (P3), answer prior and PMI (P3), the 92 repeated
test questions, question-shuffled training (P3) and the transfer run (P4); 7 the training dynamics of `dt-n0d0`; 8
mask forensics: the released masks, the released masks cut into parts (P6), the shared-start null and P5's overlap
cells, the initialisation variants including keep-all and sharpness 1000 (P5, P6), and every run on the 92 repeats; 9
compute; 10 failure cases; 11 the verdicts of P1-P7; 12 a summary. The forensics need the masks, which are not in the
repository, so section 8 prints their numbers from `figures/data/` (its accuracies come from the records). Besides its
own plots, the notebook shows the committed figures `F3_own_minus_others` (section 6), `F4_k_histogram`, `F5_noise`
and `F5_noise_t4` (section 8).

```bash
python scripts/make_notebook.py              # write notebooks/results.ipynb from the cells in the script, not executed
python scripts/make_notebook.py --execute    # write it, then run it in place (scripts/run_notebook.sh does the same)
```

Writing the notebook needs nbformat; `--execute` also needs nbclient and ipykernel (all three are pinned in
`requirements.txt`). It runs the notebook with `notebooks/` as the working directory in about 5 minutes on a CPU and
exits with status 1 if a cell fails, including the last cell when a number quoted in a Markdown reading no longer
matches the outputs (its error lists the readings to update in `scripts/make_notebook.py`). The notebook first
downloads into `$DL3_DATA` (default `~/dl3_data`), only if missing, the files the analyses read: the MMLU-Pro test
parquet and the tokenizer files and `config.json` of Llama 3.2 1B Instruct (about 13 MB, pinned and sha256-checked;
never the model weights). It reads `results/runs/` unless `DL3_RESULTS` is set (unset it if you exported it for
(b)-(f)); `N_BOOT` lowers the number of resamples for a quick look (the intervals then differ from
`report_numbers.md`, and the readings' checks only print a note).

## Hyperparameters

The paper's values (its Section 5.1 and the authors' `scripts/train_sft.sh` at the pinned commit, which is not
vendored here) are the defaults of [`src/dmask/train.py`](src/dmask/train.py):

| | DT | FFT |
|---|---|---|
| trainable parameters | 268,435,456 mask logits (fp32), one per `gate_proj` weight (16 x 8192 x 2048; 21.7% of the model) | all 1,235,814,400 weights (fp32 master copy) |
| optimizer | AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0, constant learning rate, no warm-up | same |
| learning rate | 5e-4 | 3e-6 (the paper's); 1e-5 as a second value |
| batch size, steps | 4 questions per step (no accumulation), 400 steps per category, final step evaluated | same |
| mask | training: soft mask sigmoid(s * logit), with s rising linearly from 100 to 1000 over the 400 steps; evaluation: hard mask, logit > 0 | - |
| regulariser | loss = CE - lambda * (1 - t/400) * sum of (W * mask)^2 over the masked layers (W detached), lambda = 1e-5: kept weight mass is rewarded, less so over time | - |
| initial logits | N(0, 0.01^2) from a seeded CPU generator; one draw shared by the 14 categories of a run | - |
| Wanda prior | per category and layer, the weights whose score \|W_ij\| * a_j (a_j: the L2 norm of column j's inputs, summed over the category's training batches) lies below the 8,192nd smallest (1/2048 of the layer, so at most 8,191) are shifted by -3 sigma and all others by +3 sigma (sigma = the layer's logit std); expected initial sparsity 0.184% | - |
| clipping, checkpointing | gradient norm clipped at 1.0; gradient checkpointing on (non-reentrant) | same |
| precision | bf16 autocast (Accelerate); frozen weights in bf16; TF32 matmuls in training, off in evaluation | bf16 autocast over fp32 weights; same TF32 use; evaluated from a bf16 copy |
| data and seeds | the authors' per-category split of the MMLU-Pro test set, seed 0: 3,014 test and 9,018 training questions (9,008 within the 588-token limit). Noise seed 0 and data seed 0 for the main run (others in `runs.sh`); each category's loader shuffles with seed 1000 * data_seed + category index and drops the incomplete last batch | same (data seeds 0, 1, 2) |
| evaluation | per option, mean answer-token cross-entropy after `{question}\n`, without BOS, as in the authors' `eval_mmlu_pro`; lowest loss wins (first on ties); an option is correct if its text equals the answer's after strip and lower-casing; macro mean over the 14 categories. Variants: plain, option only, and both with BOS; PMI uses the summed losses, plain minus option only. | same |

## Compute

GPUs: NYU HPC Cloud Bursting (NVIDIA A100-SXM4-40GB) and Kaggle (Tesla T4 16 GB, two per session). Measured by the
runs (`run.json`, `smoke.json`; see "Compute" in [`figures/data/report_numbers.md`](figures/data/report_numbers.md)):

| run | GPU | time | peak GPU memory (GiB) |
|---|---|---|---|
| DT, 14 categories (`dt-n0d0`) | A100 | 28 min; training 68-73 s per category (0.17 s/step) | 12.1 training, 11.5 evaluation |
| FFT, 14 categories (`fft-lr3e-6-d0`) | A100 | 33 min; training 91-97 s per category (0.23 s/step) | 25.8 training, 10.8 evaluation |
| base model or released masks, 4 input variants | A100 | 11 min each | 6.2 |
| GPU smoke test (longest batch, 4 x 573 tokens) | A100 | 2 min; DT 0.20 s/step, FFT 0.28 s/step | DT 9.6, FFT 23.3 |
| DT, 14 categories (the `-t4` runs) | T4 | 4.4-4.8 h (3.3-3.7 h training) | 12.1 training, 11.5 evaluation |
| base model or released masks, 4 input variants | T4 | 2.2 h each | 6.2 |

In all, training and evaluation (model loading excluded) took 8.05 A100 GPU-hours (12 DT runs 4.42, 5 FFT runs 2.32,
evaluations 1.31) and 24.47 T4 GPU-hours (5 DT runs 18.34, evaluations 6.13); per run in "Compute" of
[`report_numbers.md`](figures/data/report_numbers.md). The T4 kernels `dl3-t4-c` and `dl3-t4-d` are not counted: they
ran, but their outputs were not pulled.

## Deviations from the authors' code

The authors' SFT code is imported unchanged. Every difference is implemented in `src/dmask/` and specified in
[`docs/DESIGN.md`](docs/DESIGN.md); [`NOTES.md`](NOTES.md) logs every deviation from the plan.

1. **Noise generator.** The initial logit noise comes from one seeded CPU `torch.Generator`, layer by layer, not from
   the global GPU random state, so a run's starting logits can be regenerated exactly (the shared-start null does).
2. **Separate noise and data seeds.** The authors' single seed sets both; here `--noise_seed` sets the initial logits
   and `--data_seed` the data order, so each can be varied alone.
3. **In-process evaluation.** Each category is evaluated right after training by one engine for every arm, whose
   losses equal the authors' `eval_mmlu_pro` bit for bit (CPU tests, GPU smoke test). FFT is evaluated from a bf16
   copy of the trained weights, the values the authors' saved bf16 model holds.
4. **Ungated, byte-identical model files**, pinned by commit and verified against Meta's gated release.
5. **Pinned MMLU-Pro revision** `b189ec76` (the file published on 2026-01-19). In the older file (`95f42cf8`), 495
   options start with whitespace; where exactly one option of a question does (475 questions), it is the correct
   answer in 470; 119 of the 3,014 test questions are affected. The authors' code loads MMLU-Pro without a revision,
   so which file the paper used is unknown; on the older file the released masks score 18.88 instead of 19.55 (T4),
   closer to the paper's 18.62.
6. **Smaller changes:** mixed precision set in code (bf16, as their `accelerate launch --mixed_precision bf16`); no
   gradient accumulation (the paper uses one micro-batch per step); step masks kept only for `dt-n0d0`.

## Credits and citations

- **Deletion Tuning:** Jack Lu, Zhenbang Yang, Mike Lasby, Tejas Pote, Yani Ioannou, Mengye Ren. *The Surprising
  Effectiveness of Deleting Weights in LLM Post-Training.* NeurIPS 2026, [arXiv:2611.10866](https://arxiv.org/abs/2611.10866).
- **The authors' code:** [agentic-learning-ai-lab/deleting-weights](https://github.com/agentic-learning-ai-lab/deleting-weights),
  commit `94f0340ebb574f95bb41d844165253a6785e215e`, MIT License, (c) 2026 agentic learning ai lab. Its SFT part is
  vendored unchanged in [`third_party/deleting_weights/`](third_party/deleting_weights/) with its licence and
  `SHA256SUMS`; `src/dmask/train.py` adapts their `train_sft.py`.
- **Released masks:** [Jacklu0831/deletion-tuning-masks](https://huggingface.co/Jacklu0831/deletion-tuning-masks)
  (Hugging Face), revision `dfe80f9f`, folder `sft/llama-3.2-1b-instruct-mmlu-pro/`.
- **Llama 3.2 1B Instruct:** Meta, [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct),
  Llama 3.2 Community License. Model report: Grattafiori et al., *The Llama 3 Herd of Models*, arXiv:2407.21783, 2024.
- **MMLU-Pro:** TIGER-Lab, [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), MIT License,
  revision `b189ec76`. Wang et al., *MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding
  Benchmark*, NeurIPS 2024 Datasets and Benchmarks Track, arXiv:2406.01574.
- **Wanda:** Sun, Liu, Bair, Kolter. *A Simple and Effective Pruning Approach for Large Language Models.* ICLR 2024,
  arXiv:2306.11695.
- **PMI scoring:** Holtzman, West, Shwartz, Choi, Zettlemoyer. *Surface Form Competition: Why the Highest Probability
  Answer Isn't Always Right.* EMNLP 2021, arXiv:2104.08315.

**AI use.** The code, analyses and report drafts were written with Claude Code (Anthropic) under the team's direction;
the team reviewed all of it and is responsible for its content.
