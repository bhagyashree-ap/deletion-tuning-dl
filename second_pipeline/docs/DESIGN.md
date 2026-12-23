# Design specification (written before the code, revised before the A100 runs): what each part of the code must do

Project: DL course Project 3 (NYU, due Tue Dec 22 2026). Question: *what does a learned Deletion Tuning mask learn?*
We study Deletion Tuning (Lu et al., NeurIPS 2026, arXiv:2611.10866) in its SFT setting: Llama 3.2 1B Instruct,
MMLU-Pro, 14 categories, one gate_proj mask per category. The approved plan and pre-registered predictions are in
`docs/plan.md`. This file is the contract between the code parts; keep names, flags and file formats exactly as
written here. The A100 runs train on NYU HPC (1x A100 40GB), their T4 copies on Kaggle; development and tests run on
a CPU.

## 1. Layout

```
third_party/deleting_weights/   the authors' SFT code, vendored UNCHANGED (commit 94f0340, MIT). Never edit it.
src/dmask/                      our code (imports the vendored modules; PYTHONPATH = src:third_party/deleting_weights/src)
  __init__.py
  paths.py        defaults for every path (env vars), the 14 task names, constants
  data.py         MMLU-Pro loading from a local parquet, the authors' split, train sets (incl. shuffled questions),
                  eval samples for the four eval variants
  records.py      per-option eval records (save/load), accuracy exactly as the authors compute it, option-only/PMI
  evaluate.py     the ONE evaluation engine + the eval-only CLI (python -m dmask.evaluate)
  masks.py        mask I/O in the authors' format, mask transforms, mask statistics
  init.py         mask-logit initialisation variants (noise from a seeded CPU generator)
  train.py        DT and FFT training (adapted from the authors' train_sft.py) + in-process evaluation (CLI)
  smoke.py        the GPU smoke test (python -m dmask.smoke)
  fetch.py        online: download + verify + assemble model, MMLU-Pro parquet, authors' masks (python -m dmask.fetch)
  check_setup.py  offline CPU checks after fetch (python -m dmask.check_setup)
configs/pins.json               pinned repos/revisions/hashes used by fetch and check_setup
configs/token_ids.json          expected token ids for a few strings (Meta's tokenizer), used by check_setup and smoke
tests/                          pytest, CPU only (tiny random Llama + the real tokenizer + the real parquet)
scripts/hpc/                    NYU HPC (Slurm) scripts: lib.sh setup.sh submit.sh chain.sbatch run.sh runs.sh export.sh
                                export.sbatch status.sh get_code.sh README.md
scripts/pull_results.sh         off the cluster: download new exports from Kaggle and unpack them
docs/                           plan.md (protocol, predictions), DESIGN.md (this), model_files.md (fetch evidence)
```

## 2. Paths and environment

- `DL3_DATA` (env var; default `~/dl3_data`). Layout written by `dmask.fetch`:
  - `$DL3_DATA/model/`: a complete HF model directory byte-identical to `meta-llama/Llama-3.2-1B-Instruct`
    (config.json, generation_config.json, model.safetensors, tokenizer.json, tokenizer_config.json,
    special_tokens_map.json). Weights come from the ungated `unsloth/Llama-3.2-1B-Instruct` (same SHA-256 as Meta's
    `model.safetensors`: 1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f); the other files from a
    mirror whose git blob ids equal Meta's (see docs/model_files.md), or else the closest verified substitute.
  - `$DL3_DATA/mmlu_pro/test.parquet`: TIGER-Lab/MMLU-Pro test split (12,032 rows), pinned revision, sha256 checked.
    The copy used tonight has sha256 0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8.
  - `$DL3_DATA/authors_masks/<task_folder>/{config.json,model.safetensors}`: the authors' released SFT masks
    (HF `Jacklu0831/deletion-tuning-masks`, subfolder `sft/llama-3.2-1b-instruct-mmlu-pro/`), flattened.
- `task_folder(task) = task.replace(" ", "_")` (authors' rule; e.g. `computer_science`).
- Tasks = `sorted(set(category))` = biology, business, chemistry, computer science, economics, engineering, health,
  history, law, math, other, philosophy, physics, psychology. Task index = position in this list.
- Seed-0 split sizes (test = ceil(25%), train = rest), must match paper Table 9 (total 3,014 test / 9,018 train):
  biology 180/537, business 198/591, chemistry 283/849, computer science 103/307, economics 211/633,
  engineering 243/726, health 205/613, history 96/285, law 276/825, math 338/1013, other 231/693,
  philosophy 125/374, physics 325/974, psychology 200/598.
- On HPC, `DL3_DATA=$DL3_ROOT/data` (set by scripts/hpc/lib.sh). `train`, `evaluate` and `smoke` also accept
  `--model_path` and `--mmlu_parquet` overrides (`evaluate` and `smoke` also `--authors_masks`); `fetch` and
  `check_setup` take the data folder as `--dest` and `--data`.

## 3. Data (`dmask.data`)

- Load the parquet into the row structure the authors expect and reuse THEIR split code: build
  `sft_data.MMLUProSplits` after replacing `sft_data.load_dataset` with a function returning
  `{"test": datasets.Dataset.from_list(rows)}` (in memory, row order = parquet order). This must give exactly the
  authors' test list and train_pairs for `seed=split_seed` (always 0 in our runs).
- Tokenizer (`load_tokenizer(model_path)`): AutoTokenizer, `padding_side="left"`, `pad_token = eos_token` (the
  authors' rule). If the files carry a pad token (e.g. unsloth's), record it in the run config and override.
  Assert BOS is prepended by `tokenizer(text)` (the authors' `tokenize()` asserts and strips it).
- Train set for a task: the authors' `splits.train_set(task)` (same encoding, same length filter). With
  `shuffle_questions=True`: take the task's train_pairs that the authors' length filter keeps, pair each one's answer
  with the question of a different one of them (a random derangement of the kept pairs, from
  `random.Random(shuffle_seed)`), then encode with the authors' `encode_mmlu_pro` and do NOT filter again (a re-paired
  sample may exceed the limit; with shuffle_seed 0 none does, the longest has 575 tokens). Answers and their order are
  exactly the plain set's, so the DataLoader draws the same answers as in the plain run. DT's Wanda prior is
  calibrated on the plain train set.
- Eval samples, four variants, all derived from the authors' `splits.test` list (same order, same filtering):
  - `plain`: the authors' samples unchanged (`{question}\n{option}`, no BOS, loss on option tokens).
  - `null`: prompt = the delimiter only (`"\n"` token ids, `splits.delimiter_ids`), answer = the option's tokens
    (`tokenize(option)` as the authors do): measures the option's likelihood without the question.
  - `bos`: `plain` with the BOS id prepended (attention 1, label -100).
  - `bos_null`: `null` with the BOS id prepended.
  Each sample keeps task, test_idx, option text, correct_option, and gets `opt_idx` (position among the question's
  options, in data order).

## 4. Evaluation engine and records (`dmask.evaluate`, `dmask.records`)

- Exactly the authors' `eval_mmlu_pro` computation, but keeping every option's loss: per task, samples in data order
  `[d for d in samples if d["task"] == task]`, batches of 4 via `sft_data.collate_mmlu_pro_test`, NO position_ids,
  model call under `accelerator.autocast()`, loss = the authors' `evaluate_sft.answer_loss` (import it, do not copy).
  The model is a plain HF bf16 model prepared by an `Accelerator(mixed_precision="bf16")` (eval mode, no_grad).
  Set `torch.backends.cuda.matmul.allow_tf32 = False` during evaluation (the authors' eval script never enables it)
  and restore the previous value afterwards.
- Records (one npz per variant): columns `mask_task` (int16, -1 = no mask), `eval_task` (int16), `test_idx` (int32),
  `opt_idx` (int16), `correct` (bool: `option.strip().lower() == correct_option.strip().lower()`, the authors' rule),
  `loss` (float32: the mean answer-token CE exactly as returned), `n_tok` (int32: number of label tokens). Plus a
  JSON sidecar `<variant>.json` with the task list, variant, model/mask provenance.
- `records.accuracy(rec)`: per (mask_task, eval_task): for each question, the FIRST option with the strictly lowest
  loss in data order wins (the authors' `loss < best` rule); accuracy = % of questions whose chosen option is
  `correct`. Macro mean over the 14 eval tasks = the paper's metric. This must equal the authors' `eval_mmlu_pro`
  output exactly (test on a tiny model).
- Also provide (for later analysis) `records.option_only_accuracy` (choose by `null` loss) and
  `records.pmi_accuracy(plain, null)` (choose by `loss*n_tok - loss_null*n_tok_null`, i.e. log P(opt|q) - log P(opt)).
- Applying a mask for evaluation: one plain bf16 eval model loaded once; keep a copy of the original gate_proj
  weights; per evaluation restore them, then zero deleted weights with the authors' `apply_mask.apply_mask`.

### Eval-only CLI

```
python -m dmask.evaluate --out DIR --what base|masks
    [--mask_root PATH[=LABEL]]...        repeatable; folders <task_folder>/ in the authors' format
    [--pairs own|all]                    own: mask t on task t; all: every mask on every task (transfer matrix)
    [--transforms none,core_only,tail_only,half,random_count]   applied to each mask (default none)
    [--core_root PATH]                   masks whose intersection of deletions defines the core (default: mask_root)
    [--transform_seed 0]
    [--variants plain,null,bos,bos_null] (default plain,null)
    [--tasks all|comma list] [--limit_per_task N] (tests/smoke only)
    [--model_path P] [--mmlu_parquet P] [--authors_masks P] [--mixed_precision bf16]
```
Outputs: `DIR/eval/<label>[/<transform>]/<variant>.npz|.json`, `DIR/summary.json` (accuracy per task + macro mean per
label/transform/variant; for `--pairs all` the 14x14 matrix, rows = mask task, cols = eval task), `DIR/run.json`
(args, versions, GPU name, timings, peak memory). Mask transforms (per task mask, deletions D = ~keep):
`core_only`: delete only C (C = weights deleted by every mask under core_root); `tail_only`: delete D \ C;
`half`: delete a seeded random half of D; `random_count`: per layer, delete |D_layer| uniformly random weights.

## 5. Mask I/O and statistics (`dmask.masks`)

- Save/load in the authors' format only (`learnable_sparsity.sparse_linear.save_mask` / `apply_mask.load_mask`):
  dict `"<module>.weight"` -> bool KEEP mask (True keeps), shape [8192, 2048] per layer, 16 layers.
- Stats helpers: fraction deleted overall and per layer; pairwise overlap (Jaccard, overlap vs chance); k-histogram
  (how many masks delete each weight) with the independent (Poisson-binomial) expectation.

## 6. Initialisation variants (`dmask.init`)

Logit noise is drawn from ONE CPU `torch.Generator().manual_seed(noise_seed)`, layer by layer in `model.modules()`
order, `torch.randn(numel, generator=g) * noise_std`, then copied into each `diff_mask.gate` (never the CUDA RNG).
These initial logits are the same for every task of a run (the authors' design). Per task, after the Wanda
calibration on that task's train set (authors' `compute_wanda_scores`, `wanda_prior_deletions`, eta = init_sparsity
per layer):
| `--init` | logits before training | expected initial hard sparsity (G <= 0) |
|---|---|---|
| `paper` (default) | noise N(0, noise_std^2), then the authors' `apply_wanda_prior` (shift -/+ prior_strength * gate.std()) | eta*Phi(3) + (1-eta)*Phi(-3) = 0.184% |
| `wanda_nonoise` | -const_shift on the Wanda deletions, +const_shift elsewhere, no noise | exactly the Wanda count per layer (k-1 = 8,191 of 16,777,216 = 0.0488%) |
| `random_pos` | as wanda_nonoise but the deleted positions are uniformly random (same count per layer as the Wanda set; positions from a CPU generator seeded with noise_seed) | 0.0488% |
| `keep_all` | +const_shift everywhere, no noise | 0 |
`const_shift` defaults to 0.03 (= 3 x 0.01, the paper's noise-free +-0.03). `--noise_std` (default 0.01) only applies
to `paper` (0.005 and 0.02 are the dose-response runs; the shift scales with gate.std(), so the initial sparsity
stays 0.184%). Never call the authors' `apply_wanda_prior` with zero noise (its shift would be 0 and every logit 0,
deleting everything). Log, per task, the initial hard sparsity overall and per layer and the mean soft mask
`sigmoid(sharpness_start * gate)`; the run fails if the initial sparsity is outside the expected range.

## 7. Training (`python -m dmask.train`)

```
python -m dmask.train --out DIR --method dt|fft
    [--split_seed 0] [--data_seed 0] [--noise_seed 0]
    [--init paper|wanda_nonoise|random_pos|keep_all] [--noise_std 0.01] [--const_shift 0.03]
    [--prior_strength 3.0] [--init_sparsity 0.00048828125]
    [--sharpness_start 100] [--sharpness_end 1000] [--weight_reg 1e-5]
    [--lr L (default 5e-4 for dt, 3e-6 for fft)] [--train_steps 400] [--batch_size 4]
    [--weight_decay 0.0] [--max_grad_norm 1.0]
    [--shuffle_questions] [--shuffle_seed 0]
    [--save_mask_steps 100,200,300] [--eval_variants plain,null]
    [--tasks all|comma list] [--limit_train N] [--limit_eval_per_task N] (tests/smoke only)
    [--model_path P] [--mmlu_parquet P] [--mixed_precision bf16]
```
Must reproduce the authors' `train_sft.py` (read it) except for these documented changes:
1. `Accelerator(mixed_precision=args.mixed_precision)` set in code (default bf16; equivalent to their
   `accelerate launch --mixed_precision bf16`); on CUDA assert `accelerator.mixed_precision == "bf16"`.
   `torch.backends.cuda.matmul.allow_tf32 = True` during training, as theirs.
2. Model loading as theirs (bf16, low_cpu_mem_usage, gradient checkpointing use_reentrant=False, prepare, freeze).
   DT: `convert_to_sparse_model`, `set_weight_norm(enabled=weight_reg > 0)`, then our init noise (section 6).
   FFT: `model.float()` (fp32 master weights under bf16 autocast). Initial state cloned to CPU once; every task
   restores it and resets `current_step` (as theirs).
3. Data order: global `set_seed(data_seed)`, and each task's train DataLoader (shuffle=True, drop_last=True,
   batch_size=min(batch_size, len), num_workers as theirs) gets `generator=torch.Generator().manual_seed(
   1000 * data_seed + task_index)`, so the data order depends only on (data_seed, task) and never on the noise.
4. Init variants per section 6 (DT only). Before training each task save `masks_wanda/<task_folder>/` (KEEP = not in
   the Wanda deletion set) and `masks_init/<task_folder>/` (KEEP = initial logit > 0).
5. The training step is theirs verbatim (position_ids from the attention mask, CE + decaying regulariser for DT, clip
   1.0, AdamW constant lr, `step_all_sparse_modules`). Every 10 optimizer steps append to `history.jsonl`:
   task, step, ce loss, sharpness, hard sparsity overall (DT). At each step in `--save_mask_steps` save
   `masks_step<N>/<task_folder>/` from `gate > 0` WITHOUT changing the module's train/eval mode.
6. After a task: DT saves `masks/<task_folder>/` (final hard mask, their extract/save functions); FFT saves no
   weights. Then evaluate in-process with the ONE engine (section 4) on that task's test questions, for each
   `--eval_variants`: DT = base weights + final hard mask; FFT = a bf16 copy of the trained weights loaded into the
   eval model AFTER the optimizer of that task has been freed (the authors evaluate the saved bf16 model; identical
   values). Records go to `eval/<variant>.npz` (all tasks appended; written after every task so a cut run keeps them).
7. `run.json` (rewritten after every task): args, versions (python, torch, transformers, accelerate, datasets,
   numpy), `DL3_CODE_COMMIT` env var if set, GPU name, per task: train seconds, eval seconds, peak GPU memory, initial
   and final sparsity (DT), accuracy per variant; macro mean per variant once all tasks are done; `"complete": true`
   at the end. Also print one line per task: task, sparsity, accuracy per variant, seconds.
8. `--limit_train N` / `--limit_eval_per_task N` / `--tasks` exist for tests and the smoke test only.

## 8. Smoke test (`python -m dmask.smoke --out DIR`), first GPU job, ~15 min; exit code != 0 on any failure

Writes `DIR/smoke.json` with every measurement and check, in this order:
1. Versions, GPU name, bf16 support; `Accelerator(mixed_precision="bf16").mixed_precision == "bf16"`.
2. Offline loads: tokenizer (BOS prepended, pad fixed to eos, eos id), model, parquet (12,032 rows, Table 9 split
   counts), the 14 authors' masks (decode, shapes, deleted fraction 0.70-1.00%).
3. Token ids of the strings in `configs/token_ids.json` equal the expected ids.
4. For each init variant (paper, wanda_nonoise, random_pos, keep_all, paper with noise_std 0.005 and 0.02): initial
   hard sparsity and mean soft mask on one task (Wanda calibration on 64 training samples), within the section-6
   expectations.
5. DT: 20 optimizer steps on the 4 longest training samples of the longest task (biggest padded batch): seconds per
   step, peak memory. FFT: the same, from a fresh model. Free everything in between.
6. Mask save/load round trip; eval engine on 2 questions per task for each of the 4 variants (schema check);
   `records.accuracy` equals a direct recomputation.
7. `"ok": true` only if everything passed.

## 9. HPC (Slurm) scripts (`scripts/hpc/`)

Adapted from the team's earlier HPC scripts: same structure and safety habits, with `DL3_*` names and root
`/scratch/$USER/dl3`. Facts: Open OnDemand at ood.burst.hpc.nyu.edu, Slurm account `cs_gy_6923-2026fa`, GPU partition
`c12m85-a100-1` (1x A100 40GB, 12 vCPUs), CPU partition `n2c48m24`. The environment of the team's earlier project
(Project 2) is reused read-only: overlay `/scratch/$USER/dl2/env/overlay.ext3` with image from
`/scratch/$USER/dl2/env/image.txt` (Python 3.12, torch 2.7.1 cu126, transformers 4.52.4, accelerate 1.7.0,
datasets 3.6.0; no zstandard). Kaggle key: `/scratch/$USER/dl2/secrets/kaggle.json`; kaggle CLI from PATH,
`~/.local/bin`, `$DL3_ROOT/kaggle-venv` or `/scratch/$USER/dl2/kaggle-venv`.
- `lib.sh`: settings + `in_env <dir> <cmd>` (container, overlay :ro, `source /ext3/env.sh` THEN export
  `PYTHONPATH=<code>/src:<code>/third_party/deleting_weights/src:$DL3_ROOT/pylib`, `HF_HOME`, `HF_HUB_OFFLINE=1`,
  `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `DL3_DATA`, `DL3_CODE_COMMIT`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TOKENIZERS_PARALLELISM=false`) and `in_env_online` (same but
  online, for setup only).
- `setup.sh` (CPU node, from the code checkout, ~10 min): checks overlay/image exist; installs `zstandard==0.25.0`
  with `pip install --target $DL3_ROOT/pylib` inside the container; `python -m dmask.fetch` (online);
  `python -m dmask.check_setup` (offline); a Kaggle test upload that creates the private dataset
  `tarun802/dl3-hpc-results` (or adds a version) with a small README; prints `READY` as its last line only if all
  passed.
- `runs.sh`: the global priority list (below) as `RUNS=(...)` and `spec <name>` setting MODE, ARGS, NEEDS, BUDGET.
- `chain.sbatch`: like the earlier project's: walks the names it is given in order; skips DONE, unmet NEEDS, and runs
  whose BUDGET does not fit the time left (left to the next chain); moves an unfinished attempt aside
  (`<run>.partial-<time>`); a run with 2 failed attempts (`DL3_MAX_FAILS`) made with the chain's own code commit
  (command.txt's `code=`; an attempt without command.txt counts as this code) is not tried again, so new code gets
  fresh attempts and the same code never more than 2; a failed run does not stop the chain.
- `run.sh <name> <code> <mode> [args]`: smoke -> `python -u -m dmask.smoke --out <run dir>`; train ->
  `python -u -m dmask.train --out <run dir> <args>`; eval -> `python -u -m dmask.evaluate --out <run dir> <args>`.
  Writes gpu.txt, command.txt (code commit, mode, args, seconds), DONE on success (exit 0).
- `submit.sh` (from the code checkout): hours from `sinfo -h -p c12m85-a100-1 -o %l` (4 h unless the partition shows
  >= 7:00:00; never more than it shows; DL3_HOURS overrides); refuses if dl3 jobs are queued (unless --auto);
  submits chain 1 = the first block (smoke .. fft-lr3e-6-d0, the same `--time` as chains 2 and 3, so that FFT fits),
  an export after it (`dl3-export`, the early export), chain 2 (afterany chain 1, all remaining runs), an export after
  chain 2 (`dl3-export2`), chain 3 (afterany chain 2, all remaining runs), and a final export after chain 3 and every
  export (`dl3-final`) that is also the watchdog: if runs remain without DONE (and not failed twice with this code),
  no dl3 job is queued or running, fewer than 3 automatic resubmissions happened (counter file) and it is before the
  cutoff (`DL3_CUTOFF_UTC`, default 2026-12-22T10:00:00Z = Tue 5 am ET), it runs `submit.sh --auto` again.
  `--dry-run` prints everything and submits nothing. Jobs named `dl3-*`.
- `export.sh`: packs every run with DONE that was not exported before (list in `$DL3_ROOT/exported.txt`; also the
  smoke run, and logs + sacct) into ONE archive `$DL3_ROOT/outbox/upload/export-<UTC stamp>.tar.gz.part` (the
  `.part` suffix stops Kaggle from unpacking it), including masks (*.safetensors + config.json), *.npz, *.json,
  *.jsonl, *.txt, *.log, DONE; writes MANIFEST-<stamp>.txt (md5 of every file inside); uploads the whole upload
  folder (all archives so far) as a new version of the private dataset; checks Kaggle's "is being created" message.
- `export.sbatch`: CPU follow-up job running export.sh (and the watchdog when given `--watchdog`).
- `status.sh`: squeue for dl3 jobs + each run's state (DONE / running / partial attempts / not started).
- `get_code.sh <ref>`: checkout per commit at `$DL3_ROOT/code/<sha>`; fetches without a password first (public
  repo); if that fails and it runs in a terminal, once more with git asking for a username and a password (private
  repo: the GitHub username and a personal access token). Prints only the path on stdout.
- `README.md`: the steps for the person who runs the jobs (VPN, Open OnDemand CPU session, clone, setup, submit, one
  squeue after the next full hour; how to check; what to report back).
- `scripts/pull_results.sh` (off the cluster): lists the dataset's files with the kaggle CLI
  (`KAGGLE_USERNAME`/`KAGGLE_KEY`, or placeholders where a proxy adds the real key), downloads only archives not pulled
  before (by file name), checks the MANIFEST md5s, unpacks into `$DL3_RESULTS/runs/` (default `~/dl3_results`).

### The run list (priority order; every chain walks it and skips what is done)

| name | mode | needs | budget (min) | args |
|---|---|---|---|---|
| smoke | smoke | - | 30 | |
| e-base | eval | smoke | 35 | --what base --variants plain,null,bos,bos_null |
| e-authors | eval | smoke | 35 | --what masks --mask_root $DL3_DATA/authors_masks=authors --pairs own --variants plain,null,bos,bos_null |
| dt-n0d0 | train | smoke | 60 | --method dt --noise_seed 0 --data_seed 0 --save_mask_steps 100,200,300 --eval_variants plain,null,bos,bos_null |
| fft-lr3e-6-d0 | train | smoke | 80 | --method fft --lr 3e-6 --data_seed 0 --eval_variants plain,null,bos,bos_null |
| dt-shufq | train | smoke | 50 | --method dt --shuffle_questions --save_mask_steps '' |
| dt-n1d0 | train | smoke | 50 | --method dt --noise_seed 1 --data_seed 0 --save_mask_steps '' |
| e-authors-parts | eval | smoke | 60 | --what masks --mask_root $DL3_DATA/authors_masks=authors --pairs own --transforms core_only,tail_only,half,random_count --variants plain |
| e-authors-transfer | eval | smoke | 120 | --what masks --mask_root $DL3_DATA/authors_masks=authors --pairs all --variants plain |
| fft-lr1e-5-d0 | train | smoke | 70 | --method fft --lr 1e-5 --data_seed 0 |
| dt-n0d0-rep | train | smoke | 50 | --method dt --noise_seed 0 --data_seed 0 --save_mask_steps '' |
| e-dt-steps | eval | dt-n0d0 | 45 | --what masks --mask_root $DL3_RUNS/dt-n0d0/masks_step100=step100 --mask_root $DL3_RUNS/dt-n0d0/masks_step200=step200 --mask_root $DL3_RUNS/dt-n0d0/masks_step300=step300 --pairs own --variants plain |
| dt-n0d1 | train | smoke | 50 | --method dt --noise_seed 0 --data_seed 1 --save_mask_steps '' |
| fft-lr3e-6-d1 | train | smoke | 70 | --method fft --lr 3e-6 --data_seed 1 |
| fft-lr3e-6-d2 | train | smoke | 70 | --method fft --lr 3e-6 --data_seed 2 |
| fft-shufq | train | smoke | 70 | --method fft --lr 3e-6 --shuffle_questions |
| dt-n2d2 | train | smoke | 50 | --method dt --noise_seed 2 --data_seed 2 --save_mask_steps '' |
| dt-nonoise | train | smoke | 50 | --method dt --init wanda_nonoise --save_mask_steps '' |
| dt-randpos | train | smoke | 50 | --method dt --init random_pos --save_mask_steps '' |
| dt-sigma0.005 | train | smoke | 50 | --method dt --noise_std 0.005 --save_mask_steps '' |
| dt-sigma0.02 | train | smoke | 50 | --method dt --noise_std 0.02 --save_mask_steps '' |
| dt-keepall | train | smoke | 50 | --method dt --init keep_all --save_mask_steps '' |
| dt-sharp1000 | train | smoke | 50 | --method dt --sharpness_start 1000 --sharpness_end 1000 --save_mask_steps '' |

Chain 1 = smoke, e-base, e-authors, dt-n0d0, fft-lr3e-6-d0. Defaults not listed: split_seed 0, init paper,
noise_std 0.01, eval_variants plain,null, save_mask_steps 100,200,300. Only dt-n0d0 keeps the step masks (e-dt-steps
and the learning curves read them); every other DT run passes `--save_mask_steps ''` (none; the empty string reaches
argparse as an argument of its own). The last six DT runs (initialisation variants) also run on Kaggle's T4s in
parallel, so they come last here. Budgets are guesses until the smoke measures speed.

## 10. Tests (`tests/`, pytest, CPU, < 10 min total)

A tiny random Llama (e.g. hidden 64, intermediate 256, 2 layers, 4 heads, 2 kv heads, the real 128,256 vocab, the
real tokenizer) saved to a temp dir. Must cover: our split == the authors' MMLUProSplits on the real parquet (test
list and train pairs) and Table 9 counts; eval variants' token layout; our records accuracy == the authors'
`eval_mmlu_pro` on the tiny model; first-min tie rule and duplicate-option rule; noise reproducibility and independence
from the global RNG; data order depends only on (data_seed, task); derangement properties; each init variant's
initial sparsity (use a larger eta on the tiny model) and that the authors' prior is never applied with zero noise;
mask save/load round trip and the four transforms (exact counts per layer); a 3-step DT run and a 3-step FFT run end to
end on CPU (`--mixed_precision no`), producing masks, records, run.json; FFT in-process eval == eval of the saved and
reloaded bf16 model; intermediate masks saved without changing train mode; eval CLI `--pairs all` shape.
Local data for tests: `$DL3_DATA` (default `~/dl3_data`; parquet; tokenizer files under model/ once fetched; until
then the unsloth tokenizer files may be used, with the pad override).

## 11. Process

- Development and the tests ran on a CPU; the GPU jobs ran on NYU HPC (A100) and Kaggle (T4). Nothing was started,
  uploaded or submitted without the team's approval.
- `third_party/` is never modified; module docstrings cite the authors' code where it is adapted.
- The code is kept simple and readable, with docstrings on every public function.
- The CPU environment: torch 2.7.1+cpu, transformers 4.52.4, accelerate 1.7.0, datasets 3.6.0, numpy 2.5.5,
  zstandard 0.25.0 and pytest (all versions in README.md, Setup).
