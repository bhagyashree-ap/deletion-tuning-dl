# DL Project 3: plan (revised after two reviews; awaiting Tarun's OK)

Written Mon Dec 21, ~00:15 ET. Due Tue Dec 22, 11:59 pm ET: report PDF (one member uploads) and a public GitHub repo.
Team doc: Deletion Tuning (Lu et al., NeurIPS 2026, arXiv 2611.10866), SFT on MMLU-Pro, Llama 3.2 1B Instruct.
Title (team doc): "What Does a Learned Deletion Mask Learn?"

## Facts (checked on CPU, Dec 20-21)

- unsloth/Llama-3.2-1B-Instruct (ungated): model.safetensors SHA-256 equals Meta's gated file. Its tokenizer.json is a
  different file (17.2 MB vs 9.1 MB) and sets a pad token; token ids still to be checked against Meta's tokenizer.
- The paper's seed-0 split rebuilt: 3,014 test questions, per-category counts equal Table 9 (counts only; membership is
  confirmed by the authors' masks reproducing 18.62).
- Table 5 (Llama 1B, mean of 14 categories): base 10.37, FFT 16.97, DT 18.62. Chance on the split: 11.28 (base is below
  chance). The authors' code strips BOS in training and evaluation.
- Longest option on the seed-0 split (characters, random tie-break): 19.97 mean over categories (20.28 if ties go to
  the first option). Seeds 1/2: 18.65 / 18.28. The correct answer is strictly shorter than the longest option in 58.3%
  of test questions and the unique longest in 14.9%. Per category: biology 43, psychology 38 ... math 10.7.
- Initial hard mask (eta = 1/2048, noise N(0, 0.01^2), shift +-3 sigma): eta*Phi(3) + (1-eta)*Phi(-3) = 0.184% of gate
  weights (~493k), of which ~362k are noise-only. Final released masks: 0.75-0.98%.
- Released masks, how many of the 14 delete each weight: k=14: 127,669 (= the Wanda core, eta*N*Phi(3) = 130,895;
  spike over k=13: 24,120); k=1: 8.45M (28.6M expected if independent), k=2: 2.71M (1.59M), k=3: 1.29M (55k),
  k=4: 734k (1.3k). Union 5.47%. The origin of the shared tail (shared start vs shared signal) is open.
- SFT starts the mask sharpness at 100 (soft mask sigma(3) = 0.95 at init); GRPO starts at 1000 and its masks stay near
  the initial sparsity. Optimizer = AdamW with weight decay 0 (plain Adam). Every task in a run starts from the same
  initial logits.

## Research question

What does a deletion mask learn when Llama 3.2 1B is deletion-tuned on MMLU-Pro?
(a) Is the gain subject knowledge, or task-agnostic: format repair (no BOS), or a question-independent answer prior
    (e.g. long options)?
(b) Which deletions come from the Wanda prior, the starting noise, and the training signal?
(c) How does DT compare with FFT on the same data and steps?

## Protocol

- Split: the paper's seed 0 for every run (75% train / 25% test per category). All comparisons are paired on the same
  3,014 questions; the metric is the mean of 14 per-category accuracies, as in the paper.
- Hyperparameters: the paper's (400 steps, batch 4, lr 5e-4, eta 1/2048, prior 3 sigma, sharpness 100 -> 1000, lambda
  1e-5 decaying; FFT lr 3e-6, bf16 autocast). Final-step evaluation only. Nothing is tuned or selected on the test
  split, so there is no validation split; FFT is reported at both learning rates.
- Seeds: split fixed at 0; --noise_seed (initial logits, drawn on CPU by a seeded torch.Generator, so they can be
  regenerated offline) and --data_seed (data order) are separate.
- Evaluation: the authors' scorer (mean answer-token loss per option, batch 4, no position_ids), one implementation
  for every arm. Each evaluation stores per-option loss sums and counts with the question and with the null prompt "\n"
  (no question), so option-only and PMI scoring are computed offline. FFT is evaluated from a bf16 copy after the
  optimizer is freed.
- Statistics: question-level paired bootstrap (resampling within category), minimum detectable effects; mean and sd
  over seeds. No TOST.
- Pre-registration: predictions below are committed to the repo before any GPU result arrives.

## Runs, one global priority list (every chain walks it and skips what has DONE)

1. smoke (~15 min): offline loads; token-id spot check; bf16 active; each init variant's initial hard sparsity and mean
   soft mask; 20 DT and 20 FFT steps on the longest training batch (peak memory, s/step); mask save/load; record
   schema. Every later run needs it.
2. eval: base without BOS (paper protocol) and with BOS.
3. eval: the authors' 14 released masks, own category (reproduction: 18.62 +- 0.5), without and with BOS.
4. DT (noise 0, data 0). 5. FFT lr 3e-6 (data 0).  -> chain 1 ends here; export; Claude checks.
6. eval: 14x14 transfer matrix of the authors' masks; the k=14 core alone; the core removed; random deletions of the
   same per-layer count.
7. DT repeat (noise 0, data 0): GPU nondeterminism floor. 8. DT (noise 1, data 0). 9. DT sigma=0 (Wanda +-0.03).
10. DT question-shuffled (each training answer paired with a random other question of the same category).
11. FFT lr 1e-5 (data 0). 12. DT (noise 0, data 1). 13-14. FFT lr 3e-6 (data 1, 2).
15. DT random positions (sigma=0, Wanda's per-layer count). 16. DT keep-all (sigma=0, +0.03 everywhere).
17-18. DT sigma 0.005 and 0.02 (code's +-3 sigma shift: same initial sparsity, different distance to zero).
19. DT sharpness starting at 1000 (the paper's GRPO setting).
20. If room: FFT question-shuffled; DT (noise 2, data 2).
DT runs save hard masks at steps 100/200/300/400 (learning curves: evaluated for run 4 only) and log sparsity every
10 steps. Estimates (unmeasured): DT ~20-25 min, FFT ~25-30 min, full eval ~3-5 min; total ~9 A100-hours.

## Pre-registered predictions

- P1 reproduction: authors' masks 18.62 +- 0.5; our DT (noise 0, data 0) within +-1.5 of 18.62 (different noise draw
  and GPU).
- P2 format repair: if base with BOS closes >= 1/2 of DT's gain over base, most of the gain is format repair.
- P3 answer prior: question-shuffled DT recovering >= 2/3 of DT's gain -> the gain is mainly question-independent.
  Gain on the "strictly shorter than the longest" subset < 1/3 of the overall gain -> length shortcut. DT's gain gone
  under PMI scoring -> the gain is in the answer prior. Spearman over 14 categories: gain vs longest-option rate.
- P4 subject: transfer diagonal minus off-diagonal (paired bootstrap CI) ~ 0 -> task-agnostic; > 0 -> subject-specific.
- P5 noise (deletions outside the Wanda core): if noise-driven, overlap(same task, different noise) ~ overlap(different
  task, different noise) << overlap(different task, same noise); sigma=0 ends near the start (<= 0.2%); sigma 0.005 ends
  at several %, sigma 0.02 at ~0.3-0.4%; sharpness 1000 stays near the start. If signal-driven: same-task overlap high
  across noise; sigma=0 still ~0.8%; little dependence on sigma. The repeat run sets the floor.
- P6 prior: the k=14 core alone ~ base (+-1); report Wanda vs random positions.
- P7 DT vs FFT: the paper's 1.65-point gap; if FFT at lr 1e-5 closes it, the gap was an untuned FFT.

## Infrastructure (Claude cannot reach HPC; Tarun runs setup and submit)

- Code: a new GitHub repo (public from the start if Tarun agrees), built on the authors' MIT SFT code (vendored, cited,
  changes listed). CPU tests on a tiny random Llama: init variants' sparsity, mask round trip, our eval equal to the
  authors', shuffled mode, record schema.
- Environment: Project 2's overlay (/scratch/$USER/dl2/env), zstandard via pip --target, src + that folder on
  PYTHONPATH inside in_env, `accelerate launch --mixed_precision bf16`, PYTORCH_CUDA_ALLOC_CONF=expandable_segments.
- setup.sh (CPU node, HF_HUB_OFFLINE=0 for this step only): model, authors' masks, MMLU-Pro parquet at a pinned
  revision; offline checks (12,032 rows, Table 9 counts, pad fix, mask decode, bf16); test upload that creates the
  private Kaggle dataset dl3-hpc-results with the Project 2 key (KAGGLE_CONFIG_DIR); prints READY.
- submit.sh: --time from `sinfo` (4 h unless the partition allows 7 h); chain 1 (runs 1-5, ~2 h) -> export; chains 2-3
  (afterany) -> export each; the last export resubmits a chain (max 3) if runs remain undone and nothing is queued.
  Exports are incremental and include masks. Tested with Project 2's stand-in Slurm harness.
- Fallbacks: no A100 within ~2 h -> DT and eval on the L4 partition (one GPU type per comparison); FFT waits for an
  A100 or Tarun's Colab.

## Report (<= 8 pages) and repo

Figures: (1) reproduction and baselines (base +-BOS, longest option, chance, DT, FFT); (2) per-category gain vs
longest-option rate; (3) 14x14 transfer heatmap; (4) k-histogram of the released masks vs independence; (5) noise tests
(2x2 overlap, sparsity vs sigma with predictions); (6) sparsity and accuracy over steps. Table: trainable parameters,
memory, GPU-hours, accuracy per method. Failure cases with examples. Prior work: Piggyback, masking as an alternative to
fine-tuning, supermasks, edge-popup, Wanda, MaskLLM, MMLU-Pro, MCQ answering without the question, surface-form
competition / PMI (venues to verify). AI use and the authors' code acknowledged. Repo: README (setup, reproduce, compute
used), executed notebook (CPU, over exported results), results JSONs, summaries of masks (full masks for main runs if
size allows; authors' masks are downloaded, not committed).

## Timeline (ET)

- Mon 00:30 -> ~07:00, Claude: code, CPU tests, tokenizer check, scripts, pre-registration; push.
- Mon morning, Tarun (~20-30 min): VPN -> Open OnDemand CPU session (n2c48m24) -> git clone -> bash setup.sh (READY)
  -> bash submit.sh -> one `squeue -u $USER` after the next full hour.
- Mon: Claude pulls exports, writes CPU analyses, intro, prior work, method. Last GPU submission ~22:00.
- Tue: results frozen 10:00; draft + README + executed notebook to Tarun by ~16:00; upload by ~21:00; repo public,
  checked from a logged-out browser.

## Open decisions (Tarun)

1. Plan OK? 2. Repo public from the start (no token on HPC) or private until Tuesday? 3. Optional: a private Kaggle
notebook smoke test tonight on Kaggle's GPU (~30 min of Tarun's quota). 4. Contributions paragraph (later).
