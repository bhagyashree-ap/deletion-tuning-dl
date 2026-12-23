# Experiment log

Plan, protocol and pre-registered predictions (P1-P7): [`docs/plan.md`](docs/plan.md), committed before any GPU
result. Every run, its outcome and every deviation from the plan is logged here, failures included.

## Runs

| run | what | status | result |
|---|---|---|---|
| kaggle `dl3-gpu-smoke` (T4, code 6f0cb04) | smoke; e-base, e-authors (4 variants); both on the old parquet (plain); DT math | done Dec 21 | see the entry below |
| kaggle `dl3-t4-a` (T4, 5fb938c) | dt-n0d0-t4, dt-sigma0.005-t4 | done Dec 21 20:45Z (4.8 h) | see the T4 entry below |
| kaggle `dl3-t4-b` (T4, 5fb938c) | dt-sigma0.02-t4, dt-nonoise-t4 | done Dec 21 20:22Z (4.4 h) | see the T4 entry below |
| kaggle `dl3-t4-c` (T4, 5fb938c) | dt-randpos-t4, dt-keepall-t4 | complete by Dec 22 01:10Z | output not downloaded (Kaggle HTTP 429); not used |
| kaggle `dl3-t4-d` (T4, 5fb938c) | dt-sharp1000-t4, dt-n0d0-rep-t4 | complete by Dec 22 02:48Z | output not downloaded (Kaggle HTTP 429); not used |
| HPC chain 1 (A100, 1c652fc, job 86385) | smoke, e-base, e-authors, dt-n0d0, fft-lr3e-6-d0 | done Dec 21 16:35-18:03Z | see the entry below |
| HPC chain 2 (A100, job 86387, 7 h limit) | the rest of runs.sh in order | done Dec 21 18:04Z-Dec 22 00:20Z: 16 runs | export 2 (00:21Z), entry below |
| HPC chain 3 (A100, job 86389) | dt-keepall, dt-sharp1000 | done Dec 22 00:21Z-01:07Z | export 3 by dl3-final (job 86390), entry below |

## 2026-12-22: final checks and fixes before submission

Final verification (workflow wf_7d5b63d1-365: report and README numbers against report_numbers and the records, a
grader's read of the deliverables, the notebook rebuilt from all 33 runs and checked by a second reader), then fixes
on disjoint files, each followed by an independent check (workflow wf_d1371aa0-ae4). No result changed.
- Errors fixed: the compute sentence now gives 8.05 A100 and 24.47 T4 GPU-hours, as report_numbers (a draft had
  rounded to 8.1); sigma 0.005's final sparsity (4.19%) is far above the signal-driven 0.75-0.99%, not below it;
  the executed notebook is regenerated and re-executed from the final generator.
- Wording made exact: masks of one category from two noise draws share about 7% of their deletions outside the Wanda
  sets (mean Jaccard 0.036; "under 4%" had read the Jaccard index as a share); the released masks' own-category
  advantage is a mean over the 14 categories, 5.0 points without the 92 repeated questions (7.0 with them); Table 1's
  daggers mark only runs with a T4 copy; the longest-option comparison uses pooled rates on both sides (33.2% of the
  fixes, 34.1% of all questions).
- Figure 2 adds dt-n0d0's learning curve beside the k-histogram (F6b, `F6_learning_curve`: macro accuracy 10.32 at
  step 0, then 14.66, 17.47, 19.04 and 19.15 at steps 100-400); the report stays at 8 pages.
- Portable defaults: `DL3_DATA` and `DL3_RESULTS` default to `~/dl3_data` and `~/dl3_results` everywhere, `PYTHON`
  and `KAGGLE` to `python3` and `kaggle` on the PATH; outputs name the two roots as `$DL3_RESULTS/...` and
  `$DL3_DATA/...` (`analysis.portable_path`; 8 provenance lines changed in figures/data, no number).
- README: a quick start for graders and a map from the report's tables and figures to files; installs from
  requirements.txt. Tests: 349 (a unit test for the path helpers added).
- Last independent check (workflow wf_3e7e6ed2-bf2: a fresh clone and Python 3.12 venv following the quick start
  for graders, every number in the PDF, the notebook against its outputs and the report), each finding verified by
  a second reader. No number was wrong. Fixed: the notebook said the report discusses causes and shows a second
  failure case that the final report no longer has; it quoted the shared-start null as ratios of means (21.4, 22.3)
  where the report uses means of the per-pair ratios (21.6, 22.5), and now gives both; Fig. 2 (right) is cited for
  the gain only, which is all it shows; the README gives the test counts after the quick start's 13 MB download (291
  pass, 58 skip) and how to restore the notebook after a re-run; the setup cell no longer calls the code uncommitted
  because the run rewrote the notebook file itself.
- Cross-reference sweep (workflow wf_9b9aa896-640: four finders for references whose target is missing or says
  something else, in the notebook, the docs, the code's comments and the report; each finding verified by a second
  reader): 15 confirmed, none changing a number. Fixed: the method section listed an overlap of our masks with the
  released ones that the cut to 8 pages had removed (now "the comparisons with the released masks") and said we
  import the authors' training step (we reuse it: a verbatim copy, tested equal); the notebook on what results/runs
  holds (logs only for the A100 runs) and on PYTHONPATH; DESIGN.md and paths.py on which CLIs take which path options;
  docs/analysis.md's list of the runs in exports 2 and 3; figures.py and its tests on which figures the report prints
  and at what width (F2 and F3's strip print at 0.49 of the text width, drawn at 0.48); submit.sh's note on
  DL3_CUTOFF_UTC; README on which pins carry a git blob id; comments in the report's sources.
- Open for the team: names and contributions in the report, access to the repository for the course staff, the
  upload; optionally the mask folders (about 1.4 GB, needed to rerun the mask forensics) and a licence.

## 2026-12-22: HPC export 3 (dt-keepall, dt-sharp1000); final numbers, figures and report

Export `export-20261222T010756Z` (written by dl3-final, job 86390, 01:07-01:17Z): dt-keepall and dt-sharp1000. Kaggle
answered HTTP 429 on every call from about 01:10Z; a retry every 15 min pulled it on the fourth try (02:38Z), checked
and unpacked; merged into the local results folder ($DL3_RESULTS; 33 runs). The T4 kernels dl3-t4-c and dl3-t4-d
finished, but their outputs could not be downloaded (429); they are not part of the results.

Results (A100, report_numbers; minus dt-n0d0, paired bootstrap, 10,000 resamples):
- dt-sharp1000 (sharpness 1000 from the start): 15.46 [14.09, 16.82], -3.69 [-4.82, -2.61]; final sparsity 0.496%
  (0.447-0.598 over categories) from 0.184%, 77.7% of the initial deletions kept, Jaccard 0.285 with dt-n0d0 outside
  the Wanda sets (same noise draw); 48 of 92 repeats right. P5 (pre-registered reading: noise-driven -> stays near the
  start, 0.138-0.230%): outside that range. The sharp mask still moves and ends at half dt-n0d0's sparsity (13.3M new
  deletions over the 14 categories against dt-n0d0's 31.2M).
- dt-keepall (sigma 0, +0.03 everywhere: nothing deleted at the start): 14.69 [13.36, 16.05], -4.46 [-5.68, -3.24];
  final sparsity 0.103% (0.055-0.234), Jaccard 0.018 with dt-n0d0; 28 of 92 repeats right. dt-nonoise (sigma 0 from
  the Wanda prior) minus dt-keepall: +0.06 [-0.34, +0.48]: the prior's starting deletions add nothing (with P6's core
  result, +0.28 [+0.03, +0.58] over the base).

Analysis and outputs:
- R1-R7 (seeds, DT minus FFT per data seed, other masks against the base, shuffled runs under other scorings, repeats
  for every run, seed rows in the variants table) and fixes F1-F4 in analysis/review.py and report_numbers, with
  tests; verified independently (workflow wf_dd1410b1-c41: PASS, 242 entries equal to 1e-14; the only difference from
  the expected values was a rounding artefact: the repeats part of the decomposition is 2.06, 9.143 = 2.056 + 2.099 +
  4.988).
- figures/make_figures.sh re-run with all 33 runs (03:30Z, 34 min, N_BOOT 10,000); F3 (own mask minus the other 13)
  is now in the report. Compute in all: 8.05 A100 GPU-hours (DT 4.42, FFT 2.32, evaluations 1.31) and 24.47 T4
  GPU-hours (model loading excluded).
- Report: every pending result filled (tables, the P5/P6 paragraphs, the discussion); still 8 pages. Open for Tarun:
  team names and NetIDs, the contributions line, the repository's visibility.
- Lint settings added (ruff.toml: E, F, W, B, 120 characters; B905 not enforced); `ruff check .` passes.

## 2026-12-22: HPC export 2 (16 A100 runs) and the review of the 8-page draft

Export `export-20261222T002124Z` (job 86388, code 1c652fc; Kaggle answered HTTP 429 for 15 min, then the pull
checked and unpacked it): dt-n0d0-rep, dt-n0d1, dt-n1d0, dt-n2d2, dt-nonoise, dt-randpos, dt-shufq, dt-sigma0.005,
dt-sigma0.02, e-authors-parts, e-authors-transfer, e-dt-steps, fft-lr1e-5-d0, fft-lr3e-6-d1, fft-lr3e-6-d2,
fft-shufq. Staged in a separate folder until the analysis workflow running on the results folder had finished.

First read, from each run's log (macro accuracy, plain scoring; intervals in report_numbers):
- DT is stable across seeds: 19.15 (n0d0), 19.16 (n1d0), 19.11 (n0d1), 19.09 (n2d2); exact repeat 19.10.
- FFT at lr 3e-6: 19.21 (d0), 18.99 (d1), 18.91 (d2): DT minus FFT per matched data seed -0.07 [-1.27, +1.11] (d0), +0.12 [-1.08, +1.33] (n0d1 - d1), +0.17 [-1.02, +1.36] (n2d2 - d2); FFT lr 1e-5: 17.04, -2.17 [-3.50, -0.86] from 3e-6.
- FFT at lr 1e-5: 17.04, close to the paper's FFT (16.97): the higher learning rate widens the gap (P7).
- Question-shuffled: dt-shufq 13.55 (option-only 13.30), 37% of dt-n0d0's gain over base (P3 bar: 2/3);
  fft-shufq 14.64 (option-only 14.02), 49% of FFT's gain.
- A100 initialisation variants: sigma 0.005 18.22, sigma 0.02 14.19, no noise 14.75, random positions 14.71 (T4:
  17.88, 14.49, 14.52).

Review of the 8-page draft of Dec 21 23:21Z (three independent readers: grader, skeptic, editor; workflow
wf_8038447a-79d; the reviews themselves are not in the repository). Main corrections made in the report text:
- Pre-registration: P5's numeric readings preceded its results; those of P3's PMI clause and P7's gap came after
  the results they judge (analysis/plan.py READINGS_AFTER_RESULTS, commit faaa7ac); P4's and P7's lr-1e-5 readings
  came before those runs' results. The intro no longer says that all thresholds came before any GPU result.
- "The noise picks the deletions" became "the noise decides which weights can be deleted; training picks among
  them": training deletes about 5% of the weights at -3 <= z < -1 and restores 27% of the initial deletions.
- "DT, FFT and the released masks behave alike under every diagnostic" was false: FFT recalls 98.9% of the 92
  repeated questions against 89.1% (10 vs 1 discordant, McNemar p = 0.012) and keeps its accuracy with BOS while
  the masks lose about a point.
- PMI and the repeats overlap: about 4 points survive both (summed PMI without the repeats +3.94 to +4.32).
- Intervals hold each trained model fixed; the abstract says "one run each" until the seed runs are in.
- Spearman: only DT's p is below 0.05 (0.048); the text says the gain does not rise with the rule's accuracy.
- The base model is at chance (minus chance -1.03 [-2.14, +0.11]), not below it.
- Failure cases: the 7-hp motor question was misreported (only the released masks chose 95%; DT and FFT chose 80%).
- Clarity: definitions (sharpness, sigma, z, k-histogram, tail, x chance) given once in the method; subsections in
  the order (c), (a), (b); controlled investigations I1-I4 and plan deviations stated; a "Lessons" paragraph.
- New numbers (BOS effect per model, McNemar, Spearman without repeats, base minus chance, PMI without repeats,
  failure overlaps, ours vs released sparsity, Wanda-set shares, null misfit at k = 9-13, categories outside the P5
  bands) go into report_numbers (analysis/review.py) and are verified independently before the report quotes them.

Export 2, further readings (scratch computations on the combined tree, 10,000 resamples; to be printed by
report_numbers before the report quotes them without \checknum):
- P3 shuffled training: DT keeps 0.37 [0.23, 0.50] of its gain (without repeats 0.25), FFT 0.49 [0.36, 0.62]: the
  2/3 bar fails. The shuffled models score almost as well without the question (DT 13.55 plain, 13.30 option-only)
  and fall below the base under summed PMI (DT -2.13 [-3.61, -0.64], FFT -1.48 [-2.95, -0.03]): they learn which
  texts are answers, not how a question selects one. Shuffled option-only minus base option-only: DT +2.84
  [+1.76, +3.93], FFT +3.56.
- P4 transfer: own mask minus the other 13 on each category +7.01 [+5.77, +8.28] (without repeats +4.99 [+3.79,
  +6.21]); CI above 0 in 12 of 14 categories (10 without repeats), below 0 in none. The other masks gain +2.13 over
  the base (without repeats +2.10). Decomposition of the released masks' 9.14: about 2.05 from the repeats, 2.10
  from any category's mask, 4.99 specific to the category.
- P6 parts: core only +0.28 [+0.03, +0.58] over base (P6 holds); tail only 19.50, +0.04 [-0.29, +0.38] vs the
  full released masks; a random half keeps +3.73 [+2.57, +4.89]; random positions with each
  mask's per-layer counts -0.02 [-0.50, +0.47] vs base; sigma = 0 with Wanda vs random positions +0.04 [-0.42, +0.48].
- P5 overlap cells (A100, outside Wanda, mean Jaccard, x chance): same category other noise 0.0363 (7.5x); other
  category same noise 0.1142 (22.5x); other category other noise 0.0052 (1.1x); exact repeat 0.9922 (109x); same
  category other data order 0.3890 (60.6x, exploratory). Neither pure reading holds.
- Seeds: DT n1d0 +0.01 [-0.70, +0.70], n0d1 -0.03 [-0.91, +0.85], n2d2 -0.06 [-0.99, +0.86] vs dt-n0d0;
  DT sd 0.03 over four runs, FFT sd 0.16 over three.
- Correct on the 92 repeated questions (health/law): base 10, released 82, dt-n0d0 82 (seeds 80-84), FFT 91 (seeds
  90-91), FFT lr 1e-5 90; dt-shufq 60, fft-shufq 75; by noise scale sigma = 0 27, random positions 27, sigma 0.02
  39, sigma 0.01 82, sigma 0.005 91: recall grows with the mask's sparsity. Option-only: base 4, dt-n0d0 17,
  dt-shufq 43, fft-shufq 66.
- Steps (e-dt-steps): gain +4.34, +7.15, +8.72 at steps 100-300 (+8.83 at 400); sparsity 0.55, 0.86, 0.94, 0.96%.
- Final HPC export export-20261222T010756Z (dt-keepall, dt-sharp1000; job 86390 after chain 3, 86389) appeared on
  Kaggle at 01:07Z; the pull waits out HTTP 429s. T4 kernel dl3-t4-c finished (01:10Z); dl3-t4-d still running.

## 2026-12-21: T4 initialisation variants a/b; exploratory analyses added after the first results

Kaggle kernels `dl3-t4-a` and `dl3-t4-b` (code 5fb938c, two T4s each, one run per GPU, `--save_mask_steps ''`):
all four runs finished all 14 categories (rc=0). Accuracy (plain; macro over 14 categories), option-only, final
sparsity (mean over categories), from `figures/data/report_numbers.md` (T4 base model 10.34):

| run | noise std | accuracy | option-only | final sparsity | P5 (pre-registered) |
|---|---|---|---|---|---|
| dt-n0d0-t4 | 0.01 (paper) | 19.32 | 11.96 | 0.964% | in the released masks' range |
| dt-sigma0.005-t4 | 0.005 | 17.88 | 13.83 | 4.185% | noise-driven (>= 2%) |
| dt-sigma0.02-t4 | 0.02 | 14.49 | 11.25 | 0.397% | noise-driven (0.3-0.4%) |
| dt-nonoise-t4 | 0 (Wanda +-0.03) | 14.52 | 11.72 | 0.152% | noise-driven (<= 0.2%) |

- P1 on the T4: dt-n0d0-t4 19.32, within +-1.5 of 18.62. A100 vs T4 final masks of dt-n0d0: mean Jaccard 0.922.
- P5's sparsity predictions: all three variants land in the noise-driven ranges, none in the signal-driven range
  (0.75-0.99%). Accuracy peaks at the paper's noise scale; without noise DT keeps less than half its gain.
- Exploratory analyses added after the first results (labelled exploratory in `report_numbers`; docs/analysis.md):
  - Per-token PMI (mean instead of summed log-likelihoods): base 11.75 vs 15.09 summed (A100); summed PMI makes the
    base pick a longest option for 40.4% of questions (per token 25.9%, random 30.0%), so its lift is partly the
    length rule. Gains under per-token PMI: released +5.08, DT +5.58, FFT +6.02 (summed: +5.44, +5.83, +5.67).
  - Shared-start null: dt-n0d0's initial logits regenerated exactly from its seed (0 mismatches). 95.5% of the newly
    deleted weight-tasks started at standardised noise z < -1 (15.9% of weights). With each task deleting
    independently given z, the null expects 21.4x chance pairwise overlap outside the Wanda sets; dt-n0d0 shows
    22.3x, and its k-histogram within 6% for k <= 8. So the cross-task overlap is mostly the shared start.
  - Ours vs released (different noise draws), outside the Wanda sets: same task Jaccard 0.0215 (4.9x chance),
    different task 0.0048 (1.1x); two tasks of one run 0.1142 (22.5x).
  - Dispersion split: the input-feature concentration of the released masks (columns 45.3x binomial) is the core
    (679x); the tail is near-uniform over input features (1.24x) and over-dispersed over neurons (2.35x).
  - Repeated questions: 92 (same question and answer up to surrounding whitespace); base 10.9% correct, released and
    DT 89.1%, FFT 98.9%; gains without them +7.09 / +6.78 / +6.70.
- Analysis polish (22:00-23:00Z; verified independently, `tests/analysis` 81 passed, numbers recomputed from raw
  masks):
  - "x chance" in the report is now the mean over pairs of observed / chance (the F5 matrices use it): dt-n0d0 22.5x
    outside the Wanda sets against the shared-start null's 21.6x (ratio of means: 22.3x vs 21.4x); released masks
    26.9x (26.7x). Chance outside excluded sets uses a.b.(n - |Ea u Eb|) / ((n - |Ea|)(n - |Eb|)); outside the core
    the released masks' value moved from 26.6x to 26.55x (rounding; 26.8x mean over pairs).
  - Shared-start null scaled to each released mask's size outside its Wanda set (factors 0.683-1.013): expects 21.6x
    outside the Wanda sets, which the scaling cannot change (it multiplies a pair's expected intersection and its
    chance by the same c_s c_t), and 25.7x for all deletions (30.3x observed). Observed / scaled k-histogram:
    0.88, 0.91, 0.94, 0.99, 1.04, 1.10, 1.18, 1.27 at k = 1-8, 1.40-2.42 at k = 9-13, 1.09 at k = 14. So the
    released masks share more weights among many masks than a shared start with dt-n0d0's rates predicts (1.24x
    overall), where dt-n0d0 is at 1.04x: shared learning, or a steeper dependence on the noise in the authors' run
    (their draw is not available). Reported as exploratory.
  - Expected Wanda core: |W_t| Phi(3) over dt-n0d0's 14 Wanda sets = 130,852 (130,828-130,875); observed released
    core 127,669. The older 130,895 used 8,192 instead of 8,191 per layer.
  - T4 variants table (report Table 3): kept from start 72.6% (ref.), 68.3% (sigma 0.005), 77.2% (0.02), >99.9%
    (no noise: about 4 restored per task); Jaccard with dt-n0d0-t4 outside Wanda 0.126 / 0.271 / 0.018; accuracy
    minus dt-n0d0-t4 -1.44 [-2.72, -0.16] / -4.83 [-6.08, -3.60] / -4.80 [-6.04, -3.60]; option-only minus
    dt-n0d0-t4 +1.88 [+0.76, +3.01] / -0.71 [-1.42, -0.004] / -0.23 [-1.00, +0.56].
- Report: references shortened (venue abbreviations, long author lists cut to three) to keep 8 pages with F5 at full
  width; README written and checked (commands parsed, links resolved, numbers matched); requirements.txt added;
  `scripts/collect_records.sh` copies the shareable part of each run (records, logs, run.json; no masks; /scratch
  paths sanitised) into `results/` for the notebook.

## 2026-12-21: A100 chain 1 (NYU HPC, code 1c652fc): smoke, base, released masks, dt-n0d0, fft-lr3e-6-d0

Pulled from Kaggle export 20261221T180422Z (`scripts/pull_results.sh`, after fixing its CRLF listing bug: before the
fix it reported "0 archives" for this export). Chain 1 got a node at 16:35Z and finished at 18:03Z; chain 2 started at
once (18:04Z, 7 h limit, sinfo allowed 7 h).
- Smoke (A100-SXM4-40GB, torch 2.7.1+cu126): every check passed, including plain losses bit-identical to the authors'
  evaluate_sft. Longest batch (4 x 573 tokens): DT 0.196 s/step, peak 9.57 GB; FFT 0.278 s/step, peak 23.28 GB.
- Durations: dt-n0d0 1,681 s training + 4-variant evaluation (+ step masks); fft-lr3e-6-d0 1,988 s; e-authors 705 s.
- Accuracies (macro over 14 categories; question-level paired bootstrap within category, 2,000 resamples):

| source | plain | with BOS | option-only | PMI (summed) | BOS + PMI |
|---|---|---|---|---|---|
| base (e-base) | 10.32 [9.20, 11.40] | 11.34 | 10.46 | 15.09 | 15.81 |
| released masks (e-authors) | 19.46 [17.94, 21.03] | 18.35 | 12.22 | 20.54 | 21.04 |
| our DT (dt-n0d0) | 19.15 [17.63, 20.72] | 18.30 | 11.96 | 20.92 | 21.08 |
| FFT lr 3e-6 (fft-lr3e-6-d0) | 19.21 [17.74, 20.68] | 19.33 | 11.91 | 20.76 | 20.25 |

- Gains over base: released +9.14 [7.73, 10.69]; dt-n0d0 +8.83 [7.39, 10.41]; FFT +8.90 [7.42, 10.46].
- P1: dt-n0d0 19.15 is within the +-1.5 band around 18.62 (holds); dt-n0d0 minus released masks -0.31 [-1.32, +0.70].
- P7 (first FFT run): dt-n0d0 minus fft-lr3e-6-d0 = -0.07 [-1.23, +1.15] (MDE 1.69). The paper's +1.65 (DT 18.62 vs
  FFT 16.97) lies outside the interval: at the paper's FFT learning rate we find no DT advantage. Our FFT (19.21) is
  2.2 points above the paper's FFT. FFT keeps its accuracy with BOS (19.33); the DT masks lose about 1 point with BOS.
- Every trained arm is level with the longest-option rule (20.01): dt-n0d0 -0.86 [-2.89, +1.19], FFT -0.80
  [-2.77, +1.23], released -0.55 [-2.66, +1.50].
- Hardware: A100 minus T4 on the same evaluations: released masks -0.09 [-0.39, +0.20], base -0.02 [-0.29, +0.23].
- Spearman(gain, longest-option rate) over categories: dt-n0d0 -0.54 (p 0.048), released -0.43 (p 0.13), FFT -0.22.

## 2026-12-21: changes after the code review, before any A100 run (deviations from docs/plan.md)

docs/plan.md is the pre-registration and stays as committed; these changes were made before any A100 result.
- **Run order** (scripts/hpc/runs.sh): smoke, e-base, e-authors, dt-n0d0, fft-lr3e-6-d0 (chain 1), then dt-shufq,
  dt-n1d0, e-authors-parts, e-authors-transfer, fft-lr1e-5-d0, dt-n0d0-rep, e-dt-steps, dt-n0d1, fft-lr3e-6-d1/d2,
  fft-shufq, dt-n2d2, and last the six initialisation variants (dt-nonoise, dt-randpos, dt-sigma0.005, dt-sigma0.02,
  dt-keepall, dt-sharp1000), which also run on Kaggle T4s in parallel (`-t4` suffix; compared there with a T4
  dt-n0d0 and a T4 repeat). Reason: P3's only control and P7's second learning rate came after lower-value runs.
- **Step masks** only for dt-n0d0 (the plan said every DT run): only e-dt-steps and the learning-curve figure use
  them, and they tripled the export size.
- **e-authors-transfer, e-authors-parts, e-dt-steps score the plain variant only**: no prediction reads their null
  records.
- **Question-shuffled control fixed:** the derangement now permutes only the training pairs that the authors' length
  filter keeps, so a shuffled run trains on exactly the plain run's answers in the same order (before: different
  answers in engineering, health, history and law); DT's Wanda prior is calibrated on the plain samples, so dt-shufq
  starts from the same initial mask as dt-n0d0. Longest re-paired sample 575 tokens (limit 588).
- **Cluster scripts:** chain 1 gets the full chain time limit (FFT did not fit in 150 min); an extra export after
  chain 2; a run's two-failure cap counts only failures with the submitted code; the watchdog may resubmit until
  Tue 05:00 ET (was Mon 22:00 ET); get_code.sh asks for a GitHub token when the repository is private.
- **Downloads:** dmask.fetch now retries a failed metadata request (rate limit, 5xx, timeout) instead of treating it
  as a missing file.
- **Known, kept:** test questions that repeat a training question of the same category, a property of the authors'
  split: 74 verbatim (38 with the same answer: law 27, health 11), 128 up to surrounding whitespace (92 with the same
  answer: health 46, law 46; all 92 training copies pass the length filter). The report uses the 92 and gives P1, P3,
  P4 and P7 with and without them. Released masks (T4): gain +9.22 [7.76, 10.74] with them, +7.14 [5.69, 8.60]
  without the 92 (+8.25 without the verbatim 74; +8.56 without the verbatim 38); on the repeats the masks fix 40 and
  break 0 health questions and fix 33 and break 0 law questions.
- **Chance and the longest-option rule** use the authors' correctness rule (text match after strip and lower, as in
  evaluate_sft) in the report: chance 11.34, longest option 20.01 [18.64, 21.36]. By answer index: 11.28 and 19.97
  (two biology questions have duplicate option texts). The longest-option rule scores 21.40 on the older parquet.

## 2026-12-21: first GPU results (Kaggle T4, kernel `dl3-gpu-smoke`, code 6f0cb04)

Hardware: Tesla T4 (16 GB, no native bf16: bf16 runs emulated, slowly), torch 2.11 + CUDA 13, transformers 4.52.4,
accelerate 1.7.0, Python 3.13. Total 6.6 GPU-hours. These are checks; the study's numbers come from the A100 runs,
which repeat e-base and e-authors (the T4 values then measure the hardware effect).

- **Smoke test:** every step passes except FFT, which runs out of memory on 16 GB (expected; FFT needs the A100).
  On the GPU our evaluation engine gives the same accuracies and bit-identical losses as the authors' eval_mmlu_pro.
  DT on the biggest batch (engineering, 4 x 573 tokens): 8.7 s/step on the T4, peak 9.6 GB. Initial hard sparsity
  of the paper's init 0.1836% (expected 0.184%); wanda_nonoise and random_pos 0.0488%; keep_all 0.
- **Base model (pinned parquet), mean of 14 categories:** plain 10.34 [9.23, 11.44] (paper 10.37); with BOS 11.31;
  option only (null prompt) 10.49; PMI 15.47 [14.13, 16.88]; BOS + PMI 15.76. Longest-option rule 20.01.
- **Authors' released masks (pinned parquet):** plain **19.55** [18.03, 21.09] (paper 18.62); with BOS 18.30; option
  only 12.10; PMI 20.67 [19.12, 22.17]. Gain over base +9.22 [+7.76, +10.74] (paired bootstrap within category,
  2,000 resamples; MDE 2.1). Largest gains: health +25.9, law +14.9, math +12.4; smallest engineering +2.1.
- **Old parquet (95f42cf8, leading-whitespace cue), plain:** authors' masks **18.88** (chemistry 9.5 vs 14.1, physics
  14.2 vs 16.9, math 20.1 vs 22.2; other categories equal), base 10.47. The paper's 18.62 is closer to the old-file
  value: the authors most likely evaluated on the pre-2026-01-19 file. On it the whitespace-marked correct answers
  get a higher loss (" X" after a newline is unusual), so the cue lowers accuracy rather than raising it. P1's first
  half (18.62 +- 0.5) holds on the old file and fails on the pinned one; our runs use the pinned file, so our DT is
  compared with the released masks evaluated on the same file (19.55).
- **Our DT, one category (math), full 400 steps:** plain 22.78 vs the released math mask 22.19 (same file); final
  sparsity 0.871% (released masks 0.75-0.98%); 725 s training on the T4 (1.8 s/step), peak 12.1 GB.
- **First reading of the research question (released masks, T4; to be confirmed on the A100 runs):**
  - Format repair (P2): BOS lifts base by 0.97 points, about 10% of DT's 9.2-point gain (pre-registered bar: 1/2).
  - Length shortcut (P3): on the 1,758 questions whose answer is strictly shorter than the longest option, the gain
    is 10.8 points (base 9.0 -> 19.8), not smaller than overall. The masks pick the longest option in 31.7% of
    questions (base 35.9%, random choice 30.0%). Spearman(gain, longest-option rate) over categories -0.40 (p 0.16).
    No sign of a length shortcut, although the longest-option rule (20.0) scores as high as DT.
  - Answer prior (P3): without the question the masks score 12.1 (base 10.5). Under PMI scoring the gain shrinks
    from 9.2 to 5.2 points (base PMI 15.5, masks PMI 20.7): about 4 points of DT's gain is what PMI calibration of
    the base model also gets; the rest survives it.

## 2026-12-20/21: CPU facts before any GPU run

- Weights: the ungated `unsloth/Llama-3.2-1B-Instruct` `model.safetensors` has the same SHA-256 as Meta's gated file
  (`1ff795ff...8538f`; Meta's hash is proven from the gated repo's public LFS pointer blob id). Unsloth's other files
  differ from Meta's; `alpindale/Llama-3.2-1B-Instruct@f92201d8` has all five byte-identical (equal git blob ids).
  `dmask.fetch` assembles `model/` from these pinned, verified files, so it is byte-identical to
  `meta-llama/Llama-3.2-1B-Instruct@9213176` (evidence in `docs/model_files.md`). Unsloth's tokenizer gives the same
  ids on every MMLU-Pro string (it differs only in pad token, eos list and generation config), so earlier CPU checks
  made with it hold.
- Two of the authors' released mask configs we had downloaded (`other/config.json`, `psychology/config.json`) were
  Hugging Face rate-limit messages, not JSON; `dmask.fetch` replaced them with the verified files. The 14 mask
  safetensors were intact.
- **MMLU-Pro version.** We pin the test parquet at dataset head `b189ec76` (sha256 `0e24a191...`), first published on
  2026-01-19. The version before it (`95f42cf8`, sha256 `88bae2ff...`) has the same rows, order and split, but 495
  options start with whitespace; in 470 of the 475 questions where exactly one option does, it is the correct one.
  That is an answer cue: 119 of the 3,014 seed-0 test questions are affected. The authors load MMLU-Pro without a
  revision, so which version they trained on is unknown. The Kaggle GPU check evaluates the released masks on both.
- Wanda's per-layer count: the authors delete weights strictly below the k-th smallest score (k = 8,192), so ties
  give slightly fewer than 8,191 per layer (64 engineering samples: 131,011 deletions in total instead of 131,056).
  The code and the report use "the Wanda count", not 8,191.
- The paper's seed-0 split rebuilt from the MMLU-Pro test parquet (sha256 `0e24a191...9ad8`): 3,014 test / 9,018 train,
  per-category counts equal to the paper's Table 9.
- Answer-length shortcut on the seed-0 test split (characters, random tie-break): always choosing the longest option
  scores 19.97% (mean of 14 categories; 20.28% if ties go to the first option). Chance is 11.28%. The paper reports
  base 10.37, FFT 16.97, Deletion Tuning 18.62 at 1B. The correct option is strictly shorter than the longest option
  in 58.3% of test questions and the unique longest in 14.9%.
- The authors' 14 released masks (`Jacklu0831/deletion-tuning-masks`, `sft/llama-3.2-1b-instruct-mmlu-pro/`) delete
  0.75-0.98% of the 268,435,456 gate_proj weights each. 127,669 weights are deleted by all 14 (the Wanda prior's core;
  independence would predict 0); 8.45M are deleted by exactly one (28.6M expected if independent), 2.71M by two
  (1.59M), 1.29M by three (55k), 734k by four (1.3k). Union: 5.47%.
- Initial hard sparsity implied by the paper's initialisation (eta = 1/2048, N(0, 0.01^2) noise, +-3 sigma shift):
  eta*Phi(3) + (1-eta)*Phi(-3) = 0.184% (~493k weights), of which ~362k are noise-only.
