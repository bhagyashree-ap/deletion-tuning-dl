# Analysis: what each number and figure is, where it comes from, and which prediction it tests

The `analysis` package runs on a CPU from files: the MMLU-Pro parquet, the tokenizer, the authors' 14 released masks
(`$DL3_DATA`, default `~/dl3_data`) and the runs pulled into `$DL3_RESULTS/runs/<run>/` (default `~/dl3_results`;
`scripts/pull_results.sh`), laid out as in `docs/DESIGN.md` sections 4, 7 and 9. The outputs name the folders they
read as `$DL3_RESULTS/...` and `$DL3_DATA/...`, not as one machine's paths. The repository's `results/runs/` holds
every pulled run without its masks (`scripts/collect_records.sh`; `DL3_RESULTS=results` reads it): enough for
everything except the forensics of our runs' masks (P5's tables, the shared-start null, F5, dt-n0d0's bars in F4 and
the saved masks in F6).
One command rebuilds everything; a run that has not arrived yet is reported as not run (a figure that needs it is
skipped), an input missing from a pulled run as missing (never filled in from elsewhere), and runs that are cut short
are flagged as partial:

```bash
figures/make_figures.sh                     # tables in figures/data/, F1-F6, F6b in figures/, report_numbers.{json,md}
figures/make_figures.sh --out /tmp/figs     # into another folder (also: DL3_FIGURES_OUT=/tmp/figs)
N_BOOT=2000 figures/make_figures.sh         # quicker, less precise intervals (the report uses 10,000)
figures/make_figures.sh --dry-run           # print the commands only
PYTHONPATH=src:third_party/deleting_weights/src python -m pytest tests/analysis -q   # tests (-m "not slow": skip
                                            # the ones that read all 14 released masks)
```

The driver runs, in order: `analysis.shortcut` (the answer-length rules), `analysis.forensics authors` and `... runs`
(mask forensics; the first call also computes and caches the shared-start null), `analysis.records` for every record
source found (each against the base model on the same GPU type and data), `analysis.figures`, and
`analysis.report_numbers`. `$PYTHON` picks the interpreter (default `python3`). Each module has its own CLI
(`python -m analysis.<module> --help`). The pre-registered predictions are in `docs/plan.md`; their thresholds, and
the numeric readings of the qualitative ones added after the first results, are in `analysis/plan.py`.

## Conventions

- **Split.** The authors' split, rebuilt exactly (`analysis.questions`): per category in sorted order, parquet order,
  `random.seed(0); random.shuffle`, test = the first ceil(25%) (3,014 test questions over 14 categories). The tests
  check it option by option against `dmask.data` and the token counts against the eval labels.
- **Choice and correctness.** Every model accuracy uses the authors' rule as `dmask.records` implements it: per
  question the first option with the strictly lowest score; an option counts as correct when its text equals the
  answer's text up to case and surrounding spaces. Two seed-0 biology questions have repeated options (genotypes), so
  this rule credits more than one option there; the rules below are scored the same way unless marked *index*
  (dataset answer index only). The difference is 0.04 points of the macro mean (20.01 vs 19.97 for the longest-option
  rule).
- **Metric.** Macro accuracy = mean of the 14 per-category accuracies (the paper's metric), summed in task order as
  `dmask.records.macro_mean` does; every value from records is asserted equal to `dmask.records`.
- **Uncertainty.** Questions are resampled with replacement within each category, 10,000 times (seeded per category),
  and the same resample is used for every arm of a comparison (paired). Reported: estimate, standard error, the 2.5%
  and 97.5% percentiles, and the minimal detectable effect MDE = 2.80 x SE (80% power, two-sided 5%). Only questions
  present in every arm enter a comparison (`n_questions`).
- **Scorings** (`records.SCORINGS`; the lowest score wins). Pre-registered: `plain` (the paper's: mean answer-token
  loss given the question), `bos` (the same with a BOS token), `option_only` (the option's mean loss after the
  delimiter without the question: a question-independent answer prior), `pmi` (summed PMI, `loss * n_tok - loss_null *
  n_tok_null` = -(log P(option | question) - log P(option)) over the option's tokens; P3's "PMI scoring") and the `bos_`
  versions. Exploratory, added after the first GPU results and marked "(exploratory)" wherever they appear:
  `plain_sum` (`loss * n_tok`, the summed loss given the question) and `pmi_token` / `bos_pmi_token` (per-token PMI,
  `loss - loss_null`). The plain and null records count the same answer tokens (asserted), so summed PMI = n_tok x
  per-token PMI: next to the mean-scored `plain`, summed PMI also drops the length normalisation, and since most
  options have `loss < loss_null` it favours long options. `plain` vs `pmi_token` and `plain_sum` vs `pmi` separate
  the question-independent prior from the normalisation.
- **GPU types.** The runs from NYU HPC (A100) keep the run-list names (`dt-n0d0`, `e-base`, ...); their copies run on
  Kaggle's T4s carry a `-t4` suffix (`dt-n0d0-t4`, `e-base-t4`; no `DONE` file, plain and null records only, so no BOS
  scorings). `results.baseline_for` gives every source the base model on the same GPU type and data (`e-base:base`,
  `e-base-t4:base`, and `e-base-oldpq-t4:base` for the evaluations on the older parquet revision 95f42cf8). Every
  comparison stays on one GPU type except the rows that compare the two on purpose (A100 minus T4 for the same
  evaluation; the exploratory mask comparison of the same settings run twice).
- **Partial runs.** A run whose records or masks cover fewer than the 14 categories (a kernel stopped by its time
  limit, or `dt-math-t4`, a math-only check) is *partial*. It is shown with its categories (`PARTIAL (1 of 14 tasks:
  math)`), its "macro" is the mean over the categories it has (`mean_over_tasks`, never the paper's metric), every
  prediction and comparison that needs it reads `missing: <run> (k of 14 tasks)` / `not run (...)`, its sparsity gets
  no range check, and mask overlaps compare two runs on the tasks both have (with the task count printed).
- **Repeated test questions** (`questions.REPEAT_SUBSETS`). 92 test questions repeat a training question of the same
  category with the same answer after stripping surrounding whitespace (health 46, law 46): the *repeats*. Wider and
  narrower subsets are counted too: 128 test questions repeat a training question's text (any answer); compared
  without stripping, 74 repeat it verbatim and 38 of them with the same answer (law 27, health 11). No test question
  repeats a training question of another category with the same answer. `analysis.records --exclude repeats` and
  `report_numbers` recompute everything without the 92 (the macro mean is still over 14 categories).
- **Labels.** Every verdict and every new analysis says what it rests on: *pre-registered* (docs/plan.md, thresholds in
  `analysis/plan.py`); *reading added after results* (`plan.READINGS_AFTER_RESULTS`: numeric readings of the plan's
  words for P3's PMI clause, P4 and P7, written on 2026-12-21 after the first GPU results); *not pre-registered (FFT,
  by analogy)* (a DT prediction applied to FFT); *reported (no threshold)*; *check against the released masks' range*
  (dt-n0d0's final sparsity, not a P5 prediction); and *exploratory (not pre-registered)*: the analyses added after
  the plan (the exploratory scorings, the shared-start null, the logit-distance predictions, the released-mask cells of
  P5 and the ratios that use them, the data-order cell, the dispersion of mask parts, the cross-GPU mask comparisons).
  Pre-registered analyses keep their definitions.
- **Masks** are read layer by layer as packed deletion bits (`np.packbits`, `np.bitwise_count`; parts such as "final
  minus Wanda set" are computed lazily, layer by layer), never as 14 unpacked boolean masks: the 14 released masks
  take about 10 s and 170 MB, `report_numbers` on the pulled results about 1-2 min and under 1 GB.

## Analyses

### Answer-length rules (`analysis.shortcut`, no model)

Per test question and per length unit (characters; tokens = the option's token count without BOS, as the eval labels
count it): chance (1 / number of options), the longest-option rule with random tie-break (expected accuracy:
correct options among the tied longest / tied longest), the same with ties to the first option (as the authors'
`loss < best` rule breaks exact ties), the shortest-option rule, and where the answer stands: strictly shorter than
the longest option, tied for longest, or the unique longest. Seeds 0, 1, 2. Output: `figures/data/shortcut_seed<k>.csv`
(one row per category, then `macro` and `pooled`), `shortcut_seeds.csv`.

Seed 0, characters, macro: chance 11.28, longest option 19.97 (index; 20.01 authors' rule), first on ties 20.28
(20.32), shortest 11.22, longest in tokens 19.42; over all questions 58.33% of answers are strictly shorter than the
longest option, 26.81% tied for longest and 14.86% the unique longest. Biology (43.7) and psychology (37.5) are where
the rule is strongest. Seeds 1 and 2: 18.65 and 18.28.

Tests: P3 (the length shortcut the gains are compared with) and the baseline every accuracy is read against.

### Records (`analysis.records`, needs a run's evaluation records)

`python -m analysis.records SOURCE [--baseline auto] [--exclude repeats] [--n_boot 10000]`. For one record source
(`<run>` or `<run>:<label>[/<transform>]`, e.g. `dt-n0d0`, `e-authors:authors`, `e-authors-parts:authors/core_only`,
`dt-n0d0-t4`): accuracy per category and macro under every scoring found (exploratory ones marked), with intervals;
the alignment check of the records against the rebuilt split (missing rows, `correct` and `n_tok` mismatches must be
0); accuracy on the three answer-length subsets (characters and tokens); how often the chosen option is a longest
option (and how often a random choice would be), per scoring; per-category gain over the baseline (default: the base
model on the same GPU type and data) and its Spearman correlation with the longest-option rule's accuracy (permutation
p, 100,000 permutations; our own Spearman, scipy is not installed: average ranks for ties, the values rounded to 9
decimals first, `stats.TIE_DECIMALS`, so that two gains equal up to floating-point summation order tie); the paired
difference to the baseline under every scoring; the difference to the longest-option rule; for `--pairs all` records
the transfer summary; and the failure cases with their text. Output: `records_<source>.json` and
`failures_<source>.csv` (questions the run fixes, breaks, or gets wrong by picking a longest option), with
`_without_repeats` for `--exclude repeats`. Partial records are flagged in the output.

- **P2** (format repair): base with BOS vs base without; the share of the DT gain it reaches.
- **P3** (answer prior): gain on the strictly-shorter subset vs the overall gain; the gain under summed PMI (the
  pre-registered clause) and the other scorings; Spearman of the per-category gain with the longest-option rule;
  agreement with the longest option.
- **P4** (subject): the 14 x 14 transfer matrix of the released masks. `by_mask` (row view, as the plan specifies):
  acc(m, m) minus the mean of acc(m, t), t != m; `by_eval_task` (column view): acc(t, t) minus the mean over the other
  masks on the same questions, the paired comparison; `overall`: mean diagonal minus mean off-diagonal (the same number
  in both views), with intervals from resampling questions within each eval task, the same resample for all masks.

### Mask forensics (`analysis.forensics`)

`python -m analysis.forensics authors [--root RUNS]` (released masks; with a usable run under `--root`, the
shared-start null too), `... runs` (every pulled DT run, P5's tables per GPU type) and `... null [--run RUN]` (the
null alone). Outputs in `figures/data/`: `forensics_authors.json`, `k_histogram_authors.csv`, `pairwise_authors.csv`,
`forensics_runs.json`, `transitions_<run>.csv`, `variants_<GPU>.csv`, `shared_start_null_<run>.json`.

**Per mask and per set of masks.** Deleted count and fraction, overall and per layer. *Dispersion*: per neuron (row
of gate_proj = one intermediate neuron) and per input feature (column), the variance of the deletion counts over the
binomial variance at the layer's rate (1 = as uniform as independent deletions at that rate), averaged over layers
and masks. The *k-histogram*: how many weights exactly k of the M masks delete, against the Poisson-binomial
expectation of independent masks at their own per-layer rates (the **pre-registered null**, F4); the core (k =
M) and the union. *Pairwise overlaps*: intersection, union, Jaccard, and intersection over chance, chance = sum over
layers of |A_l| |B_l| / n_l (the intersection expected under independence), reported as the ratio of the means
(mean intersection / mean chance) and the mean of the per-pair ratios; also outside a set of excluded weights (the
core, or each mask's own Wanda set): the pair is then compared on A = D_A minus E_A and B = D_B minus E_B, and chance
counts only the positions each mask could still use, sum over layers of |A_l| |B_l| (n_l - |E_A,l or E_B,l|) /
((n_l - |E_A,l|) (n_l - |E_B,l|)) (`forensics.chance_intersection`; |A_l| |B_l| / (n_l - |E_l|) when both exclude
the same set, such as the core).

**Released masks** (numbers of 2026-12-21; `report_numbers.md` has the current ones). Each deletes 0.751-0.982% of
the 268,435,456 gate_proj weights (mean 0.850%); k = 1: 8,451,581 (28.6 M if independent); k = 2: 2,705,267 (1.59 M);
k = 3: 1,294,430 (55 k); k = 4: 733,979 (1.3 k); k = 14: 127,669 (independence: 0); union 14,687,521 (5.47%). The core
is close to the number of Wanda-set weights the paper's initialisation deletes: |W_t| Phi(3) (the Wanda weights that
the shift by -3 std leaves at or below 0, z <= 3) is 130,852 on average over dt-n0d0's 14 Wanda sets
(130,828-130,875; `report_numbers.expected_wanda_core`, which uses dt-n0d0's Wanda sets, else dt-n0d0-t4's, else
16 x 8,191 x Phi(3) = 130,879, and says which). Mean pairwise intersection 587,130 = 30.3x chance (ratio of means;
30.5x mean of ratios), Jaccard 0.148; outside the core 459,461 = 26.55x (26.8x; 26.6x before the chance correction), Jaccard 0.120; outside our Wanda sets
(dt-n0d0's, standing in for the authors', which are not released) 26.7x (26.9x). How to read these:

- *Overlaps against the nulls.* "x chance" is relative to the independence null, which is 1x by definition. It is not
  the right baseline for shared *learning*: every task of a run starts from the same initial logits, so masks that
  learned nothing in common still share the weights their noise put near deletion. The exploratory shared-start null
  (below), measured on our dt-n0d0, expects 24.4x for all deletions and 21.4x outside the Wanda sets, and dt-n0d0's
  own masks (25.2x all, 22.3x outside Wanda) sit close to it. The released masks delete less than dt-n0d0 (0.850% vs
  0.964%), so their null is the one scaled to each released mask's count outside its Wanda set (below): 25.7x for all
  deletions (mean of ratios 25.8x) and 21.6x outside the Wanda sets (21.6x). The released masks' 30.3x / 26.7x are
  1.18x / 1.24x that. Outside the Wanda sets the scaling does not change any pair's x chance: it multiplies the
  expected intersection and the chance of a pair by the same c_s c_t, and no probability is clipped, so the mean of
  ratios is 21.6x with or without it (only the ratio of means moves, 21.4x to 21.6x, through the pairs' weights). The
  1.24-1.25x excess outside the Wanda sets therefore holds whether or not the rates are matched; scaling matters for
  the k-histogram and for the all-deletions value (24.4x to 25.7x, because the Wanda part is not scaled). Most of the overlap above independence is what a shared start alone produces; the released
  masks share somewhat more, and their k-histogram says where: below the scaled null at k = 1-4 (observed / expected
  0.88, 0.91, 0.94, 0.99) and above it from k = 5 (1.04, 1.10, 1.18, 1.27 at k = 5-8; 1.09 at k = 14).
- *Dispersion.* Whole masks: rows 2.28, columns 45.3. This does **not** mean that training clusters deletions by input
  feature: the column concentration is the core's (columns 679.0, rows 0.96), i.e. the Wanda prior, whose score
  |W_ij| ||X_j|| ranks whole input features low by construction. Each mask outside the core (exploratory split) is
  nearly uniform over input features (columns 1.24) and over-dispersed over neurons (rows 2.35): what training adds
  concentrates on some intermediate neurons. The same holds for our dt-n0d0: final mask rows 2.39 / columns 40.8,
  Wanda set 0.95 / 773, final outside the Wanda set 2.47 / 1.16, newly deleted weights 2.63 / 1.18, and the initial
  deletions outside the Wanda set (i.i.d. noise) 1.00 / 1.00, which checks the statistic.

Tests: **P5** and **P6** (where the deletions are and whether they are shared), and the reproduction (P1) at the mask
level.

**DT runs** (`forensics runs`). Per run and task: the final mask against the initial mask (`masks_init`), the Wanda set
(`masks_wanda`, the real Wanda deletions, saved for every init) and the prior set (what the init shifted down: the
Wanda set for the paper and sigma-0 inits, the random positions for `random_pos`, nothing for `keep_all`): kept, newly
deleted, restored; the Wanda set deleted at the end (|W and F| / |W|; for random positions and keep-all, how much of W
DT found on its own, P6) and the prior deleted at the end. Dispersion of the mask parts (exploratory): final, Wanda
set, final outside Wanda, initial outside Wanda, newly deleted. Sparsity at step 0, the saved steps and the end. On
2026-12-21, dt-n0d0 (A100): final 0.964% on average (0.859-1.076), from 0.184% at the start; 99.4% of the Wanda set
is deleted at the end; 95.0% of the final deletions lie outside the Wanda set and 86.2% are newly deleted; 72.6% of
the initial deletions are kept.

**P5's overlap tables** (`forensics.noise_table`, one per GPU type: the A100 runs, or the `-t4` runs). Final deletions
compared outside each task's own Wanda set (a mask without one is compared whole and counted in
`masks_without_wanda`; a second table compares whole masks), averaged over task pairs, on the tasks both runs have:

| cell | runs (A100; T4: the `-t4` copies) | pairs (14 tasks) | basis |
|---|---|---|---|
| same task, same noise | dt-n0d0 vs dt-n0d0-rep | 14 (the repeat run: the GPU nondeterminism floor) | pre-registered |
| same task, different noise | dt-n0d0 vs dt-n1d0 | 14 | pre-registered |
| different task, same noise | dt-n0d0 vs dt-n0d0 | 91 | pre-registered |
| different task, different noise | dt-n0d0 vs dt-n1d0 | 182 (ordered pairs of distinct tasks) | pre-registered |
| same task and noise, other data order | dt-n0d0 vs dt-n0d1 | 14 | exploratory |
| same task, released masks | released masks vs dt-n0d0 | 14 | exploratory |
| different task, released masks | released masks vs dt-n0d0 | 182 | exploratory |

Noise-driven predicts J(same task, different noise) ~ J(different task, different noise) << J(different task, same
noise); signal-driven predicts the same-task cells high whatever the noise. The plan's "~" and "<<" carry no numbers,
so the ratios of mean Jaccard are reported without a verdict (`noise_ratios`): same task / different task with
another noise draw (about 1 if noise-driven, large if signal-driven), different task with the same noise / same task
with another draw (large if noise-driven, below 1 if signal-driven), and the repeat / different task with the same
noise. The T4 copies have no second noise seed, so their different-noise cells stay empty (`not run (dt-n1d0-t4)`;
every empty cell names the runs it lacks, `report_numbers.cell_missing`). The released masks
(`released_vs_run`) are another noise draw, but also another GPU, code and possibly parquet revision; their Wanda sets
are not released, so each released mask is compared outside our Wanda set of its task (same calibration code and
data). On 2026-12-21 (A100; dt-n1d0 not pulled yet): different task, same noise J = 0.114 (22.5x chance); released vs
dt-n0d0, same task J = 0.0215 (4.9x), different task J = 0.0048 (1.1x); ratios 4.5 (same / different task, another
draw) and 5.3 (different task same noise / same task another draw): shared noise drives most of the overlap, and the
same task adds some above chance.

**Initialisation variants** (`forensics.variant_table`, per GPU type): dt-n0d0, its repeat, sigma 0 (`dt-nonoise`),
random positions, keep-all, sigma 0.005, sigma 0.02 and sharpness 1000 (the A100 runs, or their `-t4` copies). Per
run: tasks, start and final sparsity (mean and range), the share of the initial deletions still deleted at the end
(`initial_kept_share`), the shares of the final deletions in the initial mask, the Wanda set and the prior, the Wanda
set deleted at the end, newly deleted and restored weights per task, the mean Jaccard of the final masks with
dt-n0d0's outside the Wanda sets next to the repeat run's on the same tasks, the Jaccard of the initial masks (1 for
the sigma and sharpness variants: the code shifts by +-3 sigma, so the same noise seed gives the same initial hard
mask), the final sparsity against P5's pre-registered ranges (`plan.PREDICTED_SPARSITY`; dt-n0d0 against the released
masks' range, a check), and the exploratory logit-distance prediction. `report_numbers` adds a summary table per GPU
type (`### Initialisation variants, <GPU> runs: summary`, one row per variant, `not run` when it is not pulled): the
mask columns above and, from the records, the macro accuracy, its paired difference to dt-n0d0 on the same GPU, the
gain over the base model on the same GPU (plain scoring), the option-only accuracy (`option_only`: the options scored
without the question) and its paired difference to dt-n0d0's; dt-n0d0's other seeds (dt-n1d0, dt-n0d1, dt-n2d2; A100)
follow as rows marked `(seed run)`, the same columns (exploratory; JSON `variants.seed_runs`,
`dt_runs.by_gpu.<GPU>.seed_runs`). On 2026-12-21 (T4; the A100 variants not pulled yet):

| run | final % [range] | start % | kept from start % | final in Wanda % | J vs dt-n0d0-t4 outside Wanda | accuracy | minus dt-n0d0-t4 | gain over base | option-only accuracy |
|---|---|---|---|---|---|---|---|---|---|
| dt-n0d0-t4 | 0.964 [0.859-1.075] | 0.184 | 72.6 | 5.0 | reference | 19.32 | - | +8.98 [+7.52, +10.46] | 11.96 |
| dt-nonoise-t4 | 0.152 [0.103-0.283] | 0.049 | >99.9 | 32.2 | 0.018 | 14.52 | -4.80 [-6.04, -3.60] | +4.18 [+2.91, +5.46] | 11.72 (-0.23 [-1.00, +0.56]) |
| dt-sigma0.005-t4 | 4.185 [4.027-4.337] | 0.184 | 68.3 | 1.1 | 0.126 | 17.88 | -1.44 [-2.72, -0.16] | +7.54 [+6.06, +9.04] | 13.83 (+1.88 [+0.76, +3.01]) |
| dt-sigma0.02-t4 | 0.397 [0.361-0.477] | 0.184 | 77.2 | 12.3 | 0.271 | 14.49 | -4.83 [-6.08, -3.60] | +4.15 [+2.93, +5.34] | 11.25 (-0.71 [-1.42, -0.00]) |

All three final sparsities fall in P5's noise-driven ranges (the P5 verdicts). dt-nonoise-t4 and dt-sigma0.02-t4
delete fewer weights than dt-n0d0-t4 and gain about half as much (+4.2 vs +9.0 points); dt-sigma0.005-t4 deletes 4.2%
and comes within 1.4 points of it. Their option-only accuracy moves by less than a point, except sigma 0.005's (+1.9).
dt-nonoise-t4 keeps all but about 4 of its initial deletions per task (>99.9%). dt-sigma0.02-t4's option-only
difference has an upper end of -0.004, which rounds to -0.00: the interval touches 0, so it is not read as a drop.

**Same settings run twice** (`forensics.gpu_comparison`, exploratory): dt-n0d0 vs dt-n0d0-t4, dt-n0d0 vs dt-math-t4
(math only), dt-n0d0-t4 vs dt-math-t4, dt-n0d0-rep vs dt-n0d0-rep-t4: the bits in which the Wanda sets and the
initial masks differ (the noise is drawn on the CPU, so only the Wanda calibration can differ) and the Jaccard of the
final masks. dt-n0d0 vs dt-math-t4 (math): Wanda sets and initial masks differ in 24 bits; final masks J = 0.911
outside Wanda, 0.915 whole.

**Shared-start null** (`forensics.shared_start_null`, exploratory). M masks share one start and delete independently
given it. The null run is the first of dt-n0d0, dt-n0d0-t4, dt-math-t4 with the paper init and masks, masks_init and
masks_wanda. Its initial logits are regenerated from run.json (`initial_noise`: the CPU generator seeded with
`noise_seed`, `torch.randn * noise_std` per layer in model order; the Wanda set shifted by +-prior_strength x std) and
checked bit for bit against `masks_init`: the null is used only if they match (`usable_null`; otherwise "not used" is
printed and the null is reported missing). P(final deleted | z), z = noise / std, is estimated on bins pooled over
layers (at least 2,000 weights each), outside the Wanda set per task and inside it pooled; mask m then deletes weight w
with probability p_m(z_w, w in W_m), using the run's own z and Wanda sets. Returned: the expected k-histogram of 14
masks (a Poisson-binomial per weight), the expected pairwise overlaps (all deletions, outside the Wanda sets, with
chance as `overlaps` defines it), P(final deleted | z) in coarse bins, and where the newly deleted weights started.
The released masks come from another draw, but their expected histogram under this null is the same (z is N(0, 1) in
every draw); counts at high k depend on how the Wanda sets are modelled. The null is cached in
`<out>/data/shared_start_null_<run>.json` with a fingerprint (null version, now 2; run; the runs root, resolved and
written as `$DL3_RESULTS/...` when under it; number of masks, bin size, run.json's noise seed, std, prior strength and
init, the size and modification time of every mask file it read, and the released masks' root and file sizes and
times when the scaled null below was computed) and recomputed when any of these change; a cache computed with the
released masks also serves a caller that does not ask for the scaled null, not the reverse. On dt-n0d0: P(final deleted)
outside Wanda is 93% for z < -4, 62% for -4 <= z < -3, 13% for -2.25 <= z < -2, 1.3% for -1.5 <= z < -1 and 0.001% for
z >= 0; inside the Wanda set 99.5% below z = 3 (deleted at the start) and 34% above; 95.5% of the newly deleted weights
started at z < -1 (16% of all weights do). Expected k-histogram: k = 1: 10.2 M, k = 2: 3.24 M, k = 3: 1.53 M, k = 4:
0.85 M, k = 14: 123 k (dt-n0d0's own masks: 9.78 M, 3.18 M, 1.52 M, 0.85 M, 125 k).

*Scaled to the released masks* (`scaled` in the null's JSON, exploratory; computed when the released masks are found,
`forensics.released_for_null`). dt-n0d0's masks delete 0.964% on average, the released ones 0.850%, so the null above
expects too many deletions for them. For each task t, P(final deleted | z) outside the task's Wanda set W_t is
multiplied by a constant c_t (bisection, `forensics.scale_to_count`; probabilities clipped at 1) so that the expected
count outside W_t equals released mask t's count outside W_t; the Wanda-set part stays as measured. The tail set is
the weights outside the Wanda set of the mask's task (dt-n0d0's, standing in for the authors'), because the null's
outside-Wanda probabilities apply to exactly these weights; counting outside the k = M core instead would mix the two
parts (the core misses the task's Wanda weights that some other mask keeps, and holds tail weights that every mask
deletes). The unscaled null stays in the JSON (`expected`, `pairwise`) next to it. On 2026-12-21: c_t = 0.683-1.013
(mean 0.880); 30,119,923 released deletions outside the Wanda sets over the 14 masks; expected deletions per mask
0.850% (released: 0.850%). Expected k-histogram and observed / expected for the released masks: k = 1: 9,616,076
(0.88), 2: 2,983,135 (0.91), 3: 1,371,886 (0.94), 4: 743,221 (0.99), 5: 438,931 (1.04), 6: 272,157 (1.10), 7:
173,048 (1.18), 8: 111,305 (1.27), 14: 117,222 (1.09); unscaled 0.83, 0.83, 0.85, 0.86, 0.88, 0.91, 0.94, 0.97 at
k = 1-8 and 1.04 at k = 14. Pairwise: 25.7x chance for all deletions (mean of ratios 25.8x), 21.6x outside the Wanda
sets (21.6x), against the released masks' 30.3x and 26.7x.

*Logit-distance predictions* (`logit_distance_predictions`, exploratory): if a weight's fate depends only on its
initial logit (the distance Adam's fixed-size steps must cover), the null run's P(final deleted | z) predicts the final
sparsity of the sigma variants (sigma 0.005, 0.02; sigma 0 starts every weight at +-0.03); dt-n0d0's own prediction
reproduces its mean, a check. On dt-n0d0: sigma 0.005 -> 5.4%, sigma 0.02 -> 0.31%, sigma 0 -> 0.05%, next to P5's
pre-registered ranges (>= 2%, 0.3-0.4%, <= 0.2% if noise-driven).

### Figures (`analysis.figures`; PDF + 200-dpi PNG in `figures/`, the plotted numbers in `figures/data/F*.csv`)

| figure | content | inputs | tests |
|---|---|---|---|
| F1 | macro accuracy with 95% CI (paired bootstrap): chance and longest option (authors' rule), base (plain, + BOS, summed PMI), released masks (+ BOS), our DT runs (noise 0 / 1 / 2, data 0 / 1 / 2, repeat), FFT (lr 3e-6, 3 data seeds; lr 1e-5); paper Table 5 as markers (A100 runs); 3.29 in wide, untitled, legend in two rows under the bars | e-base, e-authors, dt-*, fft-* | P1, P2, P3, P7 |
| F2 | per-category gain over base vs the longest-option rule's accuracy (3.29 x 2.75 in, untitled): released masks as circles, our DT as smaller diamonds on top (an equal gain shows both); for health and law also the gain without the 92 repeated questions (hollow, dotted connector; exploratory; report_numbers' `repeats.gain_per_task`); legend in the upper right with Spearman's rho per arm (the permutation p values are report_numbers' P3), the y axis raised until it clears the points; category labels by `place_labels` (below), clear of the legend and the connectors, one label for points whose markers overlap (`merge_overlapping`: "business, other") | e-base, e-authors, dt-n0d0 | P3 |
| F3 | P4 as `report_numbers.p4` computes it: per evaluated category the own mask minus the mean of the other 13 masks, then the overall diagonal minus off-diagonal ("all categories (P4)"), each with its paired 95% CI, filled on all questions, hollow without the 92 repeats (exploratory); as the strip `F3_own_minus_others` (3.29 x 2.75 in, beside F2) and as panel b of `F3_transfer_matrix` (full width; a: accuracy minus the evaluated category's mean over masks, own category outlined) | e-authors-transfer | P4 |
| F4 | k-histogram, log scale with plain tick labels (1, 10, ..., 10M), 3.77 x 2.7 in, untitled: the released masks and dt-n0d0's masks; the pre-registered independence null of the released masks (dashed, where >= 1 weight) and the exploratory shared-start null scaled to each released mask (solid up to k = 8, dotted above, where it depends on the Wanda-set model; the unscaled null, named as such, when the released masks' scaled null is missing); short legend in the upper right, the y axis raised until it clears the data; the k = 14 count annotated with whose it is ("released masks: 127,669") | released masks, dt-n0d0 | P5, P6 |
| F5 | one figure per GPU type with DT runs (`F5_noise` A100, `F5_noise_t4` T4), full width (half with one panel). (a) mean Jaccard outside the Wanda sets, rows same / different category, columns same noise, noise seed 1, released masks (another draw; exploratory); missing cells grey; the data-order overlap in the x label (exploratory). (b) one row per variant ("σ = 0.01 (paper)", "σ = 0 (no noise)", ...): each category's final sparsity (dots), the mean (tick and value), the start (dashed), P5's ranges (noise-driven hatched, signal-driven, the released masks' range); x axis 0.1, 1, 10 (%); legend in two rows under the panels. The logit-distance predictions are not drawn (report_numbers, exploratory) | dt-* of one GPU type, released masks | P5 |
| F6 | dt-n0d0, 3.29 in wide, panels stacked: (a) sparsity over steps (history.jsonl per category and mean; the saved hard masks at steps 0, 100-300, 400) and (b) macro accuracy at steps 0 (base), 100-300 (e-dt-steps) and 400 | dt-n0d0, e-dt-steps, e-base | learning dynamics |
| F6b | `F6_learning_curve`: F6's panel b alone, drawn beside F4 in the report's Figure 2: dt-n0d0's macro accuracy with 95% CI at steps 0 (base), 100-300 (e-dt-steps) and 400, the longest-option rule dashed; 2.95 in wide and 2.7 in tall (F4's height), one panel, untitled | dt-n0d0, e-dt-steps, e-base | learning dynamics |

Each figure (and each panel of F5 and F6) is drawn only when its inputs exist; a skipped figure prints why. Panel
letters (a, b) appear only when a figure has more than one panel (`panel_letters`): F6 has both panels since
e-dt-steps was pulled (2026-12-22; before, it had only its sparsity panel and no letter), F6b has one and no letter.
Colours follow the entity in every figure (rules gray, base blue, released masks orange, our DT aqua, FFT yellow),
from a validated categorical palette; marks below 3:1 contrast always carry a row label or a value label. Point labels
(`place_labels`, F2): each label stays inside the axes, 1.5 pt (`LABEL_PAD`) clear of every other label, every other
point and every leader line, and off its own point; positions
next to the point come first, then farther ones (9 to 66 pt; from 16 pt, rings of 24 directions) drawn with a thin
leader line, which may not cross a label or another leader line and should not pass over another point or a
`keep_out` box (each counts as 60 pt more distance, `LEADER_OVER_POINT`) or cross a line drawn in the plot (F2's
dotted connectors: 48 pt more per line, `LEADER_CROSSING`); both are dislikes, not rules. Points whose markers
overlap share one label (`merge_overlapping`). Every position is measured once; the labels are placed one by one
and then moved one at a time to their best position given the others until none moves, for 64 label orders (data
order; then the labels left without a free position first, or a seeded shuffle), and the layout with the fewest
labels left overlapping, then the least overlap, then the least dislike is drawn. A label that finds no free
position is printed as a warning (none in the report's figures). Data files: `F1_reproduction.csv`,
`F2_gain_vs_longest.csv`,
`F3_transfer_matrix.csv`, `F3_own_minus_other.csv`, `F4_k_histogram.csv` (with `expected_shared_start` when the null
is usable and `expected_shared_start_scaled` when its scaled version is), `F5_noise_table[_t4].csv`,
`F5_final_sparsity[_t4].csv`, `F6_sparsity_steps.csv`, `F6_saved_masks.csv`, `F6_accuracy_steps.csv` (F6b plots the
same file as F6's panel b).

### Report numbers (`analysis.report_numbers` -> `figures/data/report_numbers.json` and `.md`)

Every number the report quotes, computed from the records and masks (never copied from another output file), with
the inputs it needs named when they are missing (`missing: <run>` in the JSON and the quantity tables, `not run
(<run>)` in the verdicts, the accuracy table and the P5 tables for runs not pulled yet). Sections: run status (every
run of the run list, A100 then T4, and any other folder: GPU, pulled, DONE, complete, categories covered); the
answer-length rules (seeds 0-2); the released-mask forensics (above: the k-histogram against independence,
pre-registered; overlaps and dispersion, descriptive; the expected Wanda core with its source
(`wanda_initially_deleted_expected[_detail]`); the core / rest dispersion split, the shared-start null and its version
scaled to the released masks (k-histogram, observed / expected, pairwise) with the overlaps outside our Wanda sets,
exploratory); macro accuracy of every record source under every scoring (exploratory scorings marked; partial
sources flagged, never a macro); each source's gain over the base model on the same GPU type and data; the verdicts;
the quantities behind P1-P7; the repeats; the initialisation variants (a summary table per GPU type, above, then each
variant minus dt-n0d0 on the same GPU, plain and option-only), the repeat floors and A100 minus T4 for the same
evaluation; dt-n0d0 over training steps; the DT runs (sparsity, transitions
with the prior, P5's tables per GPU type with each cell's and ratio's basis, the variant tables, and the exploratory
dispersion of mask parts, our masks vs the released ones, the same settings run twice and the shared-start null);
compute (trainable parameters: DT 268,435,456 mask logits, FFT 1,235,814,400 = the whole model with tied
embeddings, counted from `config.json`; GPU hours and peak memory per run, per method and GPU type, and in total per
GPU type, never adding A100 and T4 hours, from `run.json`'s per-task training and evaluation time, model loading
excluded; memory in GiB, 2^30 bytes, as `dmask` measures it); failure-case counts; last, the numbers added in review
(`analysis/review.py`, JSON `review`, exploratory unless an entry's basis says otherwise: BOS with minus without per
model, the 92 repeats' correct answers with McNemar tests, P3's Spearman with and without the repeats, the base model
minus chance, the PMI gains with and without the repeats, the failure cases' overlaps, categories, longest picks and
numeric-option split, the per-category final sparsity with its Spearman against the training-set size (a p at the
permutation floor reads as a bound, `p < 1e-4; 0 of 100,000 permutations as extreme`), the Wanda sets deleted at the
end, and the categories below, in and above P5's ranges; then, on all questions and without the 92 repeats (both arms
of a difference without them): the DT seed runs (dt-n0d0, dt-n1d0, dt-n0d1, dt-n2d2; dt-n0d0-rep listed as the exact
repeat, outside the spread) and FFT's (fft-lr3e-6-d0/d1/d2), each run's accuracy, its paired difference to the
reference run, and the mean and sample sd (n - 1) of the seeds; DT minus FFT per data seed and the mean of the three;
P4's other masks against the base model (per category, the mean of the 13 other masks' accuracies minus the base
model's, macro, with the within-category bootstrap) and the released masks' gain split into the repeats (gain minus
gain without them), the other masks minus the base model and the own mask minus the other masks (both without the
repeats) and a residual; dt-shufq, fft-shufq and fft-lr1e-5-d0 under the plain, option-only, summed and per-token PMI
scorings, minus the base model under the same scoring; and the correct answers on the 92 repeats of every record source
with plain records on the 14 categories (health / law; option-only where recorded; DT runs' mean final sparsity)).
The shared-start null is read from the
cache under `--out` (where the forensics step writes it); `python -m analysis.report_numbers` prints the runs pulled,
the partial ones, the runs not pulled yet, the null's status and every verdict.

**Verdicts.** One row per prediction clause: the threshold, its basis (labels above), the value, the verdict (`holds`
/ `fails`, the outcome the plan names, `reported`, or `not run (<what is missing>)`), and the same row without the 92
repeats (P1's comparisons with the paper stay on all questions). The checks are arithmetic; whether a prediction held
is for the report to argue, with the intervals. P5's overlap row needs the three cells of its pattern and reads `not
run (dt-n1d0)` until the second noise seed is pulled; the released-mask contrast (two ratios per GPU type) is listed
under it as exploratory. P5's sparsity rows take each run's ranges and basis from the plan (`sparsity_ranges`)
whether the run is pulled or not, so a run not pulled yet shows its threshold and `not run (<run>)`: "final sparsity
in a predicted range" (pre-registered) for sigma 0, sigma 0.005, sigma 0.02 and sharpness 1000; "final sparsity in
the released masks' range" (a check, not a P5 prediction) for dt-n0d0 and dt-n0d0-t4. Random positions and keep-all
have no predicted range and no row.

| prediction | quantities (report_numbers `predictions`) | threshold (analysis/plan.py) |
|---|---|---|
| P1 reproduction | released masks' and our dt-n0d0's macro accuracy vs 18.62 (dt-n0d0-t4 too); DT seeds' mean, sd, range; repeat minus original; base vs 10.37, FFT vs 16.97 | +-0.5 (released), +-1.5 (ours) |
| P2 format repair | (base+BOS - base) / (DT - base), for the released masks, dt-n0d0 and FFT (by analogy), with a percentile interval over the same resamples; the gain when both use BOS | >= 1/2 |
| P3 answer prior | (shufq - base) / (DT - base) for DT and FFT; gain on each length subset (characters, tokens) and the strictly-shorter share of the gain; the gain under summed PMI (reading added after results: gone if its CI includes 0 or lies below) and every other scoring (exploratory ones marked); Spearman(gain, longest-option rate); % choosing a longest option per scoring | >= 2/3 (shufq); < 1/3 (shorter subset) |
| P4 subject | transfer diagonal minus off-diagonal with CI; eval tasks whose CI is above / below 0 | reading: CI includes 0 -> task-agnostic, above 0 -> subject-specific |
| P5 noise | the A100 overlap cells and their Jaccard ratios; the T4 copies' cells; the released-mask cells and every ratio (exploratory); final sparsity of dt-nonoise, sigma 0.005, sigma 0.02, sharpness 1000 vs the ranges (and dt-n0d0 against the released masks' range; randpos and keep-all reported without a range), on each GPU type | see below |
| P6 prior | core only minus base; tail only and a random half minus the released masks; random positions minus base; Wanda vs random positions (dt-nonoise - dt-randpos, both sigma 0), paper init minus random positions / sigma 0; sigma 0 minus keep-all; on each GPU type | core: abs(difference) <= 1 |
| P7 DT vs FFT | dt-n0d0 - FFT lr 3e-6 (paper: 1.65); FFT lr 1e-5 - lr 3e-6; dt-n0d0 - FFT lr 1e-5; FFT data-seed spread | readings: gap reproduced if the CI lies above 0; closed at lr 1e-5 if that CI includes 0 or lies below |

P5's qualitative words and the ranges we drew for them before any result (F5b, `plan.PREDICTED_SPARSITY`, final
deleted %): noise-driven, "sigma=0 ends near the start (<= 0.2%)" -> at most 0.2; "sigma 0.005 ends at several %" -> at
least 2; "sigma 0.02 at ~0.3-0.4%" -> 0.3-0.4; "sharpness 1000 stays near the start" -> 0.184% +- 25% (0.138-0.230).
Signal-driven, "sigma=0 still ~0.8%" and "little dependence on sigma" -> the released masks' range, 0.75-0.99%. The
predictions made for an A100 run apply to its T4 copy. The expected start is 0.184% for the paper initialisation and
the two sigma variants (the code shifts by +-3 sigma, so the initial sparsity does not depend on sigma), 1/2048 =
0.049% for sigma = 0 and random positions, 0 for keep-all; the measured start (run.json `initial.sparsity`) is drawn
per run.

## Checks against the numbers given in the task

- Shortcut (seed 0, characters, mean of 14): random tie-break 19.97, first index 20.28, chance 11.28, strictly
  shorter 58.3%, unique longest 14.9%: reproduced with the dataset's answer index (pooled shares). With the authors'
  correctness rule, which every model accuracy uses, the two rules read 20.01 and 20.32.
- Released masks: each deletes 0.75-0.98% (measured 0.751-0.982%), k = 14: 127,669; k = 1: 8,451,581; k = 2:
  2,705,267; k = 3: 1,294,430; k = 4: 733,979; union 14,687,521 (5.47%): all reproduced exactly. The mean pairwise
  shared count is 587,130, not ~591k: it is fixed by the k-histogram (sum over k of C(k, 2) n_k / 91 = 587,130), so a
  value of 591k cannot go with the k-histogram above. The ratio to chance is 30.3x (ratio of means) or 30.5x (mean of
  ratios), not ~29x; it is measured against independence, not against a shared start (24.4x expected with dt-n0d0's
  rates, 25.7x with the rates scaled to the released masks; outside the Wanda sets 21.4x and 21.6x, against the
  released masks' 26.7x). Outside the core: 26.5x (26.8x mean of ratios), with chance over the positions the core
  leaves (26.6x when chance was counted over all positions).

## What is tested

Tested (`tests/analysis/`, pytest, CPU): the rules on hand-made questions (ties, duplicate options) and on the real
parquet (split and token lengths equal to `dmask.data`, the known values); Spearman, permutation test and bootstrap
(known correlations, determinism, pairing, per-category resampling, interval and MDE on known draws); choices, every
scoring (summed and per-token PMI, option-only), subsets, the repeat subsets and `--exclude` on synthetic records with
known answers; mask decoding equal to the authors' `load_mask` (including rows that are not byte-aligned), k-histogram
and overlaps equal to `dmask.masks`, dispersion and the noise table on masks built from known components; the
shared-start null on runs written by `dmask.init` and `dmask.masks.save` with known deletion probabilities (its
initial-mask regeneration, its expected k-histogram and overlaps, the cache; the null scaled to released masks:
each task's expected count outside its Wanda set equal to the released mask's, the Wanda-set part unchanged, factors
1 when scaled to the run's own masks; a cache computed with the released masks serving every caller); chance outside
excluded sets (complement sizes, the same set for both, different sets); the label placement (no label within
`LABEL_PAD` of another label or point, leader lines in a crowd, none crossing, on a synthetic crowd and on F2's
2026-12-21 values); the figures and report numbers on a
synthetic results tree that follows `docs/DESIGN.md` (records from `dmask.records.save`, masks from
`dmask.masks.save`, `summary.json` from `dmask.evaluate.summarize`, `run.json` and `history.jsonl` with
`dmask.train`'s keys) with A100 runs, their T4 copies and partial runs, on the forensics tree (every forensics number
in `report_numbers` equal to `analysis.forensics`'s, with its basis), on an empty tree (everything skipped or missing),
and on the real released masks (marked `slow`).

Checked on the pulled results (2026-12-21: the A100 chain 1 runs and the Kaggle T4 runs, including the sigma 0,
sigma 0.005 and sigma 0.02 variants on T4): the whole driver runs (N_BOOT=10000, about 13 minutes), every missing
entry names a run that has not been pulled, and the figures were looked at (F2's labels clear of the points, the
legend and the connectors, no two leader lines crossing, but two leader lines, physics and "business, other", cross
law's dotted connectors: a dislike, not a rule; larger `LEADER_CROSSING` values, tried on 2026-12-22, send other
leader lines through other markers instead: computer science's through history's diamond at 64-150 pt, chemistry's
through law's hollow circle at 200-300 pt; F4 with the scaled null; F5_noise_t4 with the three T4 variants; F6 with
one panel). The runs missing then arrived on 2026-12-22 (HPC exports 2 and 3, 18 runs: the other DT seeds and the
repeat, both question-shuffled runs, FFT's data seeds 1 and 2 and lr 1e-5, the six initialisation variants, the
transfer matrix and parts, e-dt-steps), and the driver was re-run with all 33 runs (N_BOOT=10000, 34 minutes;
`NOTES.md`). The T4 copies of random positions, keep-all, sharpness 1000 and the repeat ran on Kaggle but were not
pulled, so their T4 cells stay empty. Re-run `figures/make_figures.sh` after each pull and look at every figure before
quoting it.
