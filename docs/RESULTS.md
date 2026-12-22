# Results and failure analysis (final, Dec 22, 2026)
46 full runs, all in `results/runs` and listed in `RUNS.md`. Sections 1, 3, 5 and 6 come from `src/analyze.py` (`results/analysis.json`), section 2 also from `checks/clean_subset.py` and `checks/near_twins.py`, section 4 from `src/mask_stats.py` (`results/mask_stats.json`). Every score was recounted from the saved answers (`checks/rebuild_scores.py`).

**All shares of weights are shares of the `gate_proj` weights**, the only ones that are masked: 268 million of 1.24 billion. 1/8 of them is about 2.7% of the model. The 1% that a trained mask deletes is about 0.2% of the model.

 Split: authors' seed 0, 3,014 test questions, 14 categories. "Clean" leaves out 96 duplicated questions (section 2). SE = question noise and seed noise together where we have seeds. "Difference" = more than 2 SE.

## 1. Main table (mean of 14 categories, %)
| Method | Seeds | All | Clean | On the 96 duplicates | Paper |
|---|---|---|---|---|---|
| Base model | | 10.32 | 10.24 | 11.5 | 10.37 |
| Start mask, no training (Wanda / random) | | 10.32 / 10.38 | 10.26 / 10.33 | 11.5 / 11.5 | |
| Trained mask, positions shuffled (Wanda / random) | | 10.27 / 10.22 | 10.20 / 10.12 | 10.4 / 11.5 | |
| Full fine-tuning | 3 | 18.68 | 16.27 | 98.3 | 16.97 |
| DT, Wanda start | 3 | 19.00 | 16.86 | 88.2 | 18.62 |
| DT, random start | 3 | 19.13 | 16.98 | 88.5 | |
| DT, Wanda start, 1/8 | 3 | 19.03 | 16.89 | 88.2 | |
| DT, random start, 1/8 | 3 | 17.14 | 15.00 | 88.9 | |
| Released masks | | 19.46 | 17.28 | 88.5 | 18.62 |

Guessing: 11.3. Always picking the longest option: 20.4 clean, 3.6 points above DT (SE 1.0).

## 2. Duplicates
96 test questions (46 health, 46 law, 3 physics, 1 business) have a twin in the training part: same text and same right answer, apart from case and punctuation. The twins are in MMLU-Pro, and the authors' random split separates them. They add about 2 points to every trained model. Clean gain of DT over base: 6.6 points, not 8.7. DT gets fewer of them right than fine-tuning (-10.1, SE 2.6). The released masks show the same pattern, so the published score very likely includes the effect. Training loss by pass over the data (2.32, 1.12, 0.49, 0.07; later passes come from small categories only) fits memorization.

"Clean" is still a little optimistic. Another 138 test questions share at least 80% of their words with a training question, mostly with a different answer (`checks/near_twins.py`). DT gets 25.4% of them right, the base model 7.2%. Without them too, the gain is 5.9 points, and random at 1/8 is still about 2 points below Wanda.

## 3. Comparisons (clean, paired)
| Question | Gap | SE | Per seed | Reading |
|---|---|---|---|---|
| DT minus fine-tuning | +0.59 | 0.47 | +0.27, +0.71, +0.78 | no difference found |
| Random minus Wanda, 1/2048 | +0.13 | 0.23 | -0.14, +0.04, +0.48 | no difference found (weak test: only 0.05% of the weights are chosen) |
| Random minus Wanda, 1/32 (2 seeds) | +0.03 | 0.34 | +0.10, -0.03 | no difference found; up to about 0.7 is possible |
| **Random minus Wanda, 1/8** | **-1.89** | **0.43** | -1.61, -1.81, -2.26 | **random is worse** |
| Wanda 1/512, 1/128, 1/32, 1/8 minus 1/2048 | -0.25, +0.01, 0.00, +0.03 | 0.15 to 0.24 | | no difference found |
| Untrained start masks minus base | -0.65 to +0.09 | 0.16 to 0.47 | | no difference: the gain needs training |
| Shuffled masks minus base | -0.04, -0.12 | 0.22, 0.25 | | the gain is gone: which weights are deleted matters, not the count per layer |

On all questions, DT minus fine-tuning is +0.31 (question SE 0.43). The paper's lead is 1.65. We do not see that lead.

## 4. What the masks look like (`src/mask_stats.py`, `results/mask_stats.json`)
Overlap = Jaccard of the deleted weights, mean of 14 categories. About 0.005 would be chance.
- Same seed, Wanda against random start (1/2048): 0.79 to 0.80. The start choice hardly changes the final mask at this level.
- Same logit noise, other batch order (wanda_s0 against the old random_s0): 0.36 (`checks/compare_runs.py`).
- Other seed (other noise and batches): 0.05 (Wanda), 0.02 (random). The scores are the same.
- So very different masks reach the same score. The final mask depends on the random start values and on the data order. We cannot say which of the two matters more, because no run changes only the noise.
- Training undoes 27% of the start deletions at 1/2048 and 1.2% at 1/8. In absolute terms that is more at 1/8 (0.15% of the weights against 0.05%). New deletions: 0.73 to 0.83% of the weights at both levels.
- Why random 1/8 hurts is open. Hypothesis: random deletion removes important weights, and 400 steps do not bring them back. Its training loss is higher from start to end (2.50 against 2.36 in the first 100 steps, 0.69 against 0.65 in the last 100), so it also fits the training data worse. Memorization is not hurt (duplicates +0.7, SE 1.3). The untrained masks cannot show the damage, because the base model already scores at chance.

## 5. Transfer: is a mask specific to its category? (wanda_s0 masks, 14 x 14)
Own category 16.80, other categories 12.60, base 10.24. A mask keeps 36% of its gain on other categories (95% bootstrap 25 to 47%). By our rule fixed in advance (at most 1/3 specific, at least 2/3 generic) this is **mixed**: about a third is generic, the rest is tied to the category. Health and math profit from almost every mask; biology, chemistry, economics and engineering profit only from their own.

## 6. Where it fails (six DT runs, clean, 2,918 questions)
- 76.9% of the questions are wrong in all 6 runs, 11.8% are right in all of them.
- wanda_s0 loses 121 of the 297 questions that the base model had right and gains 316 of 2,621.
- The right answer is ranked first for 16.8% of the questions and is in the top three for 39.1%.
- The loss margin is a weak confidence score: 24.9% right in the most confident quarter, 12.5 to 15.8% in the others.
- Every trained model scores below the longest-option rule, and none of them uses it (12.7% of the picks of wanda_s0 are the longest option, chance 11.1%, base model 16.6%).

## 7. Limits
One model, one benchmark, one split. Two seeds for the levels between 1/512 and 1/32. One shuffle per mask. The transfer interval (25 to 47%) crosses our 1/3 threshold. No LoRA baseline. Forgetting, a main claim of the paper, is not measured. SE for a single category is 2 to 4 points.

## 8. Training length (12 runs, Dec 22)
| Steps | DT clean | Fine-tuning clean | Gap (total SE) | Per seed | Duplicates DT / FT | Deleted at the end |
|---|---|---|---|---|---|---|
| 100 | 13.97 | 14.90 | -0.93 (0.46) | -1.29, -1.12, -0.39 | 37.2 / 49.0 | 0.45% |
| 200 | 15.30 | 16.46 | -1.16 (0.52) | -0.58, -1.36, -1.56 | 58.3 / 79.5 | 0.64% |
| 400 | 16.86 | 16.27 | +0.59 (0.47) | +0.27, +0.71, +0.78 | 88.2 / 98.3 | 0.97% |

- By our 2 SE rule fine-tuning is ahead at 100 steps (only just) and at 200 steps; at 400 steps no difference. The gap moves by +1.52 from 100 to 400 steps (total SE 0.58, seeds +1.57, +1.83, +1.17).
- 200 to 400 steps on unseen questions: fine-tuning -0.20 (SE 0.57), DT +1.56 (SE 0.43).
- **At about equal training time there is no difference** (added later, not planned in advance): DT 200 steps (9.9 min) minus fine-tuning 100 (9.7 min) +0.40 (SE 0.48); DT 400 (17.4 min) minus fine-tuning 200 (15.1 min) +0.39 (SE 0.48).
- Without the 138 near-copies too: gap at 100 steps -0.75 (SE 0.46, no longer a difference), at 200 -1.09 (0.54), at 400 +0.75 (0.49).
- Limits: the authors' schedules follow the step count, so a short run is not a snapshot of a long one. No run is longer than 400 steps.
