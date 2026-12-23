# Decisions, and what went wrong

Times are US Eastern, December 2026.

**Our own driver on the authors' code (Dec 21, 18:00).** We call their training, masking and data code without changes. Our driver adds: a training seed that is separate from the split seed, random init, controls, per-question results, and resuming.

**Fixed split, several training seeds (Dec 21, 18:00).** The authors' code uses one seed for both. A new seed would then also give new test questions. We fix the split at seed 0 and change only the training seed, so all runs are scored on the same questions.

**Random init through the authors' own prior (Dec 21, 18:00).** We replace the Wanda scores by random numbers and keep the rest. The number of chosen weights, the shift and the noise stay the same.

**Start sparsity levels 1/2048 to 1/8 (Dec 21, 18:00).** Chosen before any run. Lower levels make little sense, because the noise of the start values alone deletes about 0.13%.

**Nothing is selected on the test set.** All settings are the paper's, and we report every level that we ran.

**Correction: batch order (Dec 21, 22:30).** In our first random runs (`random_s0` to `s2`) the batches came in another order than in the Wanda runs with the same seed. Computing Wanda scores uses up one random number, and our version did not. We found it through the training losses (correlation 0.37 over the first 100 steps; two Wanda runs have 1.00). The code is fixed, a test covers it, and `randomp_s0` to `s2` are the reruns that we use.

**Controls and follow-up runs, with rules fixed before seeing data (Dec 21, 22:30).** "Differs" means more than 2 standard errors, without duplicates.
- Fine-tuning seeds 1 and 2. Below 2 SE we write "no difference found", not "equal".
- Start masks without training. If they score like the base model, the gain comes from training.
- Trained masks with shuffled positions, same count per layer. If they score like the base model, it matters which weights are deleted.
- Random init at 1/32 and 1/8. If random is worse at 1/8, the start matters once many weights start deleted.
- Transfer of the `wanda_s0` masks to all categories. Other categories keep at least 2/3 of the gain: mostly generic. At most 1/3: mostly specific. Between: mixed.

**Third seed at 1/8 (Dec 22, 00:08).** Two seeds showed a gap between random and Wanda. We added a third for both and decided before the run to report it in any case.

**Training length (Dec 22, 16:20).** Our plan had this from the start, and the first notebook had only one seed at 50 and 100 steps. We ran 100 and 200 steps with three seeds, and did the same for full fine-tuning, so that both methods can be compared at the same budget. Fixed before the runs: duplicates removed, paired gaps, a gap counts as a difference above 2 total SE, all 12 runs are reported.

**Not done:** retraining without the duplicates (leaving them out of the test set answers the question), a third seed for the levels between 1/512 and 1/32, a LoRA baseline, and a test of forgetting.
