# What shapes a deletion mask?

NYU Deep Learning, Fall 2026, Project 3. Team Overfitting101: George Gideon (gs4602), Tarun Kamal (tk3701), Bhagyashree Patil (bap9622).

[Deletion Tuning](https://arxiv.org/abs/2611.10866) (Lu et al., NeurIPS 2026) fine-tunes an LLM by deleting a small share of its weights and changing nothing else. The mask covers one matrix per transformer block, the gate projection of the MLP. In Llama-3.2-1B these are 268 million of 1.24 billion weights. **All shares below are shares of these gate weights**: 1/8 of them is about 2.7% of the model, and the roughly 1% that a trained mask deletes is about 0.2% of the model. We reproduce its supervised result for Llama-3.2-1B-Instruct on MMLU-Pro, and then ask what shapes the learned mask: which weights are deleted before training starts, how many, and how long we train. We also compare it with full fine-tuning at the same number of steps.

The report (`report/main.pdf`) is added when it is final. To look at the results without a GPU, open [notebooks/results.ipynb](notebooks/results.ipynb).

## Results

| Method | Seeds | All test questions | Without duplicates (SE) | Paper |
|---|---|---|---|---|
| Base model | 1 | 10.32 | 10.24 (0.60) | 10.37 |
| Start mask, no training | 1 | 10.32 | 10.26 (0.60) |  |
| Trained mask, positions shuffled | 1 | 10.27 | 10.20 (0.60) |  |
| Full fine-tuning | 3 | 18.68 | 16.27 (0.64) | 16.97 |
| Deletion Tuning, Wanda start (paper setting) | 3 | 19.00 | 16.86 (0.69) | 18.62 |
| Deletion Tuning, random start | 3 | 19.13 | 16.98 (0.69) |  |
| Deletion Tuning, Wanda start, 1/8 chosen | 3 | 19.03 | 16.89 (0.69) |  |
| Deletion Tuning, random start, 1/8 chosen | 3 | 17.14 | 15.00 (0.61) |  |
| Full fine-tuning, 100 steps | 3 | 15.93 | 14.90 (0.65) |  |
| Deletion Tuning, 100 steps | 3 | 14.66 | 13.97 (0.65) |  |
| Full fine-tuning, 200 steps | 3 | 18.36 | 16.46 (0.67) |  |
| Deletion Tuning, 200 steps | 3 | 16.59 | 15.30 (0.68) |  |
| Authors' released masks | 1 | 19.46 | 17.28 (0.76) | 18.62 |

Accuracy is the mean of the 14 MMLU-Pro categories, in percent. "Without duplicates" leaves out 96 test questions that also sit in the training part (same question and answer, apart from case and punctuation). The paper column was measured on all questions, so compare it with "All test questions". They come from MMLU-Pro itself, and the authors' random split separates the copies. SE is the standard error over test questions.

What we found, on the questions without duplicates:

- The training is what helps. Start masks that were never trained score like the base model.
- Which weights are deleted matters. Move the deletions of a trained mask to random places, keep the count per layer, and the gain is gone.
- At the paper's setting we find no difference between a Wanda start and a random start. If 1/8 of the weights is chosen to start deleted, random is worse by 1.9 points (SE 0.43).
- Against full fine-tuning, the answer depends on the training length. Fine-tuning is ahead by 0.9 points (SE 0.46) after 100 steps and 1.2 points (SE 0.52) after 200. After 400 steps, the paper's length, we find no difference (the gap is 0.6 points (SE 0.47)). A fine-tuning step takes about 50% longer, and at about equal training time we find no difference either.
- The absolute numbers are low. A rule that always picks the longest option gets 20.4%, more than any model here.

## Setup

You need Linux, an NVIDIA GPU with about 40 GB (we used one A100 40GB), [uv](https://docs.astral.sh/uv/), and a Hugging Face account that has accepted [Meta's licence](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).

```bash
hf auth login            # a read token is enough
bash scripts/setup.sh    # clones the authors' code at 94f0340, makes env/, downloads model, data and released masks
```

Main versions (all packages are in `environment_versions.txt`): Python 3.10, torch 2.7.1 (CUDA 12.6), transformers 4.51.3, accelerate 1.13.0, datasets 4.8.2.

## Run the experiments

```bash
bash scripts/run_all.sh smoke      # about 5 min, do this first
bash scripts/run_all.sh main       # base, released masks, Wanda, random, full fine-tuning (3 seeds each)
bash scripts/run_all.sh sparsity   # start sparsity 1/512 to 1/8, Wanda and random
bash scripts/run_all.sh controls   # untrained masks, shuffled masks, 14 x 14 transfer, mask overlap
bash scripts/run_all.sh length     # 100 and 200 training steps, both methods
RUNS_DIR=rerun/runs python src/analyze.py       # the same analysis on your rerun
RUNS_DIR=rerun/runs python src/make_figures.py
```

Reruns go to `rerun/`. Our saved results in `results/` are not touched.

On one A100, a Deletion Tuning run takes about 21 minutes for all 14 categories, a fine-tuning run about 32, and scoring alone about 4. A stopped run picks up at the first category without a result file. One single run looks like this:

```bash
PYTHONPATH=deleting-weights/src env/bin/python src/run_dt.py --run wanda_s0 --out runs --method dt --init wanda --train_seed 0
```

## Rebuild the tables and figures (no GPU)

```bash
pip install -r requirements_analysis.txt
python checks/rebuild_scores.py results/runs   # recompute every score from the saved answers
python checks/clean_subset.py                  # find the duplicates (downloads MMLU-Pro)
python checks/near_twins.py                    # find near-copies as well
python checks/pick_examples.py                 # the example questions of the report
python src/analyze.py                          # all numbers: results/analysis.json
python src/make_figures.py                     # figures/
python src/make_numbers.py                     # the numbers used in the report
```

## What is where

| Path | Content |
|---|---|
| `src/run_dt.py` | trains and scores one condition on all 14 categories, on top of the authors' unchanged code |
| `src/transfer.py`, `src/mask_stats.py` | score each mask on every other category; compare masks with each other and with their start |
| `src/analyze.py`, `make_figures.py`, `make_numbers.py`, `make_notebook.py` | analysis |
| `checks/test_run_dt.py` | end-to-end test on a tiny random Llama, on CPU: determinism, equal start sparsity, equal batches, our scorer against the authors', resume, memory |
| `checks/clean_subset.py`, `near_twins.py`, `rebuild_scores.py`, `pick_examples.py` | duplicates, near-copies, score recount, example questions |
| `results/runs/<run>/<category>.json` | per run and category: accuracy, deleted share, loss curve, and for every test question the options, losses and pick |
| `results/logs/` | raw logs of the runs |
| `docs/RESULTS.md`, `RUNS.md`, `DECISIONS.md` | all results with their errors; every run; the choices we made and what went wrong |
| `hpc/` | the job files as they ran on NYU HPC |
| `report/` | LaTeX source and PDF |

Run names: `wanda_s0` is the paper's setting with training seed 0. `sp8` means that 1/8 of the weights is chosen to start deleted, `st100` that the run has 100 training steps instead of 400. `randomp` is random init with the same batches as Wanda. `random_s*` is an earlier version whose batch order differed from Wanda's; we keep it for the record, and it gives the same answer.

The trained masks (about 4 MB per category) are not in the repo. They can be rebuilt with the commands above.

## Protocol

- Data: the MMLU-Pro `test` file (12,032 questions). The authors' split with seed 0 puts 25% of each category in the test set (3,014 questions) and the rest in training. All runs use the same split. Training seeds are 0, 1 and 2.
- Hyperparameters are the paper's: 400 steps per category (100 and 200 in the training-length runs), batch 4, learning rate 5e-4 (3e-6 for full fine-tuning), sharpness 100 to 1000, regularizer 1e-5, start sparsity 1/2048.
- We select nothing on the test set. Every setting that we ran is reported.

## Credits

The method, the training code and the released masks are by [Lu et al.](https://github.com/agentic-learning-ai-lab/deleting-weights) (MIT licence).

This project started from `Deletion_Tuning_Final.ipynb` by Bhagyashree Patil (results in `outputs/`). It set the plan and has the first runs: 5 categories, 50 to 100 steps. The scripts here build on it with longer runs. One thing to know when you compare the two: in the notebook, the random-start runs use the Wanda start, because the authors' decorator kept the patch from reaching the training code. For random starts, use the numbers in `results/`.

