# Runs

46 full runs (14 categories, 3,014 test questions each) on NVIDIA A100 40GB GPUs of NYU HPC, Dec 21 and 22, 2026. Authors' code at `94f0340`. Split seed 0 for all. Each run has a folder in `results/runs/` with its config, and the raw logs are in `results/logs/`. Accuracy is the mean of the 14 categories in percent. "Clean" leaves out the 96 duplicated test questions.

| Run | Flags of `src/run_dt.py` | Training seed | Accuracy | Clean | Minutes | Note |
|---|---|---|---|---|---|---|
| `base` | `--method base` | 0 | 10.32 | 10.24 | 3 |  |
| `fft_s0` | `--method fft` | 0 | 18.96 | 16.52 | 33 |  |
| `fft_s1` | `--method fft` | 1 | 18.53 | 16.13 | 32 |  |
| `fft_s2` | `--method fft` | 2 | 18.55 | 16.15 | 33 |  |
| `fft_st100_s0` | `--method fft --steps 100` | 0 | 16.05 | 15.06 | 16 |  |
| `fft_st100_s1` | `--method fft --steps 100` | 1 | 16.24 | 15.12 | 16 |  |
| `fft_st100_s2` | `--method fft --steps 100` | 2 | 15.50 | 14.53 | 16 |  |
| `fft_st200_s0` | `--method fft --steps 200` | 0 | 17.89 | 16.05 | 22 |  |
| `fft_st200_s1` | `--method fft --steps 200` | 1 | 18.19 | 16.35 | 21 |  |
| `fft_st200_s2` | `--method fft --steps 200` | 2 | 18.98 | 17.00 | 22 |  |
| `random_s0` | `--method dt --init random --init_sparsity 1/2048` | 0 | 18.77 | 16.60 | 20 | older version: other batch order than Wanda, not used in the comparisons |
| `random_s1` | `--method dt --init random --init_sparsity 1/2048` | 1 | 19.17 | 16.86 | 20 | older version: other batch order than Wanda, not used in the comparisons |
| `random_s2` | `--method dt --init random --init_sparsity 1/2048` | 2 | 19.05 | 16.80 | 20 | older version: other batch order than Wanda, not used in the comparisons |
| `random_sp32_s0` | `--method dt --init random --init_sparsity 1/32` | 0 | 19.18 | 17.09 | 20 |  |
| `random_sp32_s1` | `--method dt --init random --init_sparsity 1/32` | 1 | 18.75 | 16.62 | 20 |  |
| `random_sp8_s0` | `--method dt --init random --init_sparsity 1/8` | 0 | 17.55 | 15.38 | 20 |  |
| `random_sp8_s1` | `--method dt --init random --init_sparsity 1/8` | 1 | 17.18 | 15.01 | 20 |  |
| `random_sp8_s2` | `--method dt --init random --init_sparsity 1/8` | 2 | 16.69 | 14.59 | 20 |  |
| `randomp_s0` | `--method dt --init random --init_sparsity 1/2048` | 0 | 18.85 | 16.65 | 20 |  |
| `randomp_s1` | `--method dt --init random --init_sparsity 1/2048` | 1 | 19.01 | 16.88 | 20 |  |
| `randomp_s2` | `--method dt --init random --init_sparsity 1/2048` | 2 | 19.54 | 17.41 | 20 |  |
| `released` | `--method released` | 0 | 19.46 | 17.28 | 3 |  |
| `shuffled_randomp_s0` | `--method released --shuffle_masks` | 0 | 10.22 | 10.12 | 6 |  |
| `shuffled_wanda_s0` | `--method released --shuffle_masks` | 0 | 10.27 | 10.20 | 7 |  |
| `untrained_random` | `--method dt --init random --init_sparsity 1/2048 --steps 0` | 0 | 10.38 | 10.33 | 5 |  |
| `untrained_random_sp8` | `--method dt --init random --init_sparsity 1/8 --steps 0` | 0 | 9.47 | 9.59 | 6 |  |
| `untrained_wanda` | `--method dt --init wanda --init_sparsity 1/2048 --steps 0` | 0 | 10.32 | 10.26 | 6 |  |
| `untrained_wanda_sp8` | `--method dt --init wanda --init_sparsity 1/8 --steps 0` | 0 | 10.00 | 9.98 | 6 |  |
| `wanda_s0` | `--method dt --init wanda --init_sparsity 1/2048` | 0 | 18.99 | 16.80 | 21 |  |
| `wanda_s1` | `--method dt --init wanda --init_sparsity 1/2048` | 1 | 18.94 | 16.85 | 21 |  |
| `wanda_s2` | `--method dt --init wanda --init_sparsity 1/2048` | 2 | 19.07 | 16.93 | 21 |  |
| `wanda_sp128_s0` | `--method dt --init wanda --init_sparsity 1/128` | 0 | 19.20 | 16.99 | 21 |  |
| `wanda_sp128_s1` | `--method dt --init wanda --init_sparsity 1/128` | 1 | 18.82 | 16.67 | 21 |  |
| `wanda_sp32_s0` | `--method dt --init wanda --init_sparsity 1/32` | 0 | 19.20 | 16.99 | 21 |  |
| `wanda_sp32_s1` | `--method dt --init wanda --init_sparsity 1/32` | 1 | 18.79 | 16.65 | 21 |  |
| `wanda_sp512_s0` | `--method dt --init wanda --init_sparsity 1/512` | 0 | 18.71 | 16.48 | 21 |  |
| `wanda_sp512_s1` | `--method dt --init wanda --init_sparsity 1/512` | 1 | 18.78 | 16.66 | 21 |  |
| `wanda_sp8_s0` | `--method dt --init wanda --init_sparsity 1/8` | 0 | 19.22 | 16.99 | 21 |  |
| `wanda_sp8_s1` | `--method dt --init wanda --init_sparsity 1/8` | 1 | 18.94 | 16.82 | 21 |  |
| `wanda_sp8_s2` | `--method dt --init wanda --init_sparsity 1/8` | 2 | 18.93 | 16.85 | 21 |  |
| `wanda_st100_s0` | `--method dt --init wanda --init_sparsity 1/2048 --steps 100` | 0 | 14.47 | 13.77 | 10 |  |
| `wanda_st100_s1` | `--method dt --init wanda --init_sparsity 1/2048 --steps 100` | 1 | 14.63 | 14.00 | 10 |  |
| `wanda_st100_s2` | `--method dt --init wanda --init_sparsity 1/2048 --steps 100` | 2 | 14.88 | 14.14 | 10 |  |
| `wanda_st200_s0` | `--method dt --init wanda --init_sparsity 1/2048 --steps 200` | 0 | 16.73 | 15.47 | 13 |  |
| `wanda_st200_s1` | `--method dt --init wanda --init_sparsity 1/2048 --steps 200` | 1 | 16.33 | 14.99 | 13 |  |
| `wanda_st200_s2` | `--method dt --init wanda --init_sparsity 1/2048 --steps 200` | 2 | 16.73 | 15.44 | 13 |  |

Also: `results/transfer/wanda_s0` (`src/transfer.py`, the `wanda_s0` masks on all 14 categories) and `results/mask_stats.json` (`src/mask_stats.py`).

Five early runs stopped at the fifth category, because the driver kept old models in GPU memory. They continued from there after the fix. Their first logs are in `results/logs/oom/`. The fix does not touch training or scoring, and a test now covers it.
