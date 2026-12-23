# Vendored: Deletion Tuning SFT code (unchanged)

These files are copied **unchanged** from the authors' repository
[agentic-learning-ai-lab/deleting-weights](https://github.com/agentic-learning-ai-lab/deleting-weights)
at commit `94f0340ebb574f95bb41d844165253a6785e215e` ("Add Deletion Tuning code"), under the MIT License (`LICENSE`,
copyright (c) 2026 agentic learning ai lab). Paper: Lu, Yang, Lasby, Pote, Ioannou, Ren, *Deletion Tuning*,
NeurIPS 2026, arXiv:2611.10866.

Only the supervised fine-tuning (SFT) part is vendored: `src/train_sft.py`, `src/evaluate_sft.py`, `src/sft_data.py`,
`src/wanda_calibration.py`, `src/apply_mask.py`, `src/learnable_sparsity/`, and `src/bbeh_tasks.py` /
`src/bbeh_eval.py` (imported by the SFT modules; BBEH itself is not used here).

Our code (`src/dmask/`) imports these modules (with `third_party/deleting_weights/src` on `PYTHONPATH`) and never edits
them; every behavioural difference from the authors' scripts is implemented and documented in `src/dmask/`.
