"""dmask: what does a learned Deletion Tuning mask learn? (NYU Deep Learning, Project 3)

We study Deletion Tuning (Lu et al., NeurIPS 2026, arXiv:2611.10866) in its SFT setting, Llama 3.2 1B Instruct on the
14 MMLU-Pro categories, with the authors' code (deleting-weights, MIT), vendored unchanged in
``third_party/deleting_weights`` and imported by these modules:

- ``paths``: default paths (``$DL3_DATA``), the 14 tasks, shared constants.
- ``data``: the authors' split from a local MMLU-Pro parquet, training sets, the four evaluation variants.
- ``records``: per-option evaluation records; accuracy exactly as the authors compute it; option-only and PMI scoring.
- ``evaluate``: the one evaluation engine and the eval-only CLI (``python -m dmask.evaluate``).
- ``masks``: mask I/O in the authors' format, mask transforms, mask statistics.
- ``init``: the initial mask logits (the paper's noisy Wanda prior and noise-free controls).
- ``train``: DT and FFT training with in-process evaluation (``python -m dmask.train``).
- ``smoke``: the GPU smoke test (``python -m dmask.smoke``).
- ``fetch`` and ``check_setup``: download and offline checks of the model, data and released masks.

The build contract is docs/DESIGN.md; the protocol and predictions are in docs/plan.md.
"""
