"""The paper's values and the pre-registered numbers of docs/plan.md (P1-P7), in one place.

Each constant quotes the plan. Where its wording is qualitative ("near the start", "several %"), the number is our
reading of it, written down before any result arrived (docs/analysis.md lists them); the report quotes the plan's
words next to them. ``figures`` draws these ranges and ``report_numbers`` checks the results against them. Three
predictions had no number to check against (P3's "gain gone under PMI", P4, P7); their readings were added after the
first GPU results and are marked so (``READINGS_AFTER_RESULTS``). Predictions made for an A100 run name apply to its
Kaggle T4 copy too (``predicted_sparsity`` strips the ``-t4`` suffix).
"""

# Paper, Table 5: Llama 3.2 1B Instruct, MMLU-Pro SFT, mean accuracy over the 14 categories (%).
PAPER_TABLE5 = {"base": 10.37, "fft": 16.97, "dt": 18.62}
PAPER_DT_FFT_GAP = round(PAPER_TABLE5["dt"] - PAPER_TABLE5["fft"], 2)  # 1.65 points (P7)

# P1 "authors' masks 18.62 +- 0.5; our DT (noise 0, data 0) within +-1.5 of 18.62".
P1_AUTHORS_TOLERANCE = 0.5
P1_DT_TOLERANCE = 1.5
# P2 "if base with BOS closes >= 1/2 of DT's gain over base, most of the gain is format repair".
P2_FORMAT_FRACTION = 1 / 2
# P3 "question-shuffled DT recovering >= 2/3 of DT's gain -> the gain is mainly question-independent";
# "gain on the 'strictly shorter than the longest' subset < 1/3 of the overall gain -> length shortcut".
P3_SHUFQ_FRACTION = 2 / 3
P3_SHORTER_FRACTION = 1 / 3
# P6 "the k=14 core alone ~ base (+-1)".
P6_CORE_TOLERANCE = 1.0

# Sparsity, in % of the gate_proj weights (16 layers of 8192 x 2048).
INITIAL_SPARSITY = 0.184  # paper initialisation, expected: eta * Phi(3) + (1 - eta) * Phi(-3), eta = 1/2048
WANDA_SPARSITY = 100 / 2048  # the Wanda set alone (sigma = 0 variants start here; keep-all starts at 0)
RELEASED_RANGE = (0.75, 0.99)  # each of the 14 released masks: 0.751-0.982% (analysis.forensics), rounded outward

# P5 final sparsity, (low, high) in %, None = open. docs/plan.md:
#   noise-driven:  "sigma=0 ends near the start (<= 0.2%)"; "sigma 0.005 ends at several %" (read as >= 2%);
#                  "sigma 0.02 at ~0.3-0.4%"; "sharpness 1000 stays near the start" (read as 0.184% +- 25%);
#   signal-driven: "sigma=0 still ~0.8%"; "little dependence on sigma" (both read as the released masks' range,
#                  0.75-0.99%).
PREDICTED_SPARSITY = {
    "dt-nonoise": {"noise-driven": (None, 0.2), "signal-driven": RELEASED_RANGE},
    "dt-sigma0.005": {"noise-driven": (2.0, None), "signal-driven": RELEASED_RANGE},
    "dt-sigma0.02": {"noise-driven": (0.3, 0.4), "signal-driven": RELEASED_RANGE},
    "dt-sharp1000": {"noise-driven": (0.75 * INITIAL_SPARSITY, 1.25 * INITIAL_SPARSITY)},
}

# Readings added on 2026-12-21, after the first GPU results (Kaggle T4, then A100 chain 1), so that report_numbers
# can print a verdict for every prediction. They are NOT pre-registered: each verdict quotes the plan's words, and
# the report says that these readings came after the first results.
#   P3 "DT's gain gone under PMI scoring": gone = the 95% interval of the gain under (summed) PMI includes 0 or lies
#      below it.
#   P4 "~ 0 -> task-agnostic; > 0 -> subject-specific" (the plan names the paired bootstrap CI): the interval of
#      diagonal minus off-diagonal includes 0 -> task-agnostic; lies above 0 -> subject-specific.
#   P7 "the paper's 1.65-point gap": reproduced = the interval of dt-n0d0 minus FFT (lr 3e-6) lies above 0 (whether
#      it contains 1.65 is reported next to it); "if FFT at lr 1e-5 closes it": closed = the interval of dt-n0d0
#      minus FFT (lr 1e-5) includes 0 or lies below it.
READINGS_AFTER_RESULTS = {
    "P3_pmi": "gain under summed PMI gone: its 95% CI includes 0 or lies below 0",
    "P4": "95% CI of diagonal minus off-diagonal: includes 0 -> task-agnostic; above 0 -> subject-specific",
    "P7_gap": "gap reproduced: the 95% CI of dt-n0d0 minus FFT (lr 3e-6) lies above 0",
    "P7_closed": "closed at lr 1e-5: the 95% CI of dt-n0d0 minus FFT (lr 1e-5) includes 0 or lies below 0",
}

# Trainable parameters. DT learns one logit per gate_proj weight; FFT trains the whole model (embeddings tied).
DT_TRAINABLE = 16 * 8192 * 2048  # 268,435,456
LLAMA_3_2_1B = 1_235_814_400


def llama_parameters(config: dict) -> int:
    """Return the parameter count of a Llama model from its ``config.json`` (tied embeddings counted once)."""
    hidden, inter, layers = config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]
    head_dim = config.get("head_dim") or hidden // config["num_attention_heads"]
    kv = config["num_key_value_heads"] * head_dim
    attention = 2 * hidden * hidden + 2 * hidden * kv
    per_layer = attention + 3 * hidden * inter + 2 * hidden
    embeddings = config["vocab_size"] * hidden * (1 if config.get("tie_word_embeddings") else 2)
    return embeddings + layers * per_layer + hidden


def predicted_sparsity(run: str) -> dict:
    """Return P5's predicted final-sparsity ranges of a DT run, looked up by its A100 name (``-t4`` stripped)."""
    return PREDICTED_SPARSITY.get(run.removesuffix("-t4"), {})


def in_range(value: float, bounds: tuple) -> bool:
    """Return whether a value lies in a (low, high) range whose ends may be None (open)."""
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)
