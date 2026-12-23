"""Mask forensics: what the released and our learned deletion masks delete, computed on bit-packed masks.

Masks are read layer by layer from the authors' file format (deleting-weights, MIT,
``learnable_sparsity/sparse_linear.py`` ``compress_mask``: per weight matrix its shape and the zstd-compressed
``np.packbits`` of the flattened KEEP mask) and held as packed DELETION bits: one row of ``ceil(cols / 8)`` bytes per
output neuron (a row of gate_proj is one intermediate neuron), padding bits 0. Counts use ``np.bitwise_count``; no
mask is ever unpacked whole, so a pass over 14 masks holds about 30 MB per layer. tests/analysis checks the decoding
against the authors' ``apply_mask.load_mask``.

Runs are found by name under the runs root: the A100 runs (``dt-n0d0``, ...; scripts/hpc/runs.sh) and their Kaggle T4
copies, named with a ``-t4`` suffix (``dt-n0d0-t4``, ...; ``split_run``). Every per-run analysis takes any run name;
the P5 tables compare the runs of one GPU type (one suffix) and never mix the two. A run may be partial (fewer than 14
tasks, e.g. a kernel stopped by its time limit): every table says how many tasks it covers, and two runs are compared
only on the tasks both have.

Analyses (docs/analysis.md maps them to the predictions):

- ``mask_summary``: deleted fraction overall and per layer.
- ``neuron_stats``: deletions per neuron (row) and per input feature (column) against a binomial with the layer's
  rate (dispersion = observed variance / binomial variance; 1 if deletions were uniform within the layer);
  ``dispersion`` averages it over layers and masks. Applied to parts of masks (``Difference``): the released masks'
  k = M core and each mask minus the core; for our runs the Wanda set, the final mask outside it, the initial noise
  deletions (i.i.d., so about 1: a check of the statistic) and the newly deleted weights. Whole masks concentrate in a
  few input features because of the Wanda core (the Wanda score |W_ij| * ||X_j|| ranks whole input features low);
  what training adds is read from the parts outside the core or the Wanda set.
- ``k_histogram``: over a set of masks, how many masks delete each weight, against the expectation if the masks
  deleted independently at their own per-layer rates (a Poisson-binomial per layer; the pre-registered null); the
  core (deleted by all) and the union.
- ``shared_start_null`` (exploratory): the k-histogram and pairwise overlaps expected if M masks share one start, as
  every task of a run does, and delete independently given their initial logits; P(final deleted | standardised
  initial logit z), inside and outside the Wanda set, is measured on one of our runs, whose initial logits are
  regenerated exactly from its run.json (``initial_noise``; the regenerated initial mask is checked bit by bit).
  Its ``scaled`` part sets each task's rate outside its Wanda set to the released mask's (the null drawn next to the
  released masks, which delete less than our run).
- ``overlaps``: pairwise intersection, union, Jaccard index, and intersection over chance (chance = sum over layers
  of |A_l| |B_l| / n_l), optionally outside a set of excluded weights (e.g. each mask's own Wanda set; chance then
  places each mask's remaining deletions uniformly on the positions its exclusion leaves: ``chance_intersection``).
- ``run_transitions``: for a DT run, each task's final mask against its initial mask (``masks_init``), its Wanda set
  (``masks_wanda``: the real Wanda deletions, saved for every init) and its prior set (what the init shifted down:
  the Wanda set, the random positions of ``random_pos``, nothing for ``keep_all``): kept, newly deleted, restored.
- ``noise_table``: P5's overlaps of final deletions outside the Wanda sets between runs that share or differ in task
  and noise seed (``dt-n0d0``, ``dt-n0d0-rep``, ``dt-n1d0``, ``dt-n0d1`` of one GPU type; DESIGN.md section 9), and
  ``released_vs_run``: one of our runs against the released masks (another noise draw).
- ``variant_table``: the initialisation variants of one GPU type against its dt-n0d0 and repeat, and P5's
  pre-registered sparsity ranges (``analysis.plan``).
- ``gpu_comparison``: the same settings on two GPU types (A100 vs T4).
- ``step_sparsity``: a DT run's deleted fraction at step 0 (initial mask), at the saved steps and at the end.

The pre-registered analyses (docs/plan.md) keep their definitions: the independence null of ``k_histogram``, the
cells of ``noise_table``, the sparsity ranges of ``variant_table``. The shared-start null, the logit-distance
predictions, the released-mask cells (and the ratios that use them), the dispersion of mask parts and the cross-GPU
comparisons are exploratory and say so in their output.

    python -m analysis.forensics authors [--masks DIR] [--root RUNS]   # released masks (+ the shared-start null)
    python -m analysis.forensics runs [--root DIR] [--masks DIR]       # every pulled DT run, the P5 tables
    python -m analysis.forensics null [--run RUN] [--root DIR]         # the shared-start null alone

Outputs go to figures/data/ (JSON + CSV).
"""

import argparse
import itertools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard
from safetensors import safe_open

from analysis import FIGURE_DATA_DIR, plan, portable_path, results, runs_root
from dmask import paths


def layer_key(name: str) -> tuple:
    """Natural sort key for layer names (``layers.2`` before ``layers.10``)."""
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name))


def pack_rows(deleted: np.ndarray) -> np.ndarray:
    """Return the packed deletion bits of a 2-D bool array, one row of bytes per matrix row (padding bits 0)."""
    return np.packbits(np.asarray(deleted, dtype=bool), axis=-1)


class MaskFile:
    """One mask folder in the authors' format, read one layer at a time as packed deletion bits."""

    def __init__(self, mask_dir: str | Path, label: str | None = None):
        """Read the layer names and shapes (the bits are read by ``deleted``)."""
        self.mask_dir = Path(mask_dir)
        self.label = label or self.mask_dir.name
        with open(self.mask_dir / "config.json") as f:
            fmt = json.load(f)["format"]
        if fmt != "packbits_zstd":
            raise ValueError(f"{mask_dir}: unsupported mask format {fmt!r}")
        self.path = self.mask_dir / "model.safetensors"
        with safe_open(self.path, framework="numpy") as f:
            keys = f.keys()  # a safetensors handle, not a dict
            names = [key[: -len(".shape")] for key in keys if key.endswith(".shape")]
            self.shapes = {name: tuple(int(v) for v in f.get_tensor(f"{name}.shape")) for name in names}
        self.layers = sorted(self.shapes, key=layer_key)

    def deleted(self, layer: str) -> np.ndarray:
        """Return a layer's packed deletion bits, ``uint8 [rows, ceil(cols / 8)]``."""
        rows, cols = self.shapes[layer]
        with safe_open(self.path, framework="numpy") as f:
            compressed = f.get_tensor(f"{layer}.packed").tobytes()
        keep = np.frombuffer(zstandard.ZstdDecompressor().decompress(compressed), dtype=np.uint8)
        if cols % 8 == 0:  # rows start on byte boundaries: invert the bytes in place of unpacking
            return np.bitwise_not(keep[: rows * cols // 8]).reshape(rows, cols // 8)
        bits = np.unpackbits(keep, count=rows * cols).reshape(rows, cols)
        return pack_rows(bits == 0)


class PackedSet:
    """Deletion bits held in memory with the interface of ``MaskFile`` (e.g. the core of a set of masks)."""

    def __init__(self, bits: dict[str, np.ndarray], shapes: dict[str, tuple[int, int]], label: str = "set"):
        """Keep ``{layer: packed bits}`` and ``{layer: (rows, cols)}``."""
        self.bits, self.shapes, self.label = bits, shapes, label
        self.layers = sorted(shapes, key=layer_key)

    def deleted(self, layer: str) -> np.ndarray:
        """Return a layer's packed deletion bits."""
        return self.bits[layer]

    @classmethod
    def from_keep(cls, keep: dict, label: str = "set") -> "PackedSet":
        """Build from a KEEP mask dict (``layer -> 2-D bool array or tensor``, True keeps), as the authors store it."""
        bits, shapes = {}, {}
        for layer, kept in keep.items():
            kept = np.asarray(kept, dtype=bool)
            bits[layer], shapes[layer] = pack_rows(~kept), kept.shape
        return cls(bits, shapes, label)


class Difference:
    """The weights mask ``a`` deletes and mask ``b`` does not (``a \\ b``), mask-like, computed layer by layer.

    Nothing is held in memory: each ``deleted`` call reads both masks' layer (e.g. a released mask minus the core, or
    a final mask minus its Wanda set).
    """

    def __init__(self, a, b, label: str | None = None):
        """Keep two mask-like objects with the same layers and shapes."""
        check_same_layers([a, b])
        self.a, self.b = a, b
        self.shapes, self.layers = a.shapes, a.layers
        self.label = label or f"{a.label} minus {b.label}"

    def deleted(self, layer: str) -> np.ndarray:
        """Return the packed bits of ``a \\ b`` in one layer."""
        return self.a.deleted(layer) & np.bitwise_not(self.b.deleted(layer))


class EmptySet:
    """A mask-like set without deletions (e.g. the prior of the keep-all start, which shifts no weight down)."""

    def __init__(self, shapes: dict[str, tuple[int, int]], label: str = "empty"):
        """Keep the layer shapes."""
        self.shapes, self.label = dict(shapes), label
        self.layers = sorted(self.shapes, key=layer_key)

    def deleted(self, layer: str) -> np.ndarray:
        """Return a layer's packed bits, all 0."""
        rows, cols = self.shapes[layer]
        return np.zeros((rows, (cols + 7) // 8), dtype=np.uint8)


def popcount(bits: np.ndarray) -> int:
    """Return the number of set bits in a packed array."""
    flat = np.ascontiguousarray(bits).reshape(-1)
    if flat.nbytes % 8 == 0:
        flat = flat.view(np.uint64)
    return int(np.bitwise_count(flat).sum(dtype=np.int64))


def row_counts(bits: np.ndarray) -> np.ndarray:
    """Return the number of set bits in each row of a packed ``[rows, bytes]`` array."""
    return np.bitwise_count(bits).sum(axis=1, dtype=np.int64)


def column_counts(bits: np.ndarray, cols: int) -> np.ndarray:
    """Return the number of set bits in each column (input feature) of a packed ``[rows, bytes]`` array."""
    return np.unpackbits(bits, axis=1, count=cols).sum(axis=0, dtype=np.int64)


def unpack_flat(bits: np.ndarray, cols: int) -> np.ndarray:
    """Return a layer's packed row bits as a flat bool array in row-major order (the order of the mask logits)."""
    return np.unpackbits(bits, axis=1, count=cols).reshape(-1).view(bool)


def binomial_pmf(n: int, p: float) -> np.ndarray:
    """Return P(X = k), k = 0..n, for X ~ Binomial(n, p) (log-gamma form, no SciPy)."""
    k = np.arange(n + 1)
    if p <= 0 or p >= 1:
        return (k == (0 if p <= 0 else n)).astype(float)
    log_choose = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    return np.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))


def poisson_binomial(probs: list[float]) -> np.ndarray:
    """Return P(K = k), k = 0..len(probs), for K the number of successes of independent Bernoulli(p_i) trials."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
    return dist


def poisson_binomial_rows(probs: np.ndarray) -> np.ndarray:
    """Return ``poisson_binomial`` of every row of ``probs`` (``[n, M]`` success probabilities) as ``[n, M + 1]``."""
    probs = np.asarray(probs, dtype=float)
    dist = np.zeros((probs.shape[0], probs.shape[1] + 1))
    dist[:, 0] = 1.0
    for m in range(probs.shape[1]):
        p = probs[:, m:m + 1]
        shifted = dist[:, :-1] * p
        dist *= 1 - p
        dist[:, 1:] += shifted
    return dist


def check_same_layers(masks: list) -> list[str]:
    """Return the common layer list of several masks; raise if their layers or shapes differ."""
    first = masks[0]
    for mask in masks[1:]:
        if mask.shapes != first.shapes:
            raise ValueError(f"{mask.label} and {first.label} cover different layers or shapes")
    return first.layers


def mask_summary(mask) -> dict:
    """Return a mask's deleted count and fraction, overall and per layer."""
    per_layer, deleted, total = [], 0, 0
    for layer in mask.layers:
        rows, cols = mask.shapes[layer]
        count = popcount(mask.deleted(layer))
        per_layer.append({"layer": layer, "deleted": count, "fraction": count / (rows * cols)})
        deleted += count
        total += rows * cols
    return {"label": mask.label, "deleted": deleted, "total": total, "fraction": deleted / total,
            "per_layer": per_layer}


def neuron_stats(mask) -> dict:
    """Compare a mask's deletions per neuron (row) and per input feature (column) with a binomial per layer.

    Under uniform deletion within a layer of rate p, a row's count is Binomial(cols, p) and a column's
    Binomial(rows, p). Per layer: the dispersion (observed variance / binomial variance), rows and columns without
    deletions (observed vs expected) and the largest counts. ``row_histogram`` pools the per-row counts over layers
    with the pooled binomial expectation.
    """
    per_layer, hist_obs, hist_exp = [], np.zeros(1), np.zeros(1)
    for layer in mask.layers:
        rows, cols = mask.shapes[layer]
        bits = mask.deleted(layer)
        by_row, by_col = row_counts(bits), column_counts(bits, cols)
        p = by_row.sum() / (rows * cols)
        entry = {"layer": layer, "deleted": int(by_row.sum()), "fraction": float(p)}
        for axis, counts, n_items, n_trials in (("row", by_row, rows, cols), ("col", by_col, cols, rows)):
            binomial_var = n_trials * p * (1 - p)
            entry.update({
                f"{axis}_dispersion": float(counts.var() / binomial_var) if binomial_var > 0 else float("nan"),
                f"{axis}_zero_observed": int((counts == 0).sum()),
                f"{axis}_zero_expected": float(n_items * (1 - p) ** n_trials),
                f"{axis}_max": int(counts.max()),
                f"{axis}_top1pct_share": float(np.sort(counts)[::-1][: max(1, n_items // 100)].sum()
                                               / max(1, counts.sum())),
            })
        per_layer.append(entry)
        observed = np.bincount(by_row, minlength=cols + 1).astype(float)
        expected = rows * binomial_pmf(cols, float(p))
        size = max(len(hist_obs), len(observed))
        hist_obs = np.pad(hist_obs, (0, size - len(hist_obs))) + np.pad(observed, (0, size - len(observed)))
        hist_exp = np.pad(hist_exp, (0, size - len(hist_exp))) + np.pad(expected, (0, size - len(expected)))
    last = int(max(np.nonzero(hist_obs)[0].max(initial=0), np.nonzero(hist_exp >= 0.5)[0].max(initial=0)))
    return {"label": mask.label, "per_layer": per_layer,
            "row_histogram": {"count": list(range(last + 1)), "observed": hist_obs[: last + 1].astype(int).tolist(),
                              "expected": hist_exp[: last + 1].tolist()}}


def _nanmean(values) -> float:
    """Return the mean of the finite values, or NaN if there are none (without a warning)."""
    values = np.asarray([v for v in values if v is not None], dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def dispersion(sets: list, stats: list[dict] | None = None) -> dict:
    """Return the row (neuron) and column (input feature) dispersion averaged over the layers of several mask-like sets.

    ``stats`` reuses ``neuron_stats`` results already computed for ``sets``. A layer where a set deletes nothing has
    no dispersion and is left out. Also the largest deletion count of any row and of any column, and the deleted
    count summed over the sets.
    """
    stats = stats if stats is not None else [neuron_stats(s) for s in sets]
    entries = [entry for s in stats for entry in s["per_layer"]]
    return {"row": _nanmean(e["row_dispersion"] for e in entries),
            "col": _nanmean(e["col_dispersion"] for e in entries),
            "row_max": max((e["row_max"] for e in entries), default=0),
            "col_max": max((e["col_max"] for e in entries), default=0),
            "deleted": int(sum(e.get("deleted", 0) for e in entries)), "n_sets": len(stats)}


def _add(planes: list[np.ndarray], bits: np.ndarray) -> None:
    """Add one bit array to a bit-sliced counter (``planes[i]`` holds bit i of every weight's count) in place."""
    carry = bits.copy()
    for plane in planes:
        carry_out = plane & carry
        plane ^= carry
        carry = carry_out
    if carry.any():
        raise OverflowError("bit-sliced counter overflow")


def k_histogram(masks: list) -> dict:
    """Return how many weights exactly k of the masks delete (k = 0..M) and the count expected under independence.

    The expectation treats the masks as deleting independently at their own per-layer rates (a Poisson-binomial
    distribution per layer, summed over layers). Also returns the core (k = M), the union (k >= 1) and each mask's
    deleted fraction. Counts use a bit-sliced counter over the packed bits, one layer at a time.
    """
    layers = check_same_layers(masks)
    n_masks = len(masks)
    observed = np.zeros(n_masks + 1, dtype=np.int64)
    expected = np.zeros(n_masks + 1)
    deleted = np.zeros(n_masks, dtype=np.int64)
    total = 0
    for layer in layers:
        rows, cols = masks[0].shapes[layer]
        n = rows * cols
        planes, rates = None, []
        for i, mask in enumerate(masks):
            bits = mask.deleted(layer).reshape(-1)
            count = popcount(bits)
            deleted[i] += count
            rates.append(count / n)
            if planes is None:
                planes = [np.zeros_like(bits) for _ in range(max(1, n_masks.bit_length()))]
            _add(planes, bits)
        for k in range(1, n_masks + 1):
            selected = None
            for i, plane in enumerate(planes):
                term = plane if (k >> i) & 1 else np.bitwise_not(plane)
                selected = term if selected is None else selected & term
            observed[k] += popcount(selected)
        total += n
        expected += n * poisson_binomial(rates)
    observed[0] = total - observed[1:].sum()
    return {"labels": [m.label for m in masks], "k": list(range(n_masks + 1)), "observed": observed.tolist(),
            "expected": expected.tolist(), "total": total, "core": int(observed[n_masks]),
            "union": int(total - observed[0]), "union_fraction": float((total - observed[0]) / total),
            "deleted": deleted.tolist(), "fractions": (deleted / total).tolist()}


def core(masks: list, label: str = "core") -> PackedSet:
    """Return the weights every mask deletes, as a ``PackedSet``."""
    layers = check_same_layers(masks)
    bits = {}
    for layer in layers:
        common = None
        for mask in masks:
            common = mask.deleted(layer) if common is None else common & mask.deleted(layer)
        bits[layer] = common
    return PackedSet(bits, dict(masks[0].shapes), label)


def chance_intersection(size_a: int, size_b: int, n: int, excluded_a: int = 0, excluded_b: int = 0,
                        excluded_either: int = 0) -> float:
    """Return the intersection expected in one layer of ``n`` weights if two sets of ``size_a`` and ``size_b`` weights
    were drawn independently and uniformly from the weights left to each after its exclusion.

    Set A avoids ``excluded_a`` weights and B ``excluded_b``; ``excluded_either`` = |E_a or E_b|. Each of the
    ``n - excluded_either`` weights open to both is in A with probability ``size_a / (n - excluded_a)`` and in B with
    ``size_b / (n - excluded_b)``. Without exclusions this is ``size_a size_b / n``; with the same excluded set E
    for both, ``size_a size_b / (n - |E|)``.
    """
    if not size_a or not size_b:
        return 0.0
    return size_a * size_b * (n - excluded_either) / ((n - excluded_a) * (n - excluded_b))


def overlaps(masks: list, pairs: list[tuple[int, int]], exclude: list | None = None) -> pd.DataFrame:
    """Return the overlap of each pair (i, j) of masks: sizes, intersection, union, Jaccard, intersection / chance.

    ``exclude[i]`` (a mask-like object or None) removes weights from mask i before comparing, e.g. its own task's
    Wanda set: the pair is then compared on ``A = D_i \\ E_i`` and ``B = D_j \\ E_j``. Chance is the intersection
    expected if the two deleted independently and uniformly at their per-layer rates among the weights left to each
    (``chance_intersection``): sum over layers of ``|A_l| |B_l| (n_l - |E_i,l or E_j,l|) / ((n_l - |E_i,l|)
    (n_l - |E_j,l|))``, which is ``|A_l| |B_l| / n_l`` without exclusions.
    """
    used = sorted({i for pair in pairs for i in pair})
    layers = check_same_layers([masks[i] for i in used])
    exclude = exclude or [None] * len(masks)
    size = {i: 0 for i in used}
    inter = {pair: 0 for pair in pairs}
    chance = {pair: 0.0 for pair in pairs}
    for layer in layers:
        rows, cols = masks[used[0]].shapes[layer]
        n = rows * cols
        bits, layer_size, excluded, excluded_size = {}, {}, {}, {}
        read: dict[int, np.ndarray] = {}  # each exclusion set read once per layer (several masks may share one)
        for i in used:
            b = masks[i].deleted(layer)
            excluded_size[i] = 0
            if exclude[i] is not None:
                if id(exclude[i]) not in read:
                    read[id(exclude[i])] = exclude[i].deleted(layer)
                excluded[i] = read[id(exclude[i])]
                excluded_size[i] = popcount(excluded[i])
                b = b & np.bitwise_not(excluded[i])
            bits[i], layer_size[i] = b, popcount(b)
            size[i] += layer_size[i]
        for i, j in pairs:
            inter[(i, j)] += popcount(bits[i] & bits[j])
            if i not in excluded or j not in excluded:
                either = excluded_size[i] + excluded_size[j]  # at most one of them is non-zero
            elif exclude[i] is exclude[j]:
                either = excluded_size[i]
            else:
                either = popcount(excluded[i] | excluded[j])
            chance[(i, j)] += chance_intersection(layer_size[i], layer_size[j], n, excluded_size[i],
                                                  excluded_size[j], either)
    rows_out = []
    for i, j in pairs:
        union = size[i] + size[j] - inter[(i, j)]
        rows_out.append({"a": masks[i].label, "b": masks[j].label, "size_a": size[i], "size_b": size[j],
                         "intersection": inter[(i, j)], "union": union,
                         "jaccard": inter[(i, j)] / union if union else float("nan"),
                         "chance": chance[(i, j)],
                         "vs_chance": inter[(i, j)] / chance[(i, j)] if chance[(i, j)] else float("nan")})
    return pd.DataFrame(rows_out)


def pairwise(masks: list, exclude: list | None = None) -> pd.DataFrame:
    """Return ``overlaps`` for every unordered pair of masks."""
    return overlaps(masks, list(itertools.combinations(range(len(masks)), 2)), exclude)


def set_summary(masks: list) -> dict:
    """Return the forensics of a set of masks (e.g. one per task): per-mask sparsity, k-histogram, core and tail,
    pairwise overlaps (all deletions, and outside the core), and the per-neuron statistics.

    ``dispersion`` gives the row / column dispersion of the whole masks, of the core (k = M; for the released masks
    mostly the Wanda prior, which every task shifts down) and of the tails (each mask minus the core).
    """
    summaries = [mask_summary(m) for m in masks]
    hist = k_histogram(masks)
    pairs = pairwise(masks)
    the_core = core(masks)
    pairs_tail = pairwise(masks, exclude=[the_core] * len(masks))
    neurons = [neuron_stats(m) for m in masks]
    tails = [Difference(m, the_core, f"{m.label} minus core") for m in masks]
    tail_stats = [neuron_stats(t) for t in tails]
    fractions = [s["fraction"] for s in summaries]
    return {
        "masks": [{"label": s["label"], "deleted": s["deleted"], "fraction": s["fraction"],
                   "per_layer_fraction": [layer["fraction"] for layer in s["per_layer"]]} for s in summaries],
        "layers": masks[0].layers,
        "fraction_min": min(fractions), "fraction_max": max(fractions), "fraction_mean": float(np.mean(fractions)),
        "k_histogram": hist,
        "core": hist["core"], "union": hist["union"], "union_fraction": hist["union_fraction"],
        "tail_per_mask": [d - hist["core"] for d in hist["deleted"]],
        "pairwise": {"mean_intersection": float(pairs["intersection"].mean()),
                     "mean_jaccard": float(pairs["jaccard"].mean()),
                     "mean_vs_chance": float(pairs["vs_chance"].mean()),
                     "ratio_of_means": float(pairs["intersection"].mean() / pairs["chance"].mean()),
                     "mean_intersection_outside_core": float(pairs_tail["intersection"].mean()),
                     "mean_jaccard_outside_core": float(pairs_tail["jaccard"].mean()),
                     "mean_vs_chance_outside_core": float(pairs_tail["vs_chance"].mean()),
                     "ratio_of_means_outside_core": float(pairs_tail["intersection"].mean()
                                                          / pairs_tail["chance"].mean())},
        "pairs": pairs.to_dict(orient="records"),
        "pairs_outside_core": pairs_tail.to_dict(orient="records"),
        "neurons": {"row_dispersion_mean": float(np.mean([e["row_dispersion"] for n in neurons
                                                          for e in n["per_layer"]])),
                    "col_dispersion_mean": float(np.mean([e["col_dispersion"] for n in neurons
                                                          for e in n["per_layer"]])),
                    "per_mask": neurons},
        "dispersion": {"whole": dispersion(masks, neurons), "core": dispersion([the_core]),
                       "tail": dispersion(tails, tail_stats),
                       "tail_per_mask": {t.a.label: dispersion([t], [s]) for t, s in zip(tails, tail_stats,
                                                                                          strict=True)}},
    }


def mask_set(folder: str | Path, tasks: list[str] | None = None) -> list[MaskFile]:
    """Return the masks of a mask root (``<folder>/<task_folder>/``), one per task in task order."""
    tasks = tasks or results.tasks_with_masks(folder)
    return [MaskFile(Path(folder) / paths.task_folder(task), label=task) for task in tasks]


# ------------------------------------------------------------------------------------------------- run names

GPU_SUFFIXES = {"": "A100", "-t4": "T4"}  # run-name suffix -> GPU type: NYU HPC A100 runs, their Kaggle T4 copies
INIT_BY_NAME = {"dt-nonoise": "wanda_nonoise", "dt-randpos": "random_pos", "dt-keepall": "keep_all"}  # runs.sh


def split_run(run: str) -> tuple[str, str]:
    """Return a run name's base and GPU suffix: ``dt-n0d0-t4`` -> (``dt-n0d0``, ``-t4``); ``dt-n0d0`` -> (it, "")."""
    for suffix in GPU_SUFFIXES:
        if suffix and run.endswith(suffix):
            return run[: -len(suffix)], suffix
    return run, ""


def dt_runs(root: str | Path | None = None) -> list[str]:
    """Return the DT runs with at least one final mask under the runs root, whatever their names (A100 runs, ``-t4``
    runs, one-task checks such as ``dt-math-t4``), sorted by name; unfinished attempts (``<run>.partial-<time>``)
    are skipped."""
    folder = Path(root or runs_root())
    if not folder.is_dir():
        return []
    return sorted(path.name for path in folder.iterdir()
                  if path.name.startswith("dt-") and ".partial" not in path.name and path.is_dir()
                  and results.tasks_with_masks(path / "masks"))


def run_suffixes(root: str | Path | None = None) -> list[str]:
    """Return the GPU suffixes (``""`` = A100, ``"-t4"``) that have at least one pulled DT run, A100 first."""
    found = {split_run(run)[1] for run in dt_runs(root)}
    return [suffix for suffix in GPU_SUFFIXES if suffix in found]


def run_json(run: str, root: str | Path | None = None) -> dict:
    """Return a run's run.json, or {} when it is missing or unreadable (e.g. cut while being written)."""
    try:
        return results.read_json(run, "run.json", root) or {}
    except (OSError, ValueError):
        return {}


def run_args(run: str, root: str | Path | None = None) -> dict:
    """Return a run's command-line arguments from run.json (``args``), or {}."""
    return run_json(run, root).get("args") or {}


def run_gpu(run: str, root: str | Path | None = None) -> str | None:
    """Return the GPU a run used, shortened (``A100``, ``T4``), from run.json ``environment.gpu``; None if unknown."""
    gpu = (run_json(run, root).get("environment") or {}).get("gpu")
    if not gpu:
        return None
    match = re.search(r"(A100|H100|L4|T4|V100|A10G|P100)", str(gpu))
    return match.group(1) if match else str(gpu)


def gpu_label(suffix: str, root: str | Path | None = None) -> str:
    """Return the GPU type of a suffix's runs: run.json of its dt-n0d0 (or any run of the suffix), else the default."""
    for run in [f"dt-n0d0{suffix}", *[r for r in dt_runs(root) if split_run(r)[1] == suffix]]:
        if (gpu := run_gpu(run, root)) is not None:
            return gpu
    return GPU_SUFFIXES.get(suffix, suffix or "A100")


def init_variant(run: str, root: str | Path | None = None) -> str:
    """Return a DT run's ``--init`` (run.json ``args.init``; else from its name, as scripts/hpc/runs.sh sets it)."""
    return run_args(run, root).get("init") or INIT_BY_NAME.get(split_run(run)[0], "paper")


def tasks_with(run: str, kinds: tuple[str, ...], root: str | Path | None = None) -> list[str]:
    """Return the tasks (in task order) that have a mask of every kind (``masks``, ``masks_init``, ...) in a run."""
    found = [set(results.tasks_with_masks(results.mask_root(run, kind, root))) for kind in kinds]
    return [task for task in paths.TASKS if all(task in f for f in found)]


# ------------------------------------------------------------------------------------------------- DT runs

def transitions(final, initial, wanda, prior=None) -> dict:
    """Count how a final mask relates to its initial mask, its Wanda set and its prior set (all mask-like).

    kept = initially deleted and still deleted; newly_deleted = deleted at the end only; restored = initially
    deleted, kept at the end. The Wanda set W (``masks_wanda``: the real Wanda deletions, saved for every init) gives
    ``wanda_kept`` = |W and F| (the Wanda set deleted at the end), ``outside_wanda`` = |F \\ W| and ``init_noise`` =
    |I \\ W| (the initial deletions outside W: the noise's for the paper init, the random positions for random_pos).
    ``prior`` is the set the initialisation shifted down (default W; ``prior_set``), with the same counts relative to
    it (``prior_kept``, ``prior_restored``, ``init_outside_prior``, ...): for the paper and sigma-0 inits they equal
    the Wanda ones.
    """
    prior = wanda if prior is None else prior
    names = ("final", "initial", "wanda", "kept", "newly_deleted", "restored", "wanda_kept", "wanda_restored",
             "outside_wanda", "init_noise", "init_noise_kept", "wanda_not_initial", "prior", "prior_kept",
             "prior_restored", "init_outside_prior", "init_outside_prior_kept", "prior_not_initial")
    counts = dict.fromkeys(names, 0)
    total = 0
    for layer in check_same_layers([final, initial, wanda, prior]):
        rows, cols = final.shapes[layer]
        f, i, w = final.deleted(layer), initial.deleted(layer), wanda.deleted(layer)
        p = w if prior is wanda else i if prior is initial else prior.deleted(layer)
        not_f, not_i, not_w, not_p = np.bitwise_not(f), np.bitwise_not(i), np.bitwise_not(w), np.bitwise_not(p)
        for name, bits in (("final", f), ("initial", i), ("wanda", w), ("kept", i & f), ("newly_deleted", f & not_i),
                           ("restored", i & not_f), ("wanda_kept", w & f), ("wanda_restored", w & not_f),
                           ("outside_wanda", f & not_w), ("init_noise", i & not_w),
                           ("init_noise_kept", i & not_w & f), ("wanda_not_initial", w & not_i),
                           ("prior", p), ("prior_kept", p & f), ("prior_restored", p & not_f),
                           ("init_outside_prior", i & not_p), ("init_outside_prior_kept", i & not_p & f),
                           ("prior_not_initial", p & not_i)):
            counts[name] += popcount(bits)
        total += rows * cols
    return {**counts, "total": total}


PRIOR_NAMES = {"paper": "Wanda set", "wanda_nonoise": "Wanda set", "random_pos": "random positions",
               "keep_all": "none"}


def prior_set(init: str, initial, wanda):
    """Return the set an init shifted down (mask-like): the Wanda set (``paper``, ``wanda_nonoise``), the initial
    mask (``random_pos``: exactly its random positions, as its logits are +-const_shift without noise), or no weight
    (``keep_all``)."""
    if init == "random_pos":
        return initial
    if init == "keep_all":
        return EmptySet(initial.shapes)
    return wanda


def run_transitions(run: str, root: str | Path | None = None) -> pd.DataFrame | None:
    """Return one ``transitions`` row per task of a DT run (needs masks/, masks_init/, masks_wanda/), or None.

    The prior columns follow the run's init (``init_variant``, ``prior_set``); every column is a count.
    """
    init, rows = init_variant(run, root), []
    for task in tasks_with(run, ("masks", "masks_init", "masks_wanda"), root):
        final, initial, wanda = (MaskFile(results.mask_dir(run, task, kind, root), label=task)
                                 for kind in ("masks", "masks_init", "masks_wanda"))
        rows.append({"task": task, **transitions(final, initial, wanda, prior_set(init, initial, wanda))})
    return pd.DataFrame(rows) if rows else None


def run_dispersion(run: str, root: str | Path | None = None) -> dict | None:
    """Return the row (neuron) / column (input feature) dispersion of a DT run's mask parts, averaged over its tasks.

    Parts: the final mask, the Wanda set, the final mask outside the Wanda set (F \\ W), the initial deletions outside
    the Wanda set (I \\ W: i.i.d. noise for the paper init, so about 1, a check of the statistic; random positions for
    random_pos) and the newly deleted weights (F \\ I). None without masks, masks_init and masks_wanda.
    """
    tasks = tasks_with(run, ("masks", "masks_init", "masks_wanda"), root)
    if not tasks:
        return None
    parts: dict[str, list] = {"final": [], "wanda": [], "final_outside_wanda": [], "initial_outside_wanda": [],
                              "newly_deleted": []}
    for task in tasks:
        final, initial, wanda = (MaskFile(results.mask_dir(run, task, kind, root), label=task)
                                 for kind in ("masks", "masks_init", "masks_wanda"))
        parts["final"].append(final)
        parts["wanda"].append(wanda)
        parts["final_outside_wanda"].append(Difference(final, wanda))
        parts["initial_outside_wanda"].append(Difference(initial, wanda))
        parts["newly_deleted"].append(Difference(final, initial))
    return {"n_tasks": len(tasks), **{name: dispersion(sets) for name, sets in parts.items()}}


def step_sparsity(run: str, root: str | Path | None = None, final_step: int | None = None) -> pd.DataFrame | None:
    """Return a DT run's deleted fraction per task at step 0 (masks_init), each saved step and the end (masks).

    Also the share of the final deletions already deleted at that step. ``final_step`` defaults to the run's
    ``train_steps`` (run.json), else 400.
    """
    folder = results.run_dir(run, root)
    if not (folder / "masks").is_dir():
        return None
    if final_step is None:
        final_step = int(run_args(run, root).get("train_steps", 400))
    kinds = {0: "masks_init"} if (folder / "masks_init").is_dir() else {}
    for path in folder.glob("masks_step*"):
        if path.name[len("masks_step"):].isdigit():
            kinds[int(path.name[len("masks_step"):])] = path.name
    kinds[final_step] = "masks"
    rows = []
    for task in results.tasks_with_masks(folder / "masks"):
        final = MaskFile(results.mask_dir(run, task, "masks", root), label=task)
        for step, kind in sorted(kinds.items()):
            path = results.mask_dir(run, task, kind, root)
            if not (path / "config.json").is_file():
                continue
            mask = MaskFile(path, label=task)
            pair = overlaps([mask, final], [(0, 1)]).iloc[0]
            total = sum(r * c for r, c in mask.shapes.values())
            rows.append({"task": task, "step": step, "deleted": int(pair["size_a"]),
                         "fraction": pair["size_a"] / total,
                         "share_of_final": pair["intersection"] / pair["size_b"] if pair["size_b"] else float("nan")})
    return pd.DataFrame(rows) if rows else None


def run_sparsity(run: str, root: str | Path | None = None) -> pd.DataFrame | None:
    """Return a DT run's initial and final deleted % per task, or None.

    From run.json (``initial.sparsity``, ``final_sparsity``), else from the masks (``masks_init/``, ``masks/``).
    """
    rows = []
    for task, entry in (run_json(run, root).get("tasks") or {}).items():
        if "final_sparsity" in entry:
            initial = (entry.get("initial") or {}).get("sparsity")
            rows.append({"task": task, "initial": None if initial is None else 100 * initial,
                         "final": 100 * entry["final_sparsity"]})
    if not rows:
        for task in results.tasks_with_masks(results.mask_root(run, "masks", root)):
            final = mask_summary(MaskFile(results.mask_dir(run, task, "masks", root), label=task))
            init_dir = results.mask_dir(run, task, "masks_init", root)
            initial = mask_summary(MaskFile(init_dir, label=task)) if (init_dir / "config.json").is_file() else None
            rows.append({"task": task, "initial": None if initial is None else 100 * initial["fraction"],
                         "final": 100 * final["fraction"]})
    return pd.DataFrame(rows) if rows else None


# ------------------------------------------------------------------------------------- overlaps between runs (P5)

def _cell(table: pd.DataFrame, runs: list[str], tasks: list[str], missing_wanda: int | None) -> dict:
    """Summarise an ``overlaps`` table as one cell: means over its pairs, and the pairs themselves."""
    return {"runs": runs, "n_pairs": len(table), "tasks": tasks,
            "mean_intersection": float(table["intersection"].mean()),
            "mean_jaccard": float(table["jaccard"].mean()),
            "min_jaccard": float(table["jaccard"].min()), "max_jaccard": float(table["jaccard"].max()),
            "mean_vs_chance": float(table["vs_chance"].mean()),
            "ratio_of_means": float(table["intersection"].mean() / table["chance"].mean())
            if table["chance"].mean() else float("nan"),
            "mean_size": float(np.mean([table["size_a"].mean(), table["size_b"].mean()])),
            "masks_without_wanda": missing_wanda,
            "pairs": table[["a", "b", "size_a", "size_b", "intersection", "jaccard", "vs_chance"]].to_dict(
                orient="records")}


def pair_cell(run_a: str, run_b: str, same_task: bool, root: str | Path | None = None, outside_wanda: bool = True,
              kind: str = "masks", tasks: list[str] | None = None) -> dict | None:
    """Return the mean overlap of two runs' masks over task pairs, or None if they share no (or too few) tasks.

    ``same_task``: one pair per task both runs have. Otherwise, with the same run twice, the unordered pairs of
    distinct tasks; across two runs, every ordered pair of distinct tasks. ``kind`` picks the masks (``masks``,
    ``masks_init``, ...); ``tasks`` restricts the tasks. With ``outside_wanda`` every mask is compared outside its own
    task's Wanda set (a mask without one is compared whole and counted in ``masks_without_wanda``).
    """
    second = results.tasks_with_masks(results.mask_root(run_b, kind, root))
    common = [task for task in results.tasks_with_masks(results.mask_root(run_a, kind, root)) if task in second]
    if tasks is not None:
        common = [task for task in common if task in tasks]
    if not common or (not same_task and len(common) < 2):
        return None
    masks, exclude, missing = [], [], 0
    for run in (run_a, run_b):
        for task in common:
            masks.append(MaskFile(results.mask_dir(run, task, kind, root), label=f"{run}/{task}"))
            wanda = results.mask_dir(run, task, "masks_wanda", root)
            has_wanda = (wanda / "config.json").is_file()
            missing += not has_wanda
            exclude.append(MaskFile(wanda) if outside_wanda and has_wanda else None)
    n = len(common)
    if same_task:
        pairs = [(t, n + t) for t in range(n)]
    elif run_a == run_b:
        pairs = list(itertools.combinations(range(n), 2))
    else:
        pairs = [(t, n + u) for t in range(n) for u in range(n) if t != u]
    return _cell(overlaps(masks, pairs, exclude), [run_a, run_b], common, missing if outside_wanda else None)


# P5's comparisons: (first run, second run, same task?), A100 names; ``noise_table(suffix="-t4")`` uses the T4 runs.
NOISE_CELLS = {
    "same_task_same_noise": ("dt-n0d0", "dt-n0d0-rep", True),
    "same_task_diff_noise": ("dt-n0d0", "dt-n1d0", True),
    "diff_task_same_noise": ("dt-n0d0", "dt-n0d0", False),
    "diff_task_diff_noise": ("dt-n0d0", "dt-n1d0", False),
    "same_task_same_noise_diff_data": ("dt-n0d0", "dt-n0d1", True),
}
RELEASED_CELLS = {"same_task_released": "same_task", "diff_task_released": "diff_task"}
RELEASED_LABEL = "released vs ours (different noise draw; also GPU, code and possibly parquet revision)"


def noise_table(root: str | Path | None = None, outside_wanda: bool = True, suffix: str = "",
                masks_root: str | Path | None = None) -> dict:
    """Return P5's overlap table: final deletions compared across runs that share or differ in task and noise seed.

    Each cell averages ``overlaps`` over its pairs of task masks (``pair_cell``); with ``outside_wanda`` every mask is
    compared outside its own task's Wanda set (``masks_wanda``; a mask without one is compared whole and flagged).
    ``suffix`` selects one GPU type's runs (``-t4``: dt-n0d0-t4 vs dt-n0d0-rep-t4, ...). Cells whose runs are missing
    are None (no T4 run has a second noise seed, so the T4 different-noise cells stay None). The repeat run (same
    task, same noise) is the reference for GPU nondeterminism; the data-order cell (dt-n0d1) separates the data order
    from the noise. With ``masks_root`` (the released masks) two more cells compare dt-n0d0<suffix> with the
    released masks, which come from another noise draw (``released_vs_run``): ``same_task_released`` and
    ``diff_task_released``.
    """
    cells = {cell: pair_cell(run_a + suffix, run_b + suffix, same_task, root, outside_wanda)
             for cell, (run_a, run_b, same_task) in NOISE_CELLS.items()}
    table = {"outside_wanda": outside_wanda, "suffix": suffix, "cells": cells, "ratios": noise_ratios(cells)}
    if masks_root is not None:
        add_released_cells(table, released_vs_run(f"dt-n0d0{suffix}", root, masks_root, outside_wanda))
    return table


def add_released_cells(table: dict, released: dict | None) -> dict:
    """Add the released-mask cells (``RELEASED_CELLS``) of a ``released_vs_run`` result of dt-n0d0<suffix> to a
    ``noise_table`` result in place (None cells when ``released`` is None) and recompute its ratios; return it.

    Lets a caller that already computed ``released_vs_run`` (e.g. ``report_numbers``) reuse it."""
    for cell, key in RELEASED_CELLS.items():
        value = None if released is None else released[key]
        table["cells"][cell] = None if value is None else {**value, "label": RELEASED_LABEL}
    table["ratios"] = noise_ratios(table["cells"])
    return table


def noise_ratios(cells: dict) -> list[dict]:
    """Return the ratios of mean Jaccard that P5's patterns compare, for the cells present (no verdict: the plan's
    "~" and "<<" carry no numbers).

    With another noise draw (noise seed 1, or the released masks): same task / different task (about 1 if the
    deletions are noise-driven, large if signal-driven), and different task with the same noise / same task with
    another draw (large if noise-driven, below 1 if signal-driven); the repeat run / different task with the same
    noise (the GPU nondeterminism floor relative to the shared-noise overlap).
    """
    def jaccard(cell):
        return (cells.get(cell) or {}).get("mean_jaccard")

    out = []
    for source, same, diff in (("noise seed 1", "same_task_diff_noise", "diff_task_diff_noise"),
                               ("released masks", "same_task_released", "diff_task_released")):
        for name, num, den in ((f"same task / different task, another noise draw ({source})", same, diff),
                               (f"different task same noise / same task another noise draw ({source})",
                                "diff_task_same_noise", same)):
            if jaccard(num) and jaccard(den):
                out.append({"comparison": name, "numerator": num, "denominator": den,
                            "ratio": jaccard(num) / jaccard(den)})
    if jaccard("same_task_same_noise") and jaccard("diff_task_same_noise"):
        out.append({"comparison": "same task same noise (repeat) / different task same noise",
                    "numerator": "same_task_same_noise", "denominator": "diff_task_same_noise",
                    "ratio": jaccard("same_task_same_noise") / jaccard("diff_task_same_noise")})
    return out


def wanda_stand_in(task: str, run: str, root: str | Path | None = None) -> tuple[MaskFile | None, str | None]:
    """Return a Wanda set for ``task`` and the run it comes from: the run's own, else another DT run's (the same GPU
    type and dt-n0d0 first; the Wanda calibration uses the same code and data in every run), else (None, None)."""
    suffix = split_run(run)[1]
    others = sorted((r for r in dt_runs(root) if r != run),
                    key=lambda r: (split_run(r)[1] != suffix, split_run(r)[0] != "dt-n0d0", r))
    for candidate in (run, *others):
        folder = results.mask_dir(candidate, task, "masks_wanda", root)
        if (folder / "config.json").is_file():
            return MaskFile(folder, label=f"{candidate}/wanda/{task}"), candidate
    return None, None


def released_vs_run(run: str, root: str | Path | None = None, masks_root: str | Path | None = None,
                    outside_wanda: bool = True) -> dict | None:
    """Compare a DT run's final masks with the released masks: the same task, and every other task.

    Same task: one pair per task (14 for a full run); different tasks: every ordered pair (released mask of task u,
    our mask of task t != u; 182 for a full run). The released masks come from another noise draw (the authors' GPU
    RNG), so the same-task cell is P5's "same task, different noise" and the other cell "different task, different
    noise", both also differing in GPU, code and possibly the parquet revision (``RELEASED_LABEL``). The authors did
    not release their Wanda sets: with ``outside_wanda`` each released mask is compared outside our Wanda set of its
    task (``wanda_stand_in``; same calibration code and data), each of our masks outside its own. With
    ``outside_wanda=False`` whole masks are compared: P1 at the mask level, dominated by the shared Wanda set.
    Returns None without masks of a common task, or when the masks' layers differ (e.g. synthetic runs).
    """
    released = mask_set(masks_root or paths.default_authors_masks())
    released_tasks = [mask.label for mask in released]
    tasks = [task for task in results.tasks_with_masks(results.mask_root(run, "masks", root)) if task in released_tasks]
    if not tasks:
        return None
    ours = [MaskFile(results.mask_dir(run, task, "masks", root), label=f"{run}/{task}") for task in tasks]
    if ours[0].shapes != released[0].shapes:
        print(f"released_vs_run: {run}'s masks and the released masks cover different layers or shapes; skipped")
        return None
    masks, n_released = released + ours, len(released)
    exclude, wanda_from, missing = None, {}, 0
    if outside_wanda:
        stand_in = {}
        for task in released_tasks:
            stand_in[task], wanda_from[task] = wanda_stand_in(task, run, root)
        exclude = [stand_in[task] for task in released_tasks] + [stand_in[task] for task in tasks]
        missing = sum(e is None for e in exclude)
    same = [(released_tasks.index(task), n_released + j) for j, task in enumerate(tasks)]
    other = [(released_tasks.index(u), n_released + j) for j, t in enumerate(tasks) for u in released_tasks if u != t]
    table = overlaps(masks, same + other, exclude)
    runs = ["released masks", run]
    return {"run": run, "label": RELEASED_LABEL, "outside_wanda": outside_wanda, "tasks": tasks,
            "same_task": _cell(table.iloc[: len(same)], runs, tasks, missing if outside_wanda else None),
            "diff_task": _cell(table.iloc[len(same):], runs, tasks, missing if outside_wanda else None)
            if other else None,
            "wanda_from": wanda_from}


def differing_bits(a, b) -> int:
    """Return the number of weights two mask-like sets disagree on (popcount of the XOR)."""
    return sum(popcount(a.deleted(layer) ^ b.deleted(layer)) for layer in check_same_layers([a, b]))


GPU_COMPARISONS = [  # (run, run, what the pair is): the same settings run twice
    ("dt-n0d0", "dt-n0d0-t4", "A100 vs T4"),
    ("dt-n0d0", "dt-math-t4", "A100 vs T4, math only (dt-math-t4: the same DT code and arguments)"),
    ("dt-n0d0-t4", "dt-math-t4", "two T4 runs, math only: a T4 repeat pair"),
    ("dt-n0d0-rep", "dt-n0d0-rep-t4", "A100 repeat vs T4 repeat"),
]


def gpu_comparison(run_a: str, run_b: str, root: str | Path | None = None) -> dict | None:
    """Compare two runs with the same settings task by task (e.g. A100 dt-n0d0 vs T4 dt-n0d0-t4).

    Per task: the bits in which their Wanda sets and their initial masks differ (the noise is drawn on the CPU, so
    the initial masks can differ only through the Wanda calibration), and the Jaccard of their final masks outside
    the Wanda sets and whole. None without a common task.
    """
    tasks = [task for task in tasks_with(run_a, ("masks", "masks_init", "masks_wanda"), root)
             if task in tasks_with(run_b, ("masks", "masks_init", "masks_wanda"), root)]
    if not tasks:
        return None
    per_task = []
    for task in tasks:
        row = {"task": task}
        for kind in ("masks_wanda", "masks_init", "masks"):
            a, b = (MaskFile(results.mask_dir(run, task, kind, root)) for run in (run_a, run_b))
            row[f"{kind}_differing_bits"] = differing_bits(a, b)
        per_task.append(row)
    outside = pair_cell(run_a, run_b, True, root, outside_wanda=True, tasks=tasks)
    whole = pair_cell(run_a, run_b, True, root, outside_wanda=False, tasks=tasks)
    by_task = {name: {pair["a"].split("/", 1)[1]: pair["jaccard"] for pair in cell["pairs"]}
               for name, cell in (("outside", outside), ("whole", whole))}
    for row in per_task:
        row.update(jaccard_outside_wanda=by_task["outside"][row["task"]], jaccard_whole=by_task["whole"][row["task"]])
    return {"runs": [run_a, run_b], "gpus": [run_gpu(run_a, root), run_gpu(run_b, root)], "tasks": tasks,
            "wanda_differing_bits": int(sum(r["masks_wanda_differing_bits"] for r in per_task)),
            "init_differing_bits": int(sum(r["masks_init_differing_bits"] for r in per_task)),
            "final_outside_wanda": {k: v for k, v in outside.items() if k != "pairs"},
            "final_whole": {k: v for k, v in whole.items() if k != "pairs"}, "per_task": per_task}


# ------------------------------------------------------------------------------------- initialisation variants (P5)

VARIANT_RUNS = ("dt-n0d0", "dt-n0d0-rep", "dt-nonoise", "dt-randpos", "dt-keepall", "dt-sigma0.005",
                "dt-sigma0.02", "dt-sharp1000")  # A100 names; variant_table(suffix="-t4") reads the T4 copies
# Noise seed 0 and the paper init: dt-n0d0's initial hard mask (the shift scales with sigma), flagged in variant_table
SAME_START = ("dt-n0d0-rep", "dt-sigma0.005", "dt-sigma0.02", "dt-sharp1000")


def p5_reading(base: str, final_mean: float) -> dict:
    """Return the pre-registered P5 sparsity ranges of a variant (``plan.PREDICTED_SPARSITY``; dt-n0d0: the released
    masks' range), whether the mean final sparsity lies in each, and which pattern that supports."""
    ranges = {"released masks' range": plan.RELEASED_RANGE} if base == "dt-n0d0" else dict(
        plan.PREDICTED_SPARSITY.get(base, {}))
    checks = {name: {"range": list(bounds), "mean_in_range": plan.in_range(final_mean, bounds)}
              for name, bounds in ranges.items()}
    inside = [name if name.endswith("range") else f"{name} range" for name, check in checks.items()
              if check["mean_in_range"]]
    if not ranges:
        reading = "no pre-registered sparsity range"
    elif not inside:
        reading = "outside every pre-registered range"
    else:
        reading = "within the " + " and the ".join(inside)
    return {"ranges": checks, "supports": inside, "reading": reading}


def variant_table(root: str | Path | None = None, suffix: str = "", transitions_by_run: dict | None = None,
                  predictions: dict | None = None, runs: tuple[str, ...] | list[str] = VARIANT_RUNS) -> list[dict]:
    """Return one row per initialisation variant of one GPU type (``VARIANT_RUNS`` + ``suffix``), present or not;
    ``runs`` (A100 names) gives other DT runs the same row, e.g. dt-n0d0's other seeds (``report_numbers``).

    Per run: tasks, final sparsity (mean over tasks and range) and initial sparsity (%); the share of the initial
    deletions still deleted at the end (``initial_kept_share``, kept from the start); shares of the final
    deletions that were initially deleted, in the Wanda set and in the prior set; the Wanda set deleted at the end
    (|W and F| / |W|; for random_pos and keep_all, whether DT found Wanda's weights from another start, P6); newly
    deleted and restored weights (sums over tasks); the mean Jaccard, by task outside the Wanda sets, of the final
    masks with dt-n0d0<suffix>'s and the same for the repeat run on the same tasks (the GPU nondeterminism
    reference); the Jaccard of the initial masks with dt-n0d0's (1 for the sigma and sharpness variants: the same
    noise seed gives the same initial hard mask, as the shift scales with sigma, so their final overlap measures the
    logit scale, not the noise pattern); and P5's pre-registered ranges (``p5_reading``). ``predictions`` adds an
    exploratory predicted final % per base name (``logit_distance_predictions``). ``transitions_by_run`` reuses
    ``run_transitions`` tables. Partial runs are marked and compared on their common tasks only.
    """
    transitions_by_run = transitions_by_run or {}
    reference, repeat = f"dt-n0d0{suffix}", f"dt-n0d0-rep{suffix}"
    rows = []
    for base in runs:
        run = base + suffix
        sparsity = run_sparsity(run, root) if results.tasks_with_masks(results.mask_root(run, "masks", root)) \
            else None
        if sparsity is None:
            rows.append({"run": run, "base": base, "present": False})
            continue
        row = {"run": run, "base": base, "present": True, "gpu": run_gpu(run, root),
               "init": init_variant(run, root), "noise_std": run_args(run, root).get("noise_std"),
               "sharpness_start": run_args(run, root).get("sharpness_start"),
               "n_tasks": len(sparsity), "partial": len(sparsity) < len(paths.TASKS),
               "same_start_as_reference": base in SAME_START,
               "initial_mean": float(sparsity["initial"].astype(float).mean()),
               "final_mean": float(sparsity["final"].mean()), "final_min": float(sparsity["final"].min()),
               "final_max": float(sparsity["final"].max())}
        trans = transitions_by_run.get(run)
        if trans is None:
            trans = run_transitions(run, root)
        if trans is not None:
            t = trans.drop(columns="task").sum()

            def share(part: str, whole: str, t=t) -> float:
                return float(t[part] / t[whole]) if t[whole] else float("nan")

            row.update(prior=PRIOR_NAMES.get(row["init"], "Wanda set"), transition_tasks=len(trans),
                       initial_kept_share=share("kept", "initial"),
                       final_in_initial_share=share("kept", "final"), final_in_wanda_share=share("wanda_kept", "final"),
                       final_in_prior_share=share("prior_kept", "final"),
                       wanda_deleted_at_end_share=share("wanda_kept", "wanda"),
                       newly_deleted=int(t["newly_deleted"]), restored=int(t["restored"]),
                       newly_deleted_per_task=float(t["newly_deleted"] / len(trans)),
                       restored_per_task=float(t["restored"] / len(trans)))
        if run != reference:
            cell = pair_cell(run, reference, True, root, outside_wanda=True)
            if cell is not None:
                floor = pair_cell(repeat, reference, True, root, outside_wanda=True, tasks=cell["tasks"]) \
                    if run != repeat else cell
                initial = pair_cell(run, reference, True, root, outside_wanda=False, kind="masks_init",
                                    tasks=cell["tasks"])
                row.update(vs_reference=reference, tasks_compared=len(cell["tasks"]),
                           jaccard_vs_reference=cell["mean_jaccard"], jaccard_vs_reference_min=cell["min_jaccard"],
                           jaccard_vs_reference_max=cell["max_jaccard"], vs_chance_vs_reference=cell["mean_vs_chance"],
                           repeat_floor=None if floor is None else floor["mean_jaccard"],
                           repeat_floor_tasks=None if floor is None else len(floor["tasks"]),
                           initial_jaccard_vs_reference=None if initial is None else initial["mean_jaccard"])
                if floor is not None and floor["mean_jaccard"] and len(floor["tasks"]) == len(cell["tasks"]):
                    row["jaccard_share_of_floor"] = cell["mean_jaccard"] / floor["mean_jaccard"]
        row["p5"] = p5_reading(base, row["final_mean"])
        if predictions and base in predictions:
            row["predicted_logit_distance"] = predictions[base]
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------- the shared-start null (exploratory)

Z_LOW, Z_HIGH, Z_WIDTH = -6.0, 6.0, 0.025  # fine bins of z: below -6, 480 bins of 0.025, at or above 6
Z_BINS = round((Z_HIGH - Z_LOW) / Z_WIDTH) + 2
NULL_MIN_BIN = 2000  # weights per pooled bin of P(final deleted | z)
NULL_RUNS = ("dt-n0d0", "dt-n0d0-t4", "dt-math-t4")  # the run P(final deleted | z) is measured on: the first found
NULL_VERSION = 2  # bump when the null's definition changes (invalidates the cached JSON); 2: chance outside the
#                   Wanda sets over the positions they leave, and the null scaled to the released masks
COARSE_Z = (-np.inf, -4, -3, -2.75, -2.5, -2.25, -2, -1.5, -1, 0, np.inf)  # the reported P(deleted | z) bins
NULL_DESCRIPTION = ("exploratory: M masks share one start and delete independently given it, with P(final deleted |"
                    " standardised initial logit z, inside / outside the Wanda set) measured on {run}")
SCALED_DESCRIPTION = ("exploratory: the shared-start null with each task's P(final deleted | z) outside its Wanda set "
                      "({run}'s) multiplied by a constant, so that the expected count outside that Wanda set equals "
                      "the released mask's count outside it (probabilities clipped at 1); the Wanda-set part as "
                      "measured")
SCALED_TAIL_SET = ("the weights outside the Wanda set of the mask's task ({run}'s, standing in for the authors', "
                   "which are not released): the null's outside-Wanda probabilities apply to exactly these weights, "
                   "and the Wanda set is modelled by its own P(deleted | z) (kept as measured). Counting outside the "
                   "k = M core instead would mix the two parts: the core misses the task's Wanda weights that some "
                   "other mask keeps, and contains tail weights that every mask deletes")


def scale_to_count(counts, probs, target: float, iterations: int = 100) -> tuple[float, bool]:
    """Return the constant c with ``sum(counts * min(1, c * probs)) = target``, and whether the target is out of
    reach (then c sets every bin with ``probs > 0`` to 1, the most the clipped probabilities give).

    ``counts`` are the weights per bin and ``probs`` the deletion probability of each bin; the sum grows with c, so c
    is found by bisection. A bin with probability 0 stays at 0.
    """
    counts, probs = np.asarray(counts, dtype=float), np.asarray(probs, dtype=float)
    positive = probs > 0
    if target <= 0 or not positive.any():
        return 0.0, bool(target > 0)
    low, high = 0.0, float(1.0 / probs[positive].min())
    reachable = float(counts[positive].sum())
    if reachable <= target:
        return high, bool(reachable < target)
    for _ in range(iterations):
        middle = (low + high) / 2
        if (counts * np.minimum(1.0, middle * probs)).sum() < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2, False


def released_for_null(masks_root: str | Path | None, tasks: list[str], shapes: dict) -> tuple[list | None, str | None]:
    """Return the released masks of ``tasks`` (in that order) for the scaled null, or None and why not."""
    if masks_root is None:
        return None, None
    found = results.tasks_with_masks(masks_root)
    if any(task not in found for task in tasks):
        return None, f"released masks of the null run's tasks under {masks_root}"
    masks = [MaskFile(Path(masks_root) / paths.task_folder(task), label=task) for task in tasks]
    if masks[0].shapes != shapes:
        return None, "released masks with the null run's layers and shapes"
    return masks, None


def initial_noise(shapes: dict[str, tuple[int, int]], layers: list[str], noise_seed: int, noise_std: float):
    """Yield ``(layer, noise)``: each layer's initial logit noise exactly as ``dmask.init.draw_noise`` drew it.

    One CPU ``torch.Generator().manual_seed(noise_seed)``, then ``torch.randn(numel) * noise_std`` per layer in model
    order (float32, flat ``[rows * cols]``, the logits' row-major order). ``layers`` must be in model order: the
    masks' natural layer order (one masked gate_proj per decoder layer) is.
    """
    import torch

    generator = torch.Generator().manual_seed(noise_seed)
    for layer in layers:
        rows, cols = shapes[layer]
        yield layer, torch.randn(rows * cols, generator=generator) * noise_std


def paper_initial_deleted(noise, wanda: np.ndarray, prior_strength: float) -> np.ndarray:
    """Return the paper init's initial deletions (logit <= 0) of one layer from its noise and Wanda set (flat bool).

    The authors' ``apply_wanda_prior`` arithmetic in float32: ``noise + sign * noise.std() * prior_strength`` with
    sign -1 in the Wanda set and +1 elsewhere.
    """
    import torch

    std = noise.std().item()
    sign = torch.where(torch.from_numpy(np.ascontiguousarray(wanda)), -1.0, 1.0)
    return ((noise + (sign * std * prior_strength).to(noise.dtype)) <= 0).numpy()


def z_bin(z: np.ndarray) -> np.ndarray:
    """Return each standardised logit's fine bin: 0 below ``Z_LOW``, then ``Z_WIDTH`` bins, the last at or above
    ``Z_HIGH``."""
    index = np.floor((np.asarray(z) - Z_LOW) / Z_WIDTH)
    return (np.clip(index, -1, Z_BINS - 2) + 1).astype(np.int16)


def fine_bin_centres() -> np.ndarray:
    """Return the nominal centre of every fine bin (the two open-ended bins get the centre of a bin beyond the end)."""
    return Z_LOW + (np.arange(Z_BINS) - 0.5) * Z_WIDTH


def merge_bins(counts: np.ndarray, min_count: float) -> np.ndarray:
    """Return, per fine bin, its pooled bin: consecutive fine bins pooled until each holds >= ``min_count`` weights.

    A short remainder at the end joins the last full bin; with fewer than ``min_count`` weights in all, one bin.
    """
    group = np.zeros(len(counts), dtype=np.int64)
    current, filled = 0, 0.0
    for b, count in enumerate(counts):
        group[b] = current
        filled += count
        if filled >= min_count:
            current, filled = current + 1, 0.0
    if current > 0 and (group == current).any():
        group[group == current] = current - 1  # the remainder (< min_count weights, possibly none)
    return group


def _grouped(values: np.ndarray, group: np.ndarray, size: int) -> np.ndarray:
    """Sum ``values`` (``[..., fine bins]``) over the fine bins of each pooled bin -> ``[..., size]``."""
    values = np.asarray(values, dtype=float)
    out = np.zeros(values.shape[:-1] + (size,))
    np.add.at(out, (..., group), values)
    return out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Return num / den, 0 where den is 0."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den > 0)


def shared_start_null(run: str, root: str | Path | None = None, n_masks: int = len(paths.TASKS),
                      min_bin: int = NULL_MIN_BIN, check_initial: bool = True,
                      released: str | Path | None = None) -> dict:
    """Exploratory null for overlapping masks: M masks share one start and delete independently given it.

    Every task of a run starts from the same initial logits (the authors' design), so even masks that learned
    nothing in common share deletions: the weights whose noise put them near deletion. This null keeps that and
    nothing else. It regenerates the run's initial logits from run.json (``initial_noise``: noise seed and std; the
    paper init's +-prior_strength * std shift), checks them against ``masks_init`` (``init_mismatches``, per task),
    and estimates P(final deleted | z), z = noise / noise std, on bins pooled over layers (``merge_bins``: >=
    ``min_bin`` weights each): outside the Wanda set per task (pooled over tasks when the run has fewer tasks than
    ``n_masks``) and inside it pooled over tasks. Mask m then deletes weight w with probability p_m(z_w, w in W_m),
    independently given the start, using the run's own z and Wanda sets (each task's; with fewer tasks, every mask
    gets the first task's Wanda set). Returned:

    - ``expected``: the expected k-histogram of M masks (sum over weights of a Poisson-binomial);
      ``expected_pooled`` the same with one P(deleted | z) for all masks (homogeneous tasks);
    - ``pairwise``: the expected intersection of two masks and chance, as ``overlaps`` defines it from the expected
      sizes per layer (``chance_intersection``; outside the Wanda sets, over the positions each mask's Wanda set
      leaves), the ratio of the means and the mean of the ratios, for all deletions and outside both masks' Wanda
      sets;
    - ``p_by_z``: P(final deleted | z) in the ``COARSE_Z`` bins outside the Wanda set, and inside it below and above
      z = prior_strength (the Wanda weights that start kept); ``newly_deleted_z``: where the newly deleted weights
      started; ``bins_out`` / ``bins_in`` / ``fine``: the pooled estimates (for ``logit_distance_predictions``);
    - ``scaled`` (with ``released``, the released masks' root, and the run's ``n_masks`` tasks): the same null with
      each task's outside-Wanda probabilities multiplied by a constant (``scale_to_count``; clipped at 1) so that
      the expected count outside the task's Wanda set equals the released mask's count outside it
      (``SCALED_TAIL_SET`` says why this set), the Wanda-set part unchanged: the null for the released masks, which
      delete less than our run. Its expected k-histogram and pairwise overlaps, the factors and counts per task.
      None otherwise (``scaled_missing`` says why when ``released`` was given).

    The released masks come from another draw, but their expected histogram under this null is the same (z is
    N(0, 1) in every draw); their Wanda sets are not released, so ours stand in for them. Values at high k depend on
    how the Wanda sets are modelled. Needs the paper init and masks, masks_init and masks_wanda.
    """
    args = run_args(run, root)
    if init_variant(run, root) != "paper":
        raise ValueError(f"{run}: the shared-start null needs a run with the paper init (noise), not "
                         f"{init_variant(run, root)!r}")
    tasks = tasks_with(run, ("masks", "masks_init", "masks_wanda"), root)[:n_masks]
    if not tasks:
        raise ValueError(f"{run}: no task with masks, masks_init and masks_wanda")
    noise_seed, noise_std = int(args.get("noise_seed", 0)), float(args.get("noise_std", 0.01))
    strength = float(args.get("prior_strength", 3.0))
    final, initial, wanda = ([MaskFile(results.mask_dir(run, task, kind, root), label=task) for task in tasks]
                             for kind in ("masks", "masks_init", "masks_wanda"))
    layers = check_same_layers(final + initial + wanda)
    shapes = final[0].shapes
    n_tasks, n_layers = len(tasks), len(layers)
    released_masks, scaled_missing = released_for_null(released, tasks, shapes)
    if released_masks is not None and n_tasks != n_masks:
        released_masks, scaled_missing = None, f"{run} with {n_masks} tasks ({n_tasks} found)"
    released_out, released_in = np.zeros(n_tasks, dtype=np.int64), np.zeros(n_tasks, dtype=np.int64)
    n_all = np.zeros((n_layers, Z_BINS))
    z_sum = np.zeros(Z_BINS)
    n_in, d_in, d_out = (np.zeros((n_layers, n_tasks, Z_BINS)) for _ in range(3))
    d_new = np.zeros(Z_BINS)
    mismatches = np.zeros(n_tasks, dtype=np.int64)
    member_dtype = np.uint16 if n_tasks <= 16 else np.uint32
    union_bin, union_member, union_layer = [], [], []
    for li, (layer, noise) in enumerate(initial_noise(shapes, layers, noise_seed, noise_std)):
        cols = shapes[layer][1]
        z = (noise / noise.std().item()).numpy()
        fine = z_bin(z)
        n_all[li] = np.bincount(fine, minlength=Z_BINS)
        z_sum += np.bincount(fine, weights=z, minlength=Z_BINS)
        member = np.zeros(z.size, dtype=member_dtype)
        for t in range(n_tasks):
            w_bits = wanda[t].deleted(layer)
            if released_masks is not None:  # the released mask of task t, outside and inside our Wanda set W_t
                r_bits = released_masks[t].deleted(layer)
                released_out[t] += popcount(r_bits & np.bitwise_not(w_bits))
                released_in[t] += popcount(r_bits & w_bits)
            w = unpack_flat(w_bits, cols)
            f = unpack_flat(final[t].deleted(layer), cols)
            member |= w.astype(member_dtype) << member_dtype(t)
            n_in[li, t] = np.bincount(fine[w], minlength=Z_BINS)
            d_in[li, t] = np.bincount(fine[w & f], minlength=Z_BINS)
            d_out[li, t] = np.bincount(fine[f & ~w], minlength=Z_BINS)
            started = unpack_flat(initial[t].deleted(layer), cols)
            if check_initial:
                mismatches[t] += int(np.count_nonzero(paper_initial_deleted(noise, w, strength) != started))
            d_new += np.bincount(fine[f & ~started], minlength=Z_BINS)
        index = np.flatnonzero(member)
        union_bin.append(fine[index])
        union_member.append(member[index])
        union_layer.append(np.full(index.size, li, dtype=np.int64))
        del noise, z, fine, member
    bins_u = np.concatenate(union_bin).astype(np.int64)
    member_u = np.concatenate(union_member)
    layer_u = np.concatenate(union_layer)
    n_union = np.zeros((n_layers, Z_BINS))
    np.add.at(n_union, (layer_u, bins_u), 1)
    n_none = n_all - n_union  # weights in no task's Wanda set, per layer and fine bin

    # P(final deleted | z) on pooled bins: outside the Wanda set per task, inside it pooled over tasks
    out_group = merge_bins(n_all.sum(0), min_bin)
    in_counts, in_deleted = n_in.sum((0, 1)), d_in.sum((0, 1))
    in_group = merge_bins(in_counts, min_bin)
    n_out_groups, n_in_groups = int(out_group.max()) + 1, int(in_group.max()) + 1
    n_out_task = n_all.sum(0)[None, :] - n_in.sum(0)  # [T, fine]
    d_out_task = d_out.sum(0)
    n_out_g, d_out_g = _grouped(n_out_task, out_group, n_out_groups), _grouped(d_out_task, out_group, n_out_groups)
    p_out_task, p_out_pooled = _ratio(d_out_g, n_out_g), _ratio(d_out_g.sum(0), n_out_g.sum(0))
    n_in_g, d_in_g = _grouped(in_counts, in_group, n_in_groups), _grouped(in_deleted, in_group, n_in_groups)
    p_in = _ratio(d_in_g, n_in_g)
    per_task = n_tasks == n_masks
    bit = np.arange(n_masks) if per_task else np.zeros(n_masks, dtype=np.int64)
    in_wanda = ((member_u[:, None] >> bit[None, :].astype(member_u.dtype)) & 1).astype(bool)  # [weights, M]
    n_none_g = _grouped(n_none, out_group, n_out_groups)  # [L, G]
    layer_sizes = np.array([shapes[layer][0] * shapes[layer][1] for layer in layers], dtype=float)
    # Chance per layer as ``overlaps`` computes it (``chance_intersection``): |A| |B| / n_l for all deletions;
    # outside the Wanda sets, over the positions each mask's Wanda set leaves, which needs |W_i and W_j| per layer.
    wanda_pairs = np.zeros((n_layers, n_masks, n_masks))
    for li in range(n_layers):
        member_layer = in_wanda[layer_u == li].astype(np.float64)
        wanda_pairs[li] = member_layer.T @ member_layer
    wanda_size = np.einsum("lii->li", wanda_pairs)  # [L, M]
    left = layer_sizes[:, None] - wanda_size
    either = wanda_size[:, :, None] + wanda_size[:, None, :] - wanda_pairs
    chance_factor = {"all": np.broadcast_to(1 / layer_sizes[:, None, None], wanda_pairs.shape),
                     "outside_wanda": (layer_sizes[:, None, None] - either) / (left[:, :, None] * left[:, None, :])}

    def expectations(p_out: np.ndarray) -> dict:
        """The expected k-histogram and pairwise overlaps for out-of-Wanda probabilities ``p_out`` [M, G]."""
        hist = (n_none_g.sum(0)[:, None] * poisson_binomial_rows(p_out.T)).sum(0)
        probs = np.where(in_wanda, p_in[in_group[bins_u]][:, None], p_out[:, out_group[bins_u]].T)  # [weights, M]
        hist += poisson_binomial_rows(probs).sum(0)
        probs_out = np.where(in_wanda, 0.0, probs)
        size = n_none_g @ p_out.T  # [L, M]
        size_out = size.copy()
        np.add.at(size, layer_u, probs)
        np.add.at(size_out, layer_u, probs_out)
        none_part = p_out @ (n_none_g.sum(0)[:, None] * p_out.T)  # [M, M]
        upper = np.triu_indices(n_masks, 1)
        out = {"k": list(range(n_masks + 1)), "expected": hist.tolist(), "expected_deleted": size.sum(0).tolist(),
               "expected_outside_wanda": size_out.sum(0).tolist()}
        for name, inter, sizes in (("all", none_part + probs.T @ probs, size),
                                   ("outside_wanda", none_part + probs_out.T @ probs_out, size_out)):
            chance = np.einsum("li,lj,lij->ij", sizes, sizes, chance_factor[name])
            total = sizes.sum(0)
            pair_inter, pair_chance = inter[upper], chance[upper]
            union = total[upper[0]] + total[upper[1]] - pair_inter
            out[name] = {"mean_intersection": float(pair_inter.mean()), "mean_chance": float(pair_chance.mean()),
                         "ratio_of_means": float(pair_inter.mean() / pair_chance.mean()),
                         "mean_of_ratios": float((pair_inter / pair_chance).mean()),
                         "jaccard_of_expectations": float((pair_inter / union).mean())}
        return out

    main = expectations(p_out_task if per_task else np.repeat(p_out_pooled[None, :], n_masks, axis=0))
    pooled = expectations(np.repeat(p_out_pooled[None, :], n_masks, axis=0)) if per_task else main
    scaled = None
    if released_masks is not None:  # each task's tail scaled to the released mask's count outside W_t
        solved = [scale_to_count(n_out_g[t], p_out_task[t], float(released_out[t])) for t in range(n_tasks)]
        factors = np.array([factor for factor, _ in solved])
        result = expectations(np.minimum(1.0, factors[:, None] * p_out_task))
        scaled = {"description": SCALED_DESCRIPTION.format(run=run), "tail_set": SCALED_TAIL_SET.format(run=run),
                  "released_root": portable_path(Path(released).resolve()),
                  "factors": dict(zip(tasks, factors.tolist(), strict=True)),
                  "unreachable": [task for task, (_, out) in zip(tasks, solved, strict=True) if out],
                  "released_outside_wanda": dict(zip(tasks, released_out.tolist(), strict=True)),
                  "released_inside_wanda": dict(zip(tasks, released_in.tolist(), strict=True)),
                  "wanda_size": dict(zip(tasks, n_in.sum((0, 2)).astype(np.int64).tolist(), strict=True)),
                  "run_outside_wanda": dict(zip(tasks, d_out_task.sum(1).astype(np.int64).tolist(), strict=True)),
                  "k": result["k"], "expected": result["expected"], "expected_deleted": result["expected_deleted"],
                  "expected_outside_wanda": result["expected_outside_wanda"],
                  "pairwise": {"all": result["all"], "outside_wanda": result["outside_wanda"]}}
    centres = fine_bin_centres()
    z_mean_fine = np.where(n_all.sum(0) > 0, _ratio(z_sum, n_all.sum(0)), centres)
    coarse = np.digitize(centres, COARSE_Z[1:-1])
    n_out_pool, d_out_pool = n_out_task.sum(0), d_out_task.sum(0)
    p_by_z = [{"z_low": COARSE_Z[c], "z_high": COARSE_Z[c + 1], "weights": int(n_out_pool[coarse == c].sum()),
               "p_final_deleted": float(d_out_pool[coarse == c].sum() / n_out_pool[coarse == c].sum())
               if n_out_pool[coarse == c].sum() else float("nan")}
              for c in range(len(COARSE_Z) - 1)]
    below = centres < strength
    observed_final = d_out_task.sum() + d_in.sum()
    total = float(n_all.sum())
    return {
        "run": run, "description": NULL_DESCRIPTION.format(run=run), "version": NULL_VERSION, "gpu": run_gpu(run, root),
        "tasks": tasks, "n_masks": n_masks, "per_task_rates": per_task, "noise_seed": noise_seed,
        "noise_std": noise_std, "prior_strength": strength, "min_bin": min_bin, "total": int(total),
        "init_mismatches": dict(zip(tasks, mismatches.tolist(), strict=True)) if check_initial else None,
        "init_reproduced": bool(check_initial and int(mismatches.sum()) == 0),
        "observed_final_percent_mean": float(100 * observed_final / (n_tasks * total)),
        "k": main["k"], "expected": main["expected"], "expected_pooled": pooled["expected"],
        "expected_deleted": main["expected_deleted"], "expected_outside_wanda": main["expected_outside_wanda"],
        "pairwise": {"all": main["all"], "outside_wanda": main["outside_wanda"]},
        "pairwise_pooled": {"all": pooled["all"], "outside_wanda": pooled["outside_wanda"]},
        "scaled": scaled, "scaled_missing": scaled_missing,
        "p_by_z": {"outside_wanda": p_by_z,
                   "inside_wanda_below_prior": float(_ratio(in_deleted[below].sum(), in_counts[below].sum())),
                   "inside_wanda_at_or_above_prior": float(_ratio(in_deleted[~below].sum(), in_counts[~below].sum())),
                   "inside_wanda_weights": int(in_counts.sum())},
        "newly_deleted_z": {"weights": int(d_new.sum()),
                            "share_z_below_minus_1": float(_ratio(d_new[centres < -1].sum(), d_new.sum())),
                            "share_z_below_0": float(_ratio(d_new[centres < 0].sum(), d_new.sum())),
                            "weights_share_z_below_minus_1": float(n_all.sum(0)[centres < -1].sum() / total)},
        "bins_out": {"z_mean": _ratio(_grouped(z_sum * _ratio(n_out_task.sum(0), n_all.sum(0)), out_group,
                                               n_out_groups), n_out_g.sum(0)).tolist(),
                     "weights": n_out_g.sum(0).tolist(), "p": p_out_pooled.tolist()},
        "bins_in": {"z_mean": _ratio(_grouped(in_counts * z_mean_fine, in_group, n_in_groups), n_in_g).tolist(),
                    "weights": n_in_g.tolist(), "p": p_in.tolist()},
        "fine": {"z_mean": z_mean_fine.tolist(), "n_out_per_task": (n_out_pool / n_tasks).tolist(),
                 "n_in_per_task": (in_counts / n_tasks).tolist()},
    }


def logit_distance_predictions(null: dict, const_shift: float = 0.03) -> dict[str, float]:
    """Exploratory: predict the final sparsity (%) of the sigma variants from the null run's P(final deleted | z).

    Assumes a weight's fate depends only on its initial logit (its distance from 0 in logit units, which Adam's
    fixed-size steps must cover). With noise std sigma a weight at z starts at sigma * (z + s) outside the Wanda set
    and sigma * (z - s) inside it (s = prior strength), the logit the reference run (std sigma0) gives at z' =
    (sigma / sigma0)(z + s) - s (inside: (sigma / sigma0)(z - s) + s). The sigma-0 init (Wanda only) starts every
    weight at +-``const_shift``. Returns ``{base run name: predicted final %}`` (dt-n0d0 reproduces the run's own mean
    up to the binning, a check), for the noise_std values of the plan's variants.
    """
    s, sigma0 = null["prior_strength"], null["noise_std"]
    z = np.asarray(null["fine"]["z_mean"])
    n_out, n_in = np.asarray(null["fine"]["n_out_per_task"]), np.asarray(null["fine"]["n_in_per_task"])
    x_out, p_out = np.asarray(null["bins_out"]["z_mean"]), np.asarray(null["bins_out"]["p"])
    x_in, p_in = np.asarray(null["bins_in"]["z_mean"]), np.asarray(null["bins_in"]["p"])
    total = n_out.sum() + n_in.sum()

    def predicted(z_out: np.ndarray, z_in: np.ndarray) -> float:
        deleted = (n_out * np.interp(z_out, x_out, p_out)).sum() + (n_in * np.interp(z_in, x_in, p_in)).sum()
        return float(100 * deleted / total)

    out = {}
    for base, sigma in (("dt-n0d0", sigma0), ("dt-sigma0.005", 0.005), ("dt-sigma0.02", 0.02)):
        out[base] = predicted(sigma / sigma0 * (z + s) - s, sigma / sigma0 * (z - s) + s)
    out["dt-nonoise"] = predicted(np.full_like(z, const_shift / sigma0 - s), np.full_like(z, s - const_shift / sigma0))
    return out


def null_run(root: str | Path | None = None) -> str | None:
    """Return the run the shared-start null is measured on: the first of ``NULL_RUNS`` with the paper init and a task
    with masks, masks_init and masks_wanda, or None."""
    for run in NULL_RUNS:
        if tasks_with(run, ("masks", "masks_init", "masks_wanda"), root) and init_variant(run, root) == "paper":
            return run
    return None


def null_fingerprint(run: str, root: str | Path | None, n_masks: int, min_bin: int,
                     released: str | Path | None = None) -> dict:
    """Return what a cached null depends on: its parameters, run.json's args and the mask files' sizes and times,
    and with ``released`` (the scaled null) the released masks' root and their files' sizes and times."""
    files = {}
    tasks = tasks_with(run, ("masks", "masks_init", "masks_wanda"), root)
    for task in tasks:
        for kind in ("masks", "masks_init", "masks_wanda"):
            stat = (results.mask_dir(run, task, kind, root) / "model.safetensors").stat()
            files[f"{kind}/{paths.task_folder(task)}"] = [stat.st_size, stat.st_mtime_ns]
    released_files = None
    if released is not None:
        released_files = {}
        for task in tasks[:n_masks]:
            path = Path(released) / paths.task_folder(task) / "model.safetensors"
            stat = path.stat() if path.is_file() else None
            released_files[paths.task_folder(task)] = None if stat is None else [stat.st_size, stat.st_mtime_ns]
        released_files = {"root": portable_path(Path(released).resolve()), "files": released_files}
    args = run_args(run, root)
    return {"version": NULL_VERSION, "run": run, "root": portable_path(Path(root or runs_root()).resolve()),
            "n_masks": n_masks, "min_bin": min_bin,
            "args": {k: args.get(k) for k in ("noise_seed", "noise_std", "prior_strength", "init")},
            "files": files, "released": released_files}


def _same_null(cached: dict | None, fingerprint: dict) -> bool:
    """Whether a cached null's fingerprint serves ``fingerprint``: equal, or equal but for the released masks when
    the caller does not ask for them (``released`` None: a null computed with the scaled part serves it too)."""
    if not isinstance(cached, dict):
        return False
    if fingerprint.get("released") is None:
        return {**cached, "released": None} == fingerprint
    return cached == fingerprint


def cached_shared_start_null(run: str, root: str | Path | None = None, out: str | Path | None = FIGURE_DATA_DIR,
                             n_masks: int = len(paths.TASKS), min_bin: int = NULL_MIN_BIN,
                             released: str | Path | None = None) -> dict:
    """Return ``shared_start_null``, read from ``<out>/shared_start_null_<run>.json`` when that was computed from
    the same files and parameters (``null_fingerprint``), else computed (a few minutes for 14 tasks) and written.
    ``out=None`` computes it without reading or writing a cache. With ``released`` (the released masks' root) the
    null includes the part scaled to them (``scaled``), and a cache counts only if it was computed with the same
    released masks; without it, any cache of the same run and parameters counts (scaled part or not)."""
    path = None if out is None else Path(out) / f"shared_start_null_{run}.json"
    fingerprint = null_fingerprint(run, root, n_masks, min_bin, released)
    if path is not None and path.is_file():
        try:
            with open(path) as f:
                cached = json.load(f)
            if _same_null(cached.get("fingerprint"), fingerprint):
                return cached
        except (OSError, ValueError):
            pass
    null = {**shared_start_null(run, root, n_masks, min_bin, released=released), "fingerprint": fingerprint}
    null["logit_distance_predictions"] = logit_distance_predictions(null)
    if path is not None:
        _dump(null, path)
    return null


def usable_null(root: str | Path | None = None, out: str | Path | None = FIGURE_DATA_DIR,
                n_masks: int = len(paths.TASKS), released: str | Path | None = None) -> dict | None:
    """Return the cached shared-start null of ``null_run`` if its initial masks were reproduced exactly, else None
    (a printed note says why). ``out=None``: computed without a cache. ``released``: the released masks' root, for
    the null scaled to them (``cached_shared_start_null``)."""
    run = null_run(root)
    if run is None:
        return None
    null = cached_shared_start_null(run, root, out, n_masks, released=released)
    if not null["init_reproduced"]:
        print(f"shared-start null not used: the regenerated initial masks of {run} differ from masks_init in "
              f"{sum(null['init_mismatches'].values()):,} weights")
        return None
    return null


# ------------------------------------------------------------------------------------------------- outputs

def _dump(obj, path: Path) -> None:
    """Write JSON (numpy scalars converted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def _fmt(value, digits: int = 2) -> str:
    """Format a number for the printed reports ('-' for None or NaN)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:,.{digits}f}"


def print_dispersion(name: str, entry: dict) -> None:
    """Print one dispersion line (rows = neurons, columns = input features)."""
    print(f"  {name:<48} rows {_fmt(entry['row'])}   columns {_fmt(entry['col'])}   (largest column count "
          f"{entry['col_max']:,})")


def dispersion_reading(whole: dict, concentrated: dict, rest: dict, concentrated_name: str, rest_name: str) -> str:
    """Return a one-line reading of the dispersions: whether the input-feature (column) concentration of the whole
    masks sits in the concentrated part (its column dispersion above the whole's, the rest's below), and how the rest
    is spread over input features and neurons (about 1 = as uniform as a binomial; "over-dispersed" from 1.5)."""
    def spread(value: float, what: str) -> str:
        if not math.isfinite(value):
            return f"unknown across {what}"
        return f"{'near-uniform' if value < 1.5 else 'over-dispersed'} across {what} ({value:.2f})"

    located = concentrated["col"] > whole["col"] > rest["col"]  # False if any is NaN
    where = (f"sits in the {concentrated_name} (columns {_fmt(concentrated['col'])})" if located
             else f"is not located in the {concentrated_name} alone (columns {_fmt(concentrated['col'])})")
    return (f"reading (exploratory): the input-feature concentration of the whole masks (columns "
            f"{_fmt(whole['col'])}) {where}; {rest_name} is {spread(rest['col'], 'input features')} and "
            f"{spread(rest['row'], 'neurons')}")


def report_authors(masks_root: str, out: Path, root: str | Path | None = None) -> dict | None:
    """Run ``set_summary`` on the released masks, print the key numbers and write the JSON/CSV outputs.

    With a run that supports it under ``root`` (``usable_null``), also the shared-start null (exploratory) next to
    the pre-registered independence null, unscaled (the null run's own rates) and scaled to each released mask's
    count outside our Wanda set (``scaled``; CSV column ``expected_shared_start_scaled``), and the released masks'
    overlaps outside our Wanda sets. None (and a printed note) without at least two released masks.
    """
    masks = mask_set(masks_root)
    if len(masks) < 2:
        print(f"no released masks under {masks_root} (found {len(masks)}); nothing to do")
        return None
    summary = set_summary(masks)
    hist = summary["k_histogram"]
    null = usable_null(root, out, len(masks), released=masks_root) if root is not None else None
    scaled = null.get("scaled") if null is not None else None
    columns = {"k": hist["k"], "observed": hist["observed"], "expected_independent": hist["expected"]}
    if null is not None:
        columns["expected_shared_start"] = null["expected"]
        if scaled is not None:
            columns["expected_shared_start_scaled"] = scaled["expected"]
        stand_in = {task: wanda_stand_in(task, null["run"], root)[0] for task in [m.label for m in masks]}
        if all(stand_in.values()):
            outside = pairwise(masks, exclude=[stand_in[m.label] for m in masks])
            summary["pairwise"]["ratio_of_means_outside_wanda"] = float(outside["intersection"].mean()
                                                                        / outside["chance"].mean())
            summary["pairwise"]["mean_vs_chance_outside_wanda"] = float(outside["vs_chance"].mean())
            summary["pairwise"]["wanda_sets_from"] = null["run"]
        summary["shared_start_null"] = {key: null[key] for key in ("run", "description", "gpu", "expected",
                                                                     "expected_pooled", "pairwise", "p_by_z",
                                                                     "scaled", "scaled_missing")}
    _dump(summary, out / "forensics_authors.json")
    pd.DataFrame(columns).to_csv(out / "k_histogram_authors.csv", index=False)
    pd.DataFrame(summary["pairs"]).to_csv(out / "pairwise_authors.csv", index=False)
    print(f"{len(masks)} released masks; deleted fraction {100 * summary['fraction_min']:.3f}-"
          f"{100 * summary['fraction_max']:.3f}% (mean {100 * summary['fraction_mean']:.3f}%)")
    header = ("   independent (per-layer rates)" + ("   shared start (exploratory)" if null else "")
              + ("   scaled to the released masks   observed / scaled" if scaled else ""))
    print(f"  k     observed{header}")
    for k in range(len(hist["k"])):
        line = f"  {k:>2} {hist['observed'][k]:>12,} {hist['expected'][k]:>32,.1f}"
        if null:
            line += f" {null['expected'][k]:>28,.0f}"
        if scaled:
            ratio = hist["observed"][k] / scaled["expected"][k] if scaled["expected"][k] > 0 else float("nan")
            line += f" {scaled['expected'][k]:>32,.0f} {_fmt(ratio):>18}"
        print(line)
    if null is not None:
        print(f"  shared start: P(final deleted | z) of {null['run']}, whose masks delete "
              f"{null['observed_final_percent_mean']:.3f}% on average (released masks: "
              f"{100 * summary['fraction_mean']:.3f}%); k >= 9 depends on how the Wanda sets are modelled")
        if scaled is not None:
            factors = list(scaled["factors"].values())
            print(f"  scaled to the released masks: each task's P(final deleted | z) outside its Wanda set times "
                  f"{min(factors):.3f}-{max(factors):.3f}, so that the expected count outside the Wanda set equals "
                  f"the released mask's ({sum(scaled['released_outside_wanda'].values()):,} over "
                  f"{len(factors)} masks); tail set: {scaled['tail_set']}"
                  + (f"; out of reach (every tail bin at probability 1) for {', '.join(scaled['unreachable'])}"
                     if scaled["unreachable"] else ""))
        elif null.get("scaled_missing"):
            print(f"  no null scaled to the released masks: needs {null['scaled_missing']}")
    print(f"core (all {len(masks)}): {summary['core']:,}; union {summary['union']:,} "
          f"({100 * summary['union_fraction']:.2f}%)")
    pw = summary["pairwise"]
    print(f"pairwise: mean intersection {pw['mean_intersection']:,.0f} = {pw['ratio_of_means']:.1f}x chance (ratio of "
          f"means; mean of ratios {pw['mean_vs_chance']:.1f}x), Jaccard {pw['mean_jaccard']:.3f}; outside the core "
          f"{pw['mean_intersection_outside_core']:,.0f} = {pw['ratio_of_means_outside_core']:.1f}x "
          f"(mean of ratios {pw['mean_vs_chance_outside_core']:.1f}x)")
    if null is not None:
        expected = null["pairwise"]
        if "ratio_of_means_outside_wanda" in pw:
            print(f"  outside our Wanda sets ({null['run']}'s, standing in for the authors'): "
                  f"{pw['ratio_of_means_outside_wanda']:.1f}x chance (mean of ratios "
                  f"{pw['mean_vs_chance_outside_wanda']:.1f}x)")
        print(f"  shared-start null ({null['description']}): {expected['all']['ratio_of_means']:.1f}x chance for all "
              f"deletions, {expected['outside_wanda']['ratio_of_means']:.1f}x outside the Wanda sets; the "
              f"pre-registered independence null: 1x by definition")
        if scaled is not None:
            print(f"  scaled to the released masks: {scaled['pairwise']['all']['ratio_of_means']:.1f}x chance for "
                  f"all deletions (mean of ratios {scaled['pairwise']['all']['mean_of_ratios']:.1f}x), "
                  f"{scaled['pairwise']['outside_wanda']['ratio_of_means']:.1f}x outside the Wanda sets (mean of "
                  f"ratios {scaled['pairwise']['outside_wanda']['mean_of_ratios']:.1f}x)")
    disp = summary["dispersion"]
    print("dispersion (variance / binomial variance; rows = neurons, columns = input features; the core / rest "
          "split is exploratory):")
    print_dispersion("whole masks", disp["whole"])
    print_dispersion(f"core (deleted by all {len(masks)}; mostly the Wanda prior)", disp["core"])
    print_dispersion("each mask minus the core", disp["tail"])
    print("  " + dispersion_reading(disp["whole"], disp["core"], disp["tail"], "core", "each mask outside the core"))
    return summary


def print_transitions(run: str, init: str, trans: pd.DataFrame) -> None:
    """Print a run's transition totals with the init's prior set named."""
    t = trans.drop(columns="task").sum()

    def share(part: str, whole: str) -> str:
        return f"{100 * t[part] / t[whole]:.1f}%" if t[whole] else "-"

    prior = PRIOR_NAMES.get(init, "Wanda set")
    print(f"  final {t['final']:,} deleted ({100 * t['final'] / t['total']:.3f}%), initial {t['initial']:,}: kept "
          f"{t['kept']:,}, newly deleted {t['newly_deleted']:,}, restored {t['restored']:,}")
    if init in ("paper", "wanda_nonoise"):
        print(f"  prior = Wanda set: {share('wanda_kept', 'wanda')} deleted at the end; initial deletions outside it "
              f"({'noise' if init == 'paper' else 'none'}) {t['init_noise']:,}, "
              f"{share('init_noise_kept', 'init_noise')} still deleted; final outside the Wanda set "
              f"{share('outside_wanda', 'final')}")
    else:
        print(f"  prior = {prior}: {share('prior_kept', 'prior')} deleted at the end; the Wanda set (not used by "
              f"this init) {share('wanda_kept', 'wanda')} deleted at the end (P6: does DT find Wanda's weights)")


def _range_text(bounds) -> str:
    """Format a (low, high) range in % whose ends may be None (open)."""
    low, high = bounds
    if low is None:
        return f"<= {high:g}%"
    if high is None:
        return f">= {low:g}%"
    return f"{low:g}-{high:g}%"


def print_variants(rows: list[dict]) -> None:
    """Print the init-variant table, one line per run."""
    for row in rows:
        if not row["present"]:
            print(f"  {row['run']:<20} not run (no final masks pulled)")
            continue
        parts = [f"{row['n_tasks']} tasks" + (" (partial)" if row["partial"] else ""),
                 f"final {_fmt(row['final_mean'], 3)}% [{_fmt(row['final_min'], 3)}-{_fmt(row['final_max'], 3)}]",
                 f"start {_fmt(row['initial_mean'], 3)}%"]
        if "final_in_initial_share" in row:
            parts.append(f"initial deletions kept {_fmt(100 * row['initial_kept_share'], 1)}%; final: in initial "
                         f"{_fmt(100 * row['final_in_initial_share'], 1)}%, in Wanda "
                         f"{_fmt(100 * row['final_in_wanda_share'], 1)}%, Wanda deleted at end "
                         f"{_fmt(100 * row['wanda_deleted_at_end_share'], 1)}%; newly {row['newly_deleted']:,}, "
                         f"restored {row['restored']:,}")
        if "jaccard_vs_reference" in row:
            parts.append(f"J vs {row['vs_reference']} {_fmt(row['jaccard_vs_reference'], 4)} (repeat "
                         f"{_fmt(row['repeat_floor'], 4)}); initial J {_fmt(row['initial_jaccard_vs_reference'], 3)}")
        if "predicted_logit_distance" in row and row["base"] != "dt-n0d0":
            parts.append(f"logit-distance prediction {_fmt(row['predicted_logit_distance'], 3)}% (exploratory)")
        print(f"  {row['run']:<20} " + "; ".join(parts))
        checks = ", ".join(f"{name} {_range_text(c['range'])}: {'yes' if c['mean_in_range'] else 'no'}"
                           for name, c in row["p5"]["ranges"].items())
        print(f"  {'':<20} P5: {row['p5']['reading']}" + (f" [{checks}]" if checks else ""))


def print_cells(cells: dict, suffix: str = "", runs: list[str] | None = None) -> None:
    """Print a noise table's cells. With ``runs`` (the DT runs with final masks) a cell without a value names the
    runs it needs (``suffix`` added) that are not among them ("not run"), or else says why it is missing."""
    for cell, value in cells.items():
        if value is None and runs is not None:
            needs = NOISE_CELLS[cell][:2] if cell in NOISE_CELLS else ("dt-n0d0",)
            absent = [run + suffix for run in dict.fromkeys(needs) if run + suffix not in runs]
            print(f"  {cell:<32} " + (f"not run ({', '.join(absent)})" if absent else
                                      "missing (no released masks or no common tasks)" if cell in RELEASED_CELLS
                                      else "missing (no pairs of tasks)"))
            continue
        print(f"  {cell:<32} " + ("missing" if value is None else
                                  f"Jaccard {value['mean_jaccard']:.4f}  x chance {value['mean_vs_chance']:.1f} "
                                  f"(ratio of means {value['ratio_of_means']:.1f})  ({value['n_pairs']} pairs: "
                                  f"{' vs '.join(value['runs'])})") + (" [exploratory]" if cell in RELEASED_CELLS
                                                                       and value is not None else ""))


def report_runs(root, out: Path, masks_root: str | Path | None = None) -> dict:
    """Run the forensics of every pulled DT run, P5's tables per GPU type, our masks vs the released ones, the
    cross-GPU comparisons and the shared-start null; print and write ``forensics_runs.json`` and CSVs."""
    out = Path(out)
    masks_root = Path(masks_root or paths.default_authors_masks())
    have_released = len(results.tasks_with_masks(masks_root)) >= 2
    report = {"runs": {}, "noise_table": None, "noise_table_all_deletions": None, "by_gpu": {},
              "released_vs_runs": {}, "gpu_comparisons": [], "shared_start_null": None}
    runs = dt_runs(root)
    if not runs:
        print(f"no DT run with masks under {root}")
        _dump(report, out / "forensics_runs.json")
        return report
    transitions_by_run = {}
    for run in runs:
        tasks = results.tasks_with_masks(results.mask_root(run, "masks", root))
        entry = {"gpu": run_gpu(run, root), "init": init_variant(run, root), "tasks": tasks, "n_tasks": len(tasks),
                 "partial": len(tasks) < len(paths.TASKS)}
        print(f"{run} ({entry['gpu'] or 'GPU unknown'}, init {entry['init']}, {len(tasks)} of {len(paths.TASKS)} "
              f"tasks{', partial' if entry['partial'] else ''}):")
        trans = run_transitions(run, root)
        if trans is not None:
            transitions_by_run[run] = trans
            entry["transitions"] = trans.to_dict(orient="records")
            trans.to_csv(out / f"transitions_{run}.csv", index=False)
            print_transitions(run, entry["init"], trans)
        steps = step_sparsity(run, root)
        if steps is not None:
            entry["steps"] = steps.to_dict(orient="records")
        disp = run_dispersion(run, root)
        if disp is not None:
            entry["dispersion"] = disp
            print("  dispersion of the mask parts [exploratory] (variance / binomial variance; rows = neurons, "
                  "columns = input features):")
            for name in ("final", "wanda", "final_outside_wanda", "initial_outside_wanda", "newly_deleted"):
                print_dispersion(f"  {name.replace('_', ' ')}", disp[name])
            print("  " + dispersion_reading(disp["final"], disp["wanda"], disp["final_outside_wanda"], "Wanda set",
                                            "the final mask outside it"))
        masks = mask_set(results.mask_root(run, "masks", root))
        if len(masks) >= 2:
            entry["set"] = {key: value for key, value in set_summary(masks).items()
                            if key not in ("pairs", "pairs_outside_core")}
        report["runs"][run] = entry

    null = usable_null(root, out, released=masks_root if have_released else None)
    predictions = None
    if null is not None:
        predictions = null.get("logit_distance_predictions") or logit_distance_predictions(null)
        report["shared_start_null"] = {key: null[key] for key in null if key not in ("bins_out", "bins_in", "fine",
                                                                                      "fingerprint")}
        print(f"shared-start null from {null['run']} ({null['gpu']}; {len(null['tasks'])} tasks; initial masks "
              f"regenerated with 0 mismatches) [exploratory]:")
        for row in null["p_by_z"]["outside_wanda"]:
            print(f"  P(final deleted | z in [{row['z_low']}, {row['z_high']})) outside Wanda = "
                  f"{100 * row['p_final_deleted']:.3f}%  ({row['weights']:,} weight-tasks)")
        print(f"  inside Wanda: z < {null['prior_strength']}: {100 * null['p_by_z']['inside_wanda_below_prior']:.2f}%"
              f", z >= {null['prior_strength']}: {100 * null['p_by_z']['inside_wanda_at_or_above_prior']:.2f}%; "
              f"newly deleted with z < -1: {100 * null['newly_deleted_z']['share_z_below_minus_1']:.2f}% (z < 0: "
              f"{100 * null['newly_deleted_z']['share_z_below_0']:.2f}%; all weights with z < -1: "
              f"{100 * null['newly_deleted_z']['weights_share_z_below_minus_1']:.2f}%)")
        own = report["runs"].get(null["run"], {}).get("set")
        if own is not None and len(own["k_histogram"]["k"]) == len(null["k"]):
            print(f"  k   {null['run']} observed   shared start   independent ({null['run']}'s per-layer rates)")
            for k in range(1, len(null["k"])):
                print(f"  {k:>2} {own['k_histogram']['observed'][k]:>16,} {null['expected'][k]:>14,.0f} "
                      f"{own['k_histogram']['expected'][k]:>20,.1f}")
            print(f"  pairwise x chance (ratio of means): observed {own['pairwise']['ratio_of_means']:.1f}x all "
                  f"deletions; shared-start null {null['pairwise']['all']['ratio_of_means']:.1f}x all, "
                  f"{null['pairwise']['outside_wanda']['ratio_of_means']:.1f}x outside the Wanda sets")
        print("  logit-distance predictions of the final sparsity (exploratory): " + ", ".join(
            f"{base} {value:.3f}%" for base, value in predictions.items())
              + f" (observed {null['run']}: {null['observed_final_percent_mean']:.3f}%)")

    for suffix in run_suffixes(root):
        gpu = gpu_label(suffix, root)
        released_root = masks_root if have_released else None
        block = {"suffix": suffix, "gpu": gpu,
                 "noise_table": noise_table(root, True, suffix, released_root),
                 "noise_table_all_deletions": noise_table(root, False, suffix, released_root),
                 "variants": variant_table(root, suffix, transitions_by_run, predictions)}
        report["by_gpu"][gpu] = block
        if suffix == "":
            report["noise_table"] = block["noise_table"]
            report["noise_table_all_deletions"] = block["noise_table_all_deletions"]
        print(f"P5 overlaps outside the Wanda sets, {gpu} runs (suffix '{suffix}'):")
        print_cells(block["noise_table"]["cells"], suffix, runs)
        for ratio in block["noise_table"]["ratios"]:
            released = {ratio["numerator"], ratio["denominator"]} & set(RELEASED_CELLS)
            print(f"  ratio of mean Jaccard, {ratio['comparison']}: {ratio['ratio']:.2f}"
                  + (" [exploratory]" if released else ""))
        print(f"P5 initialisation variants, {gpu} runs (final %, mean over tasks [range]):")
        print_variants(block["variants"])
        pd.DataFrame([{k: v for k, v in row.items() if k != "p5"} | {"p5_reading": row.get("p5", {}).get("reading")}
                      for row in block["variants"]]).to_csv(out / f"variants_{gpu}.csv", index=False)

    if have_released:
        for run in NULL_RUNS:
            if run not in runs:
                continue
            entry = {kind: released_vs_run(run, root, masks_root, outside_wanda=outside)
                     for kind, outside in (("outside_wanda", True), ("whole", False))}
            report["released_vs_runs"][run] = entry
            parts = []
            for kind, value in entry.items():
                for cell in ("same_task", "diff_task"):
                    if value and value[cell]:
                        n = value[cell]["n_pairs"]
                        parts.append(f"{kind.replace('_', ' ')}, {cell.replace('_', ' ')}: Jaccard "
                                     f"{value[cell]['mean_jaccard']:.4f}, x chance {value[cell]['mean_vs_chance']:.2f}"
                                     f" ({n} pair{'s' if n != 1 else ''})")
            print(f"{run} vs the released masks ({RELEASED_LABEL}) [exploratory]:")
            for part in parts:
                print(f"  {part}")
    for run_a, run_b, what in GPU_COMPARISONS:
        if run_a in runs and run_b in runs and (comparison := gpu_comparison(run_a, run_b, root)) is not None:
            comparison["what"] = what
            report["gpu_comparisons"].append(comparison)
            n = len(comparison["tasks"])
            print(f"{run_a} vs {run_b} ({what}; {n} task{'s' if n != 1 else ''}): Wanda sets differ in "
                  f"{comparison['wanda_differing_bits']:,} bits, initial masks in "
                  f"{comparison['init_differing_bits']:,}; "
                  f"final masks Jaccard outside Wanda {comparison['final_outside_wanda']['mean_jaccard']:.4f}, "
                  f"whole {comparison['final_whole']['mean_jaccard']:.4f} [exploratory]")
    _dump(report, out / "forensics_runs.json")
    return report


def report_null(run: str | None, root, out: Path, masks_root: str | Path | None = None) -> dict | None:
    """Compute (or read the cached) shared-start null of a run and print its summary; with the released masks under
    ``masks_root`` (at least two), also the null scaled to them."""
    run = run or null_run(root)
    if run is None:
        print(f"no paper-init DT run with masks, masks_init and masks_wanda under {root} ({', '.join(NULL_RUNS)})")
        return None
    released = masks_root if masks_root is not None and len(results.tasks_with_masks(masks_root)) >= 2 else None
    null = cached_shared_start_null(run, root, out, released=released)
    print(f"{null['description']} ({null['gpu']}, {len(null['tasks'])} tasks); initial-mask mismatches "
          f"{null['init_mismatches']}")
    for k, value in zip(null["k"], null["expected"], strict=True):
        print(f"  k={k:>2}: expected {value:>16,.1f}")
    print(f"  pairwise x chance (ratio of means): all {null['pairwise']['all']['ratio_of_means']:.2f}x, outside the "
          f"Wanda sets {null['pairwise']['outside_wanda']['ratio_of_means']:.2f}x")
    if null.get("scaled") is not None:
        scaled = null["scaled"]
        print(f"  scaled to the released masks ({scaled['released_root']}): "
              + ", ".join(f"k={k} {value:,.0f}" for k, value in zip(scaled["k"], scaled["expected"], strict=True))
              + f"; pairwise x chance all {scaled['pairwise']['all']['ratio_of_means']:.2f}x, outside the Wanda sets "
              f"{scaled['pairwise']['outside_wanda']['ratio_of_means']:.2f}x")
    print("  logit-distance predictions (exploratory): " + ", ".join(
        f"{base} {value:.3f}%" for base, value in null["logit_distance_predictions"].items()))
    return null


def main(argv: list[str] | None = None) -> None:
    """CLI: forensics of the released masks (``authors``), of the pulled DT runs (``runs``), or the null alone."""
    parser = argparse.ArgumentParser(description="Mask forensics on bit-packed masks.")
    parser.add_argument("what", choices=["authors", "runs", "null"])
    parser.add_argument("--masks", default=None, help="released masks (default $DL3_DATA/authors_masks)")
    parser.add_argument("--root", default=None, help="runs root (default $DL3_RESULTS/runs)")
    parser.add_argument("--run", default=None, help="null: the run to measure P(deleted | z) on (default: "
                                                    f"the first of {', '.join(NULL_RUNS)})")
    parser.add_argument("--out", default=str(FIGURE_DATA_DIR))
    args = parser.parse_args(argv)
    out = Path(args.out)
    os.makedirs(out, exist_ok=True)
    root = args.root or runs_root()
    if args.what == "authors":
        report_authors(args.masks or paths.default_authors_masks(), out, root)
    elif args.what == "runs":
        report_runs(root, out, args.masks)
    else:
        report_null(args.run, root, out, args.masks or paths.default_authors_masks())


if __name__ == "__main__":
    main()
