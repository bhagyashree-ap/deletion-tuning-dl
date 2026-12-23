"""Deletion masks: I/O in the authors' format, the evaluation-time transforms, and mask statistics.

A mask is a dict ``"<module>.weight" -> bool KEEP tensor`` (True keeps the weight), the format of the authors' code
(deleting-weights, MIT: ``learnable_sparsity/sparse_linear.py`` ``extract_all_masks`` / ``save_mask`` and
``apply_mask.py`` ``load_mask`` / ``apply_mask``). On disk a mask folder holds ``model.safetensors`` (bit-packed,
zstd-compressed bits) and ``config.json``; saving and loading call the authors' functions, so our masks and their
released ones are interchangeable. For Llama 3.2 1B a mask covers the 16 gate_proj layers, each [8192, 2048].
The deletions of a mask are ``D = ~keep``.
"""

import os
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn

import apply_mask
from learnable_sparsity import sparse_linear
from learnable_sparsity.sparse_linear import SparseLinear

from dmask import paths

TRANSFORMS = ("none", "core_only", "tail_only", "half", "random_count")


def load(mask_dir: str) -> dict[str, torch.Tensor]:
    """Load a mask folder (the authors' ``apply_mask.load_mask``)."""
    return apply_mask.load_mask(mask_dir=mask_dir)


def save(keep: dict[str, torch.Tensor], mask_dir: str) -> None:
    """Save a mask folder (the authors' ``sparse_linear.save_mask``; creates the folder)."""
    sparse_linear.save_mask(mask=keep, save_path=mask_dir)


def task_mask_dir(root: str, task: str) -> str:
    """Return the folder of a task's mask under a mask root (``<root>/<task_folder>``)."""
    return os.path.join(root, paths.task_folder(task))


def load_task_mask(root: str, task: str) -> dict[str, torch.Tensor]:
    """Load a task's mask from a mask root."""
    return load(task_mask_dir(root, task))


def tasks_under(root: str) -> list[str]:
    """Return the tasks (in task order) that have a mask folder under ``root``."""
    return [task for task in paths.TASKS if os.path.isfile(os.path.join(task_mask_dir(root, task), "config.json"))]


def sparse_layers(model: nn.Module) -> list[tuple[str, SparseLinear]]:
    """Return the model's masked layers as ``(name, layer)`` pairs, in ``model.named_modules()`` order."""
    return [(name, module) for name, module in model.named_modules() if isinstance(module, SparseLinear)]


def from_logits(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return the hard mask (KEEP = logit > 0) of a model's masked layers on the CPU, keyed like the authors'.

    Unlike the authors' ``extract_all_masks``, the module's train/eval mode is left unchanged, so this can be called
    in the middle of training; the content is the same.
    """
    return {f"{name}.weight": sparse_linear.local_hard_mask(module=layer).view(layer.diff_mask.initial_mask_size).cpu()
            for name, layer in sparse_layers(model)}


@torch.no_grad()
def logit_sparsity(model: nn.Module) -> tuple[float, dict[str, float]]:
    """Return the fraction of mask logits <= 0 (deleted in the hard mask), overall and per masked layer."""
    deleted, total, per_layer = 0, 0, {}
    for name, layer in sparse_layers(model):
        gate = layer.diff_mask.gate
        count = int((gate <= 0).sum())
        per_layer[name] = count / gate.numel()
        deleted += count
        total += gate.numel()
    return deleted / total, per_layer


def count_deleted(keep: dict[str, torch.Tensor]) -> int:
    """Return the number of weights a mask deletes."""
    return sum(int((~kept).sum()) for kept in keep.values())


def deleted_fraction(keep: dict[str, torch.Tensor]) -> float:
    """Return the fraction of the masked weights that a mask deletes."""
    return count_deleted(keep) / sum(kept.numel() for kept in keep.values())


def deleted_fraction_per_layer(keep: dict[str, torch.Tensor]) -> dict[str, float]:
    """Return the deleted fraction of each layer of a mask."""
    return {name: int((~kept).sum()) / kept.numel() for name, kept in keep.items()}


def core_deletions(masks: Iterable[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Return the core of a set of masks: per layer, True where every mask deletes the weight."""
    core: dict[str, torch.Tensor] = {}
    for keep in masks:
        if core and set(keep) != set(core):
            raise ValueError("masks cover different layers")
        for name, kept in keep.items():
            core[name] = ~kept if name not in core else core[name] & ~kept
    if not core:
        raise ValueError("no masks given")
    return core


def random_positions(numel: int, count: int, generator: torch.Generator) -> torch.Tensor:
    """Return a flat bool tensor of ``numel`` entries with ``count`` True positions, uniformly at random."""
    out = torch.zeros(numel, dtype=torch.bool)
    out[torch.randperm(numel, generator=generator)[:count]] = True
    return out


def random_half(deleted: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Return a uniformly random subset of floor(|deleted| / 2) of the True positions of ``deleted``."""
    positions = deleted.flatten().nonzero().squeeze(1)
    out = torch.zeros(deleted.numel(), dtype=torch.bool)
    out[positions[torch.randperm(len(positions), generator=generator)[:len(positions) // 2]]] = True
    return out.view(deleted.shape)


def transform(keep: dict[str, torch.Tensor], name: str, core: dict[str, torch.Tensor] | None = None,
              generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Return a new KEEP mask whose deletions are a transform of the mask's deletions D, layer by layer.

    - ``none``: D.
    - ``core_only``: C, the core (weights deleted by every mask of a set, ``core_deletions``).
    - ``tail_only``: D minus C.
    - ``half``: a uniformly random half of D in each layer (floor(|D_layer| / 2) weights).
    - ``random_count``: |D_layer| uniformly random weights of each layer.

    The random transforms draw from ``generator`` (a seeded CPU ``torch.Generator``), layers in sorted name order.
    """
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}; expected one of {TRANSFORMS}")
    if name in ("core_only", "tail_only") and core is None:
        raise ValueError(f"{name} needs the core")
    if name in ("half", "random_count") and generator is None:
        raise ValueError(f"{name} needs a generator")
    out = {}
    for layer in sorted(keep):
        deleted = ~keep[layer]
        if name == "none":
            new = deleted
        elif name == "core_only":
            new = core[layer].clone()
        elif name == "tail_only":
            new = deleted & ~core[layer]
        elif name == "half":
            new = random_half(deleted, generator)
        else:  # random_count
            new = random_positions(deleted.numel(), int(deleted.sum()), generator).view(deleted.shape)
        out[layer] = ~new
    return out


def overlap(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, float]:
    """Compare two masks' deletions: intersection, union, Jaccard index, and intersection over chance.

    Chance is the expected intersection if the two masks deleted independently at their per-layer rates
    (sum over layers of |D_a| * |D_b| / n).
    """
    intersection, union, chance = 0, 0, 0.0
    for name in a:
        da, db = ~a[name], ~b[name]
        intersection += int((da & db).sum())
        union += int((da | db).sum())
        chance += int(da.sum()) * int(db.sum()) / da.numel()
    return {"intersection": intersection, "union": union,
            "jaccard": intersection / union if union else float("nan"),
            "vs_chance": intersection / chance if chance else float("nan")}


def poisson_binomial(probs: list[float]) -> np.ndarray:
    """Return P(K = k) for k = 0..len(probs), where K counts successes of independent Bernoulli(p_i) trials."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
    return dist


def k_histogram(masks: Iterable[dict[str, torch.Tensor]]) -> dict[str, list]:
    """Count the weights deleted by exactly k of the masks (k = 0..M), and the count expected if independent.

    The expectation treats the masks as deleting independently at their own per-layer rates (a Poisson-binomial
    distribution per layer, summed over layers). Masks are read one at a time.
    """
    counts: dict[str, torch.Tensor] = {}
    rates: dict[str, list[float]] = {}
    for keep in masks:
        if counts and set(keep) != set(counts):
            raise ValueError("masks cover different layers")
        for name, kept in keep.items():
            deleted = (~kept).to(torch.uint8)
            counts[name] = deleted if name not in counts else counts[name] + deleted
            rates.setdefault(name, []).append(int(deleted.sum()) / deleted.numel())
    n_masks = len(next(iter(rates.values())))
    observed = np.zeros(n_masks + 1, dtype=np.int64)
    expected = np.zeros(n_masks + 1)
    for name, count in counts.items():
        observed += np.bincount(count.flatten().numpy(), minlength=n_masks + 1)
        expected += count.numel() * poisson_binomial(rates[name])
    return {"k": list(range(n_masks + 1)), "observed": observed.tolist(), "expected": expected.tolist()}
