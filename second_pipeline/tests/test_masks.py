"""Tests for dmask.masks: the authors' mask format, hard masks from logits, transforms and statistics."""

import math
import os

import apply_mask
import numpy as np
import pytest
import torch
from learnable_sparsity.differentiable_mask import DifferentiableMask
from learnable_sparsity.sparse_linear import convert_to_sparse_model, extract_all_masks
from transformers import LlamaForCausalLM

from dmask import masks, paths

SHAPES = {"model.layers.0.mlp.gate_proj.weight": (64, 32), "model.layers.1.mlp.gate_proj.weight": (32, 48)}


def random_mask(seed: int, fraction: float = 0.3) -> dict[str, torch.Tensor]:
    """A random KEEP mask over SHAPES deleting about ``fraction`` of the weights."""
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.rand(shape, generator=generator) >= fraction for name, shape in SHAPES.items()}


def deleted_per_layer(keep: dict[str, torch.Tensor]) -> dict[str, int]:
    """Number of deleted weights per layer."""
    return {name: int((~kept).sum()) for name, kept in keep.items()}


def test_save_load_round_trip_in_the_authors_format(tmp_path):
    keep = random_mask(0) | {"model.layers.2.mlp.gate_proj.weight": torch.rand(paths.GATE_SHAPE) > 0.01}
    masks.save(keep, str(tmp_path / "m"))
    assert sorted(os.listdir(tmp_path / "m")) == ["config.json", "model.safetensors"]
    assert apply_mask.is_mask(str(tmp_path / "m"))
    loaded = masks.load(str(tmp_path / "m"))
    assert loaded.keys() == keep.keys()
    assert all(torch.equal(loaded[name], keep[name]) and loaded[name].dtype == torch.bool for name in keep)
    assert masks.tasks_under(str(tmp_path)) == []
    masks.save(keep, masks.task_mask_dir(str(tmp_path / "root"), "computer science"))
    assert masks.tasks_under(str(tmp_path / "root")) == ["computer science"]
    assert masks.load_task_mask(str(tmp_path / "root"), "computer science").keys() == keep.keys()


def test_the_authors_released_masks_decode():
    root = paths.default_authors_masks()
    if masks.tasks_under(root) != list(paths.TASKS):
        pytest.skip("the authors' masks are not fetched")
    for task in paths.TASKS:
        keep = masks.load_task_mask(root, task)
        assert sorted(keep) == sorted(f"model.layers.{i}.mlp.gate_proj.weight" for i in range(paths.GATE_LAYERS))
        assert all(tuple(kept.shape) == paths.GATE_SHAPE for kept in keep.values())
        assert 0.0070 <= masks.deleted_fraction(keep) <= 0.0100, task


@pytest.fixture
def sparse_model(tiny_config) -> torch.nn.Module:
    """A tiny Llama with masked gate_proj layers and random logits."""
    torch.manual_seed(0)
    model = LlamaForCausalLM(tiny_config)
    convert_to_sparse_model(model, target_modules=["gate_proj"], sharpness=[100.0, 1000.0], total_steps=10)
    for _, layer in masks.sparse_layers(model):
        layer.diff_mask.gate.data.normal_(0.0, 0.01)
    return model


def test_hard_mask_from_logits_keeps_the_mode(sparse_model):
    sparse_model.train()
    keep = masks.from_logits(sparse_model)
    assert sparse_model.training
    assert all(m.training for m in sparse_model.modules() if isinstance(m, DifferentiableMask))
    theirs = extract_all_masks(sparse_model)  # the authors' extraction (switches to eval mode)
    assert keep.keys() == theirs.keys() and all(torch.equal(keep[k], theirs[k]) for k in keep)
    overall, per_layer = masks.logit_sparsity(sparse_model)
    assert overall == pytest.approx(masks.deleted_fraction(keep))
    assert list(per_layer.values()) == pytest.approx(list(masks.deleted_fraction_per_layer(keep).values()))


def test_transforms_exact_counts_per_layer():
    task_masks = [random_mask(seed, fraction=0.6) for seed in range(3)]
    core = masks.core_deletions(task_masks)
    keep = task_masks[0]
    deleted = {name: ~kept for name, kept in keep.items()}
    assert all(not (core[n] & ~deleted[n]).any() for n in SHAPES)  # the core is inside every mask's deletions
    unchanged = masks.transform(keep, "none")
    assert unchanged.keys() == keep.keys() and all(torch.equal(unchanged[n], keep[n]) for n in SHAPES)

    core_only = masks.transform(keep, "core_only", core=core)
    tail_only = masks.transform(keep, "tail_only", core=core)
    for name in SHAPES:
        assert torch.equal(~core_only[name], core[name])
        assert torch.equal(~tail_only[name], deleted[name] & ~core[name])
    assert deleted_per_layer(tail_only) == {n: int(deleted[n].sum()) - int(core[n].sum()) for n in SHAPES}

    half = masks.transform(keep, "half", generator=torch.Generator().manual_seed(0))
    assert deleted_per_layer(half) == {n: int(deleted[n].sum()) // 2 for n in SHAPES}
    assert all(not (~half[n] & ~deleted[n]).any() for n in SHAPES)  # a subset of D

    random_count = masks.transform(keep, "random_count", generator=torch.Generator().manual_seed(0))
    assert deleted_per_layer(random_count) == deleted_per_layer(keep)
    assert any(not torch.equal(random_count[n], keep[n]) for n in SHAPES)

    # Same seed, same draw; another seed, another draw.
    for name in ("half", "random_count"):
        again = masks.transform(keep, name, generator=torch.Generator().manual_seed(0))
        other = masks.transform(keep, name, generator=torch.Generator().manual_seed(1))
        draw = half if name == "half" else random_count
        assert all(torch.equal(again[n], draw[n]) for n in SHAPES)
        assert any(not torch.equal(other[n], draw[n]) for n in SHAPES)

    with pytest.raises(ValueError):
        masks.transform(keep, "core_only")
    with pytest.raises(ValueError):
        masks.transform(keep, "half")
    with pytest.raises(ValueError):
        masks.transform(keep, "shuffle")


def test_overlap_statistics():
    a = {"w": torch.tensor([False, False, True, True, True, True, True, True])}  # deletes 0, 1
    b = {"w": torch.tensor([False, True, False, True, True, True, True, True])}  # deletes 0, 2
    stats = masks.overlap(a, b)
    assert stats["intersection"] == 1 and stats["union"] == 3
    assert stats["jaccard"] == pytest.approx(1 / 3)
    assert stats["vs_chance"] == pytest.approx(1 / (2 * 2 / 8))
    assert masks.deleted_fraction(a) == 0.25 and masks.count_deleted(a) == 2


def test_poisson_binomial():
    p = [0.1] * 6
    assert masks.poisson_binomial(p) == pytest.approx([math.comb(6, k) * 0.1**k * 0.9**(6 - k) for k in range(7)])
    dist = masks.poisson_binomial([0.2, 0.5, 0.9])
    assert dist.sum() == pytest.approx(1.0)
    assert dist[3] == pytest.approx(0.2 * 0.5 * 0.9) and dist[0] == pytest.approx(0.8 * 0.5 * 0.1)


def test_k_histogram_counts_and_independent_expectation():
    task_masks = [random_mask(seed, fraction=0.2 + 0.1 * seed) for seed in range(4)]
    hist = masks.k_histogram(iter(task_masks))
    stacked = {n: torch.stack([~m[n] for m in task_masks]).sum(0) for n in SHAPES}
    brute = np.zeros(5, dtype=int)
    for count in stacked.values():
        brute += np.bincount(count.flatten().numpy(), minlength=5)
    assert hist["k"] == [0, 1, 2, 3, 4] and hist["observed"] == brute.tolist()
    total = sum(math.prod(shape) for shape in SHAPES.values())
    assert sum(hist["expected"]) == pytest.approx(total)
    expected_deleted = sum(sum(int((~m[n]).sum()) for m in task_masks) for n in SHAPES)  # E[sum of k] is exact
    assert sum(k * e for k, e in zip(hist["k"], hist["expected"])) == pytest.approx(expected_deleted)
