"""Tests for dmask.init: seeded CPU noise, the four initialisation variants, and the zero-noise trap."""

from functools import partial
from unittest import mock

import pytest
import sft_data
import torch
import wanda_calibration
from learnable_sparsity.sparse_linear import convert_to_sparse_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from dmask import init, masks

ETA = 0.05  # a larger init_sparsity than the paper's 1/2048, so the tiny model has enough deletions to check


@pytest.fixture
def sparse_tiny(tiny_model_dir) -> torch.nn.Module:
    """A fresh bf16 tiny Llama with masked gate_proj layers (as train.py builds it)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, torch_dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad = False
    convert_to_sparse_model(model, target_modules=["gate_proj"], sharpness=[100.0, 1000.0], total_steps=10)
    return model


@pytest.fixture(scope="module")
def calib_set(splits) -> list[dict]:
    """A few real training samples for the Wanda calibration."""
    return splits.train_set(task="other")[:16]


def gates(model) -> list[torch.Tensor]:
    """Copies of the model's mask logits, layer by layer."""
    return [layer.diff_mask.gate.detach().clone() for _, layer in masks.sparse_layers(model)]


def test_noise_depends_only_on_the_noise_seed(sparse_tiny):
    torch.manual_seed(123)
    state = torch.get_rng_state()
    init.draw_noise(sparse_tiny, noise_seed=0, noise_std=0.01)
    assert torch.equal(torch.get_rng_state(), state)  # the global RNG is neither used nor changed
    first = gates(sparse_tiny)
    generator = torch.Generator().manual_seed(0)
    expected = [torch.randn(g.numel(), generator=generator) * 0.01 for g in first]  # layer by layer, module order
    assert all(torch.equal(g, e) for g, e in zip(first, expected))
    torch.manual_seed(999)
    torch.rand(1000)
    init.draw_noise(sparse_tiny, noise_seed=0, noise_std=0.01)
    assert all(torch.equal(g, f) for g, f in zip(gates(sparse_tiny), first))
    init.draw_noise(sparse_tiny, noise_seed=1, noise_std=0.01)
    assert not torch.equal(gates(sparse_tiny)[0], first[0])
    init.clear_logits(sparse_tiny)
    assert all(not g.any() for g in gates(sparse_tiny))


def deletions_of(model, calib_set, tokenizer) -> dict[str, torch.Tensor]:
    """The Wanda deletion set of the calibration samples at ETA."""
    return init.wanda_deletions(model, calib_set, batch_size=4, pad_token_id=tokenizer.pad_token_id,
                                device=torch.device("cpu"), init_sparsity=ETA)


def test_paper_init_equals_the_authors(tiny_model_dir, calib_set, tokenizer):
    def fresh():
        model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, torch_dtype=torch.bfloat16)
        convert_to_sparse_model(model, target_modules=["gate_proj"], sharpness=[100.0, 1000.0], total_steps=10)
        init.draw_noise(model, noise_seed=0, noise_std=0.01)
        return model

    theirs, ours = fresh(), fresh()
    loader = DataLoader(calib_set, batch_size=4, shuffle=False,
                        collate_fn=partial(sft_data.collate_train, pad_token_id=tokenizer.pad_token_id))
    scores = wanda_calibration.compute_wanda_scores(model=theirs, dataloader=loader, device=torch.device("cpu"),
                                                    num_samples=len(calib_set), target_modules=["gate_proj"])
    wanda_calibration.init_masks_from_wanda(model=theirs, wanda_scores=scores, init_sparsity=ETA, prior_strength=3.0)
    deletions = deletions_of(ours, calib_set, tokenizer)
    init.set_task_logits(ours, "paper", deletions, prior_strength=3.0, const_shift=0.03, noise_seed=0)
    assert all(torch.equal(a, b) for a, b in zip(gates(theirs), gates(ours)))


@pytest.mark.parametrize("variant,noise_std", [("paper", 0.01), ("paper", 0.005), ("paper", 0.02),
                                               ("wanda_nonoise", 0.0), ("random_pos", 0.0), ("keep_all", 0.0)])
def test_initial_sparsity_of_each_variant(variant, noise_std, sparse_tiny, calib_set, tokenizer):
    if variant == "paper":
        init.draw_noise(sparse_tiny, noise_seed=0, noise_std=noise_std)
    else:
        init.clear_logits(sparse_tiny)
    deletions = deletions_of(sparse_tiny, calib_set, tokenizer)
    per_layer_wanda = {name: int(d.sum()) for name, d in deletions.items()}
    assert all(count == int(d.numel() * ETA) - 1 for count, d in zip(per_layer_wanda.values(), deletions.values()))
    shifted = init.set_task_logits(sparse_tiny, variant, deletions, prior_strength=3.0, const_shift=0.03,
                                   noise_seed=0)
    report = init.initial_report(sparse_tiny, variant, deletions, prior_strength=3.0, sharpness_start=100.0)
    assert report["ok"], report
    hard = {name: ~keep.flatten() for name, keep in masks.from_logits(sparse_tiny).items()}  # deleted, per layer
    if variant == "paper":
        expected = ETA * 0.99865 + (1 - ETA) * 0.00135  # eta*Phi(3) + (1-eta)*Phi(-3); the shift scales with std
        assert abs(report["sparsity"] - expected) < 0.004
    elif variant == "keep_all":
        assert report["deleted"] == 0 and report["mean_soft_mask"] == pytest.approx(torch.sigmoid(torch.tensor(3.0)))
    else:
        # Exactly the shifted positions are deleted, with the Wanda count in every layer.
        assert all(torch.equal(hard[f"{name}.weight"], shifted[name]) for name in shifted)
        assert {name: int(s.sum()) for name, s in shifted.items()} == per_layer_wanda
        assert report["deleted"] == sum(per_layer_wanda.values())
        same = all(torch.equal(shifted[name], deletions[name]) for name in deletions)
        assert same == (variant == "wanda_nonoise")


def test_random_positions_are_reproducible(sparse_tiny, calib_set, tokenizer):
    deletions = deletions_of(sparse_tiny, calib_set, tokenizer)
    a = init.random_deletions(sparse_tiny, deletions, seed=0)
    b = init.random_deletions(sparse_tiny, deletions, seed=0)
    c = init.random_deletions(sparse_tiny, deletions, seed=1)
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert any(not torch.equal(a[n], c[n]) for n in a)


def test_the_authors_prior_is_never_applied_to_noise_free_logits(sparse_tiny, calib_set, tokenizer):
    deletions = deletions_of(sparse_tiny, calib_set, tokenizer)
    stds_at_call = []
    real_prior = wanda_calibration.apply_wanda_prior

    def spy(model, deletions, prior_strength):
        stds_at_call.append(min(layer.diff_mask.gate.std().item() for _, layer in masks.sparse_layers(model)))
        return real_prior(model=model, deletions=deletions, prior_strength=prior_strength)

    with mock.patch.object(wanda_calibration, "apply_wanda_prior", spy):
        for variant in ("wanda_nonoise", "random_pos", "keep_all"):
            init.clear_logits(sparse_tiny)
            init.set_task_logits(sparse_tiny, variant, deletions, prior_strength=3.0, const_shift=0.03, noise_seed=0)
        assert stds_at_call == []
        init.clear_logits(sparse_tiny)
        with pytest.raises(ValueError, match="noisy logits"):
            init.set_task_logits(sparse_tiny, "paper", deletions, prior_strength=3.0, const_shift=0.03, noise_seed=0)
        assert stds_at_call == []
        init.draw_noise(sparse_tiny, noise_seed=0, noise_std=0.01)
        init.set_task_logits(sparse_tiny, "paper", deletions, prior_strength=3.0, const_shift=0.03, noise_seed=0)
        assert len(stds_at_call) == 1 and stds_at_call[0] > 0


def test_expected_initial_sparsity_at_the_paper_settings():
    # One real-size gate_proj layer: Wanda deletes k - 1 = 8,191 of 16,777,216 weights (eta = 1/2048).
    deleted = torch.zeros(8192 * 2048, dtype=torch.bool)
    deleted[:8191] = True
    mean, tolerance = init.expected_deleted("paper", {"layer": deleted}, prior_strength=3.0)
    assert mean / deleted.numel() == pytest.approx(0.001837, abs=2e-6)  # 0.184% (DESIGN section 6)
    assert 0 < tolerance < 0.05 * mean  # 6 binomial sd: ~3% of the mean for one layer, ~0.7% for all 16
    assert init.expected_deleted("wanda_nonoise", {"layer": deleted}, 3.0) == (8191.0, 0.0)
    assert init.expected_deleted("random_pos", {"layer": deleted}, 3.0) == (8191.0, 0.0)
    assert init.expected_deleted("keep_all", {"layer": deleted}, 3.0) == (0.0, 0.0)


def test_keep_mask_is_the_authors_format(sparse_tiny, calib_set, tokenizer):
    deletions = deletions_of(sparse_tiny, calib_set, tokenizer)
    keep = init.keep_mask(sparse_tiny, deletions)
    for name, layer in masks.sparse_layers(sparse_tiny):
        assert keep[f"{name}.weight"].shape == layer.weight.shape
        assert torch.equal(~keep[f"{name}.weight"].flatten(), deletions[name])
