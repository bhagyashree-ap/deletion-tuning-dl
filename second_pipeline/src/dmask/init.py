"""Initial mask logits for Deletion Tuning: the paper's noisy Wanda prior and three noise-free controls.

The authors (deleting-weights, MIT: ``learnable_sparsity/differentiable_mask.py``, ``wanda_calibration.py``,
``train_sft.py``) draw one logit per gate_proj weight from N(0, 0.01^2) when the masked layers are created (on the GPU,
from the global RNG); every task of a run starts from these logits. For each task they compute Wanda scores on the
task's training set and shift the logits by ``-/+ prior_strength * gate.std()`` inside/outside the Wanda deletion set
(the ``init_sparsity`` lowest scores of each layer; ``apply_wanda_prior``).

Here the noise comes from ONE CPU ``torch.Generator`` seeded with ``noise_seed`` (layer by layer in
``model.modules()`` order, ``torch.randn(numel) * noise_std``), so it depends on the seed alone and can be regenerated
offline. Per task, after the authors' Wanda calibration, the variants set (expected initial hard sparsity in brackets,
s = prior_strength, eta = the Wanda deletion fraction):

- ``paper``: the noise, then the authors' ``apply_wanda_prior``  [eta * Phi(s) + (1 - eta) * Phi(-s)];
- ``wanda_nonoise``: -const_shift on the Wanda deletions, +const_shift elsewhere  [exactly the Wanda count];
- ``random_pos``: as wanda_nonoise, at uniformly random positions with the Wanda count of each layer (CPU generator
  seeded with ``noise_seed``, the same for every task)  [the Wanda count];
- ``keep_all``: +const_shift everywhere  [0].

The authors' ``apply_wanda_prior`` is only called on noisy logits: its shift is a multiple of ``gate.std()``, so on
noise-free logits it would shift nothing and every logit would stay 0, deleting every weight.
"""

import math
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sft_data
import train_sft
import wanda_calibration

from dmask import masks

INIT_VARIANTS = ("paper", "wanda_nonoise", "random_pos", "keep_all")


@torch.no_grad()
def draw_noise(model: nn.Module, noise_seed: int, noise_std: float) -> None:
    """Set every mask logit to ``torch.randn(numel) * noise_std`` from one CPU generator seeded with ``noise_seed``."""
    generator = torch.Generator().manual_seed(noise_seed)
    for _, layer in masks.sparse_layers(model):
        gate = layer.diff_mask.gate
        gate.copy_(torch.randn(gate.numel(), generator=generator) * noise_std)


@torch.no_grad()
def clear_logits(model: nn.Module) -> None:
    """Set every mask logit to 0 (the noise-free variants overwrite all logits for each task)."""
    for _, layer in masks.sparse_layers(model):
        layer.diff_mask.gate.zero_()


def wanda_deletions(model: nn.Module, train_set: list[dict], batch_size: int, pad_token_id: int,
                    device: torch.device, init_sparsity: float) -> dict[str, torch.Tensor]:
    """Run the authors' Wanda calibration on a task's training samples and return its deletion set.

    As in their ``train_task``: an unshuffled DataLoader over all samples (batch size ``min(batch_size, n)``, their
    collate), ``compute_wanda_scores``, then ``wanda_prior_deletions`` (``{layer name: flat bool}``, True = deleted).
    """
    loader = DataLoader(train_set, batch_size=min(batch_size, len(train_set)), shuffle=False,
                        collate_fn=partial(sft_data.collate_train, pad_token_id=pad_token_id))
    scores = wanda_calibration.compute_wanda_scores(model=model, dataloader=loader, device=device,
                                                    num_samples=len(train_set),
                                                    target_modules=train_sft.TARGET_MODULES)
    return wanda_calibration.wanda_prior_deletions(model=model, wanda_scores=scores, init_sparsity=init_sparsity)


def random_deletions(model: nn.Module, deletions: dict[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    """Return uniformly random positions with the same count per layer as ``deletions`` (CPU generator, ``seed``)."""
    generator = torch.Generator().manual_seed(seed)
    return {name: masks.random_positions(deletions[name].numel(), int(deletions[name].sum()), generator).to(
        deletions[name].device) for name, _ in masks.sparse_layers(model)}


@torch.no_grad()
def set_signed_logits(model: nn.Module, deleted: dict[str, torch.Tensor], shift: float) -> None:
    """Set every logit to ``-shift`` where ``deleted`` is True and ``+shift`` elsewhere (no noise)."""
    for name, layer in masks.sparse_layers(model):
        gate = layer.diff_mask.gate
        gate.copy_(torch.where(deleted[name].to(gate.device), -shift, shift))


def set_task_logits(model: nn.Module, variant: str, deletions: dict[str, torch.Tensor], prior_strength: float,
                    const_shift: float, noise_seed: int) -> dict[str, torch.Tensor]:
    """Turn the run's starting logits into a task's initial logits; return the positions shifted down.

    ``deletions`` is the task's Wanda deletion set (``wanda_deletions``). The returned set is the Wanda set
    (``paper``, ``wanda_nonoise``), the random positions (``random_pos``) or empty (``keep_all``).
    """
    if variant not in INIT_VARIANTS:
        raise ValueError(f"unknown init variant {variant!r}; expected one of {INIT_VARIANTS}")
    layers = masks.sparse_layers(model)
    assert {name for name, _ in layers} == set(deletions), "every masked layer needs a Wanda deletion set"
    if variant == "paper":
        if any(layer.diff_mask.gate.std().item() == 0 for _, layer in layers):
            raise ValueError("the Wanda prior needs noisy logits: its shift is prior_strength * gate.std()")
        wanda_calibration.apply_wanda_prior(model=model, deletions=deletions, prior_strength=prior_strength)
        return deletions
    if variant == "wanda_nonoise":
        shifted_down = deletions
    elif variant == "random_pos":
        shifted_down = random_deletions(model, deletions, seed=noise_seed)
    else:  # keep_all
        shifted_down = {name: torch.zeros_like(deleted) for name, deleted in deletions.items()}
    set_signed_logits(model, shifted_down, const_shift)
    return shifted_down


def keep_mask(model: nn.Module, deleted: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a mask in the authors' format (``"<layer>.weight"`` -> bool KEEP, on the CPU) from a deletion set."""
    return {f"{name}.weight": ~deleted[name].view(layer.diff_mask.initial_mask_size).cpu()
            for name, layer in masks.sparse_layers(model)}


def expected_deleted(variant: str, deletions: dict[str, torch.Tensor], prior_strength: float) -> tuple[float, float]:
    """Return the expected number of initially deleted weights (logit <= 0) and the allowed deviation.

    ``paper``: a Wanda-set weight starts deleted with probability Phi(s), any other with Phi(-s), independently
    (allowed deviation: 6 binomial standard deviations + 1). The noise-free variants are exact.
    """
    total = sum(d.numel() for d in deletions.values())
    wanda = sum(int(d.sum()) for d in deletions.values())
    if variant == "paper":
        p_in = 0.5 * math.erfc(-prior_strength / math.sqrt(2))  # Phi(s)
        p_out = 1.0 - p_in  # Phi(-s)
        mean = wanda * p_in + (total - wanda) * p_out
        sd = math.sqrt(wanda * p_in * (1 - p_in) + (total - wanda) * p_out * (1 - p_out))
        return mean, 6 * sd + 1
    return (0.0 if variant == "keep_all" else float(wanda)), 0.0


@torch.no_grad()
def initial_report(model: nn.Module, variant: str, deletions: dict[str, torch.Tensor], prior_strength: float,
                   sharpness_start: float) -> dict:
    """Measure the initial logits: hard sparsity overall and per layer, mean soft mask, and the expectation check.

    The mean soft mask is ``sigmoid(sharpness_start * logit)`` averaged over all weights (the mask at step 0).
    ``ok`` is False when the deleted count is outside the expected range.
    """
    sparsity, per_layer = masks.logit_sparsity(model)
    gates = [layer.diff_mask.gate for _, layer in masks.sparse_layers(model)]
    total = sum(gate.numel() for gate in gates)
    deleted = sum(int((gate <= 0).sum()) for gate in gates)
    soft_sum = sum(float(torch.sigmoid(gate * sharpness_start).double().sum()) for gate in gates)
    expected, tolerance = expected_deleted(variant, deletions, prior_strength)
    return {
        "variant": variant,
        "sparsity": sparsity,
        "sparsity_per_layer": per_layer,
        "mean_soft_mask": soft_sum / total,
        "deleted": deleted,
        "wanda_deleted": sum(int(d.sum()) for d in deletions.values()),
        "expected_deleted": expected,
        "allowed_deviation": tolerance,
        "ok": abs(deleted - expected) <= tolerance,
    }
