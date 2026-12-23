"""DT runs written the way ``dmask.train`` writes them, for the forensics tests: initial logits that can be regenerated
from run.json, Wanda sets saved for every initialisation.

A small stand-in model holds masked gate_proj layers (the authors' ``SparseLinear``, made by
``convert_to_sparse_model`` as in ``dmask.train.prepare_method``); ``dmask.init`` draws the run's noise once and sets
each task's initial logits from it, and the masks are saved with ``dmask.masks.save``, as
``dmask.train.init_dt_task`` saves them: ``masks_wanda/`` the task's Wanda set (for every init), ``masks_init/`` the
initial hard mask (``masks.from_logits``: the random positions for ``random_pos``, nothing for ``keep_all``).

Wanda sets: the ``ETA`` lowest scores |W_ij| * n_j of each layer, with input-feature norms n_j shared by the tasks up
to a task factor, so that the sets concentrate in a few input features and overlap across tasks, as the real ones do.
Final masks follow a known rule. Paper init: given the run's standardised noise z, task t deletes each weight
independently with probability ``p_out(z)`` outside its Wanda set and ``p_in(z)`` inside it (the shared-start
null's assumption). Noise-free inits: each initially deleted weight stays deleted with probability 0.9, others are
deleted at rate 0.004. Every run then adds ``signal(t)`` (per task, the same in every run, unless
``with_signal=False``) and ``shared`` (deleted by every task: what the null does not model). ``final_seed`` draws the
final masks, so two runs with the same settings and another ``final_seed`` play a repeat run.
"""

import json
from pathlib import Path

import numpy as np
import torch
from learnable_sparsity.sparse_linear import convert_to_sparse_model
from torch import nn

from dmask import init, paths
from dmask import masks as dmasks

SHAPES = [(48, 96), (40, 100)]  # each layer's gate_proj (rows x cols); 100 columns: rows not byte-aligned
ETA = 0.05  # the Wanda fraction (the paper's 1/2048 would leave a handful of weights in layers this small)
PRIOR_STRENGTH, CONST_SHIFT = 3.0, 0.03
A100, T4 = "NVIDIA A100-SXM4-40GB", "Tesla T4"


class StandIn(nn.Module):
    """Linear layers named ``model.layers.<i>.mlp.gate_proj`` as in Llama (no forward pass)."""

    def __init__(self, shapes):
        """One bias-free ``nn.Linear(cols, rows)`` per (rows, cols)."""
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for rows, cols in shapes:
            block = nn.Module()
            block.mlp = nn.Module()
            block.mlp.gate_proj = nn.Linear(cols, rows, bias=False)
            self.model.layers.append(block)

    @property
    def device(self) -> torch.device:
        """``convert_to_sparse_model`` reads the model's device."""
        return torch.device("cpu")


def sparse_model(shapes=SHAPES) -> nn.Module:
    """Return the stand-in with masked gate_proj layers, without touching the global RNG state."""
    with torch.random.fork_rng():
        model = StandIn(shapes)
        convert_to_sparse_model(model, target_modules=["gate_proj"], sharpness=[100.0, 1000.0], total_steps=10)
    return model


def wanda_sets(model: nn.Module, t: int) -> dict[str, torch.Tensor]:
    """Return task t's Wanda deletions (``{module name: flat bool}``): the ETA lowest |W_ij| * n_j of each layer."""
    out = {}
    for i, (name, layer) in enumerate(dmasks.sparse_layers(model)):
        rows, cols = layer.weight.shape
        rng = np.random.default_rng(10 + i)
        weight = np.abs(rng.standard_normal((rows, cols)))
        norms = rng.lognormal(0.0, 1.0, cols) * np.random.default_rng(1000 * (i + 1) + t).lognormal(0.0, 0.3, cols)
        scores = (weight * norms).reshape(-1)
        deleted = np.zeros(scores.size, dtype=bool)
        deleted[np.argsort(scores, kind="stable")[: int(scores.size * ETA)]] = True
        out[name] = torch.from_numpy(deleted)
    return out


def p_out(z: np.ndarray) -> np.ndarray:
    """P(final deleted | z) outside the Wanda set: 1/2 at z = -2, near 1 below -3, near 0 above -1."""
    return 1.0 / (1.0 + np.exp(3.0 * (z + 2.0)))


def p_in(z: np.ndarray) -> np.ndarray:
    """P(final deleted | z) inside the Wanda set: 0.95 for the weights that start deleted (z < s), else 0.3."""
    return np.where(z < PRIOR_STRENGTH, 0.95, 0.3)


def signal(t: int, shapes=SHAPES) -> list[np.ndarray]:
    """Task t's own deletions (flat bool per layer, rate 0.004), the same in every run."""
    rng = np.random.default_rng(5000 + t)
    return [rng.random(rows * cols) < 0.004 for rows, cols in shapes]


def shared_set(rate: float = 0.02, shapes=SHAPES) -> list[np.ndarray]:
    """A deletion set every task of a run deletes (flat bool per layer)."""
    rng = np.random.default_rng(6000)
    return [rng.random(rows * cols) < rate for rows, cols in shapes]


def build_dt_run(root: Path, run: str, tasks: list[int] | None = None, variant: str = "paper", noise_seed: int = 0,
                 noise_std: float = 0.01, gpu: str = A100, final_seed: int = 0, with_signal: bool = True,
                 shared: list[np.ndarray] | None = None, shapes=SHAPES) -> Path:
    """Write a DT run's masks (``masks``, ``masks_init``, ``masks_wanda``) and run.json under ``root/run``.

    ``tasks`` are task indices (default all 14; fewer make a partial run). Returns the run folder.
    """
    folder = Path(root) / run
    model = sparse_model(shapes)
    layers = dmasks.sparse_layers(model)
    if variant == "paper":
        init.draw_noise(model, noise_seed=noise_seed, noise_std=noise_std)
    else:
        init.clear_logits(model)
    start = [layer.diff_mask.gate.detach().clone() for _, layer in layers]
    z = [(gate / gate.std().item()).numpy() if variant == "paper" else None for gate in start]
    tasks_json = {}
    for t in range(len(paths.TASKS)) if tasks is None else tasks:
        task, sub = paths.TASKS[t], paths.task_folder(paths.TASKS[t])
        for gate, (_, layer) in zip(start, layers, strict=True):
            layer.diff_mask.gate.data.copy_(gate)  # every task starts from the run's logits
        deletions = wanda_sets(model, t)
        init.set_task_logits(model, variant, deletions, prior_strength=PRIOR_STRENGTH, const_shift=CONST_SHIFT,
                             noise_seed=noise_seed)
        dmasks.save(init.keep_mask(model, deletions), str(folder / "masks_wanda" / sub))
        dmasks.save(dmasks.from_logits(model), str(folder / "masks_init" / sub))
        report = init.initial_report(model, variant, deletions, prior_strength=PRIOR_STRENGTH, sharpness_start=100.0)
        assert report["ok"], report
        rng = np.random.default_rng([final_seed, t])
        keep, deleted_count, total = {}, 0, 0
        for i, (name, layer) in enumerate(layers):
            wanda = deletions[name].numpy()
            started = (layer.diff_mask.gate <= 0).numpy()
            if variant == "paper":
                deleted = rng.random(wanda.size) < np.where(wanda, p_in(z[i]), p_out(z[i]))
            else:
                deleted = (started & (rng.random(wanda.size) < 0.9)) | (rng.random(wanda.size) < 0.004)
            if with_signal:
                deleted |= signal(t, shapes)[i]
            if shared is not None:
                deleted |= shared[i]
            keep[f"{name}.weight"] = torch.from_numpy(~deleted).view(layer.diff_mask.initial_mask_size)
            deleted_count += int(deleted.sum())
            total += deleted.size
        dmasks.save(keep, str(folder / "masks" / sub))
        tasks_json[task] = {"train_samples": 100, "initial": report, "final_sparsity": deleted_count / total,
                            "accuracy": {"plain": 20.0}}
    run_json = {"args": {"method": "dt", "init": variant, "noise_seed": noise_seed, "noise_std": noise_std,
                         "prior_strength": PRIOR_STRENGTH, "const_shift": CONST_SHIFT, "init_sparsity": ETA,
                         "sharpness_start": 100.0, "train_steps": 400, "save_mask_steps": []},
                "environment": {"gpu": gpu}, "tasks": tasks_json, "complete": True}
    (folder / "run.json").write_text(json.dumps(run_json, default=float))
    return folder


def build_released(root: Path, noise_seed: int = 99, final_seed: int = 7, shapes=SHAPES) -> Path:
    """Write 14 'released masks' (a paper-init run with another noise draw; only its final masks are kept, as the
    authors released them) and return their root (``<root>/<task_folder>/``)."""
    folder = build_dt_run(Path(root) / "released_run", "authors", noise_seed=noise_seed, final_seed=final_seed,
                          shapes=shapes)
    return folder / "masks"


def build_tree(root: Path) -> tuple[Path, Path]:
    """Write A100 and T4 runs and the released masks; return ``(runs root, released masks root)``.

    A100: dt-n0d0 (14 tasks), dt-nonoise (2 tasks, partial). T4 (``-t4``): dt-n0d0-t4 (as the A100 run but other
    final draws), dt-n0d0-rep-t4 (its repeat), dt-sigma0.005-t4, dt-randpos-t4, dt-keepall-t4 (3 tasks, partial),
    dt-math-t4 (math only). Every T4 run starts from the same noise as dt-n0d0 (noise seed 0).
    """
    runs = Path(root) / "runs"
    build_dt_run(runs, "dt-n0d0", final_seed=10)
    build_dt_run(runs, "dt-nonoise", tasks=[0, 1], variant="wanda_nonoise", final_seed=11)
    build_dt_run(runs, "dt-n0d0-t4", gpu=T4, final_seed=20)
    build_dt_run(runs, "dt-n0d0-rep-t4", gpu=T4, final_seed=21)
    build_dt_run(runs, "dt-sigma0.005-t4", noise_std=0.005, gpu=T4, final_seed=22)
    build_dt_run(runs, "dt-randpos-t4", variant="random_pos", gpu=T4, final_seed=23)
    build_dt_run(runs, "dt-keepall-t4", tasks=[0, 1, 2], variant="keep_all", gpu=T4, final_seed=24)
    build_dt_run(runs, "dt-math-t4", tasks=[paths.TASKS.index("math")], gpu=T4, final_seed=25)
    return runs, build_released(root)


def deleted_arrays(mask_dir: Path) -> list[np.ndarray]:
    """Read a saved mask back as flat bool deletion arrays, one per layer in layer order."""
    from analysis import forensics

    mask = forensics.MaskFile(mask_dir)
    return [forensics.unpack_flat(mask.deleted(layer), mask.shapes[layer][1]) for layer in mask.layers]
