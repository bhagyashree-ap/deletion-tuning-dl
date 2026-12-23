"""Synthetic pulled results that follow docs/DESIGN.md exactly, for the analysis tests.

Records are written with ``dmask.records.save`` (same columns, dtypes, sidecar), masks with ``dmask.masks.save``
(the authors' ``save_mask`` format), ``summary.json`` with ``dmask.evaluate.summarize``; ``history.jsonl`` and
``run.json`` carry the keys ``dmask.train`` writes. Option losses come from a simple policy over the real seed-0
option table: ``loss = 2 + noise - skill * correct - length_bias * (n_char / longest n_char)``, so accuracies and
length preferences are plausible but meaningless.

DT masks are small (two gate_proj layers of 32 x 64) and built from independent random components, so their overlaps
are known: Wanda set W_t (per task, the same in every run), noise N_s (per noise seed, shared by all tasks of a run),
signal S_t (per task, shared across runs), data order Q_dt (per data seed and task). A paper-init DT mask deletes
W_t | N_s | S_t | Q_dt; its initial mask is W_t | N_s. Every DT run saves W_t as ``masks_wanda/``, whatever its
initialisation (as ``dmask.train`` does).

``build_tree`` writes the A100 run list; ``build_t4_runs`` adds the Kaggle T4 copies (``-t4``: GPU "Tesla T4", no
DONE file, DT runs with the plain and null variants only, masks as the A100 run of the same name) and a partial run,
``dt-math-t4`` (math only, as the real one-task check).
"""

import json
from pathlib import Path

import numpy as np
import torch

from dmask import evaluate, paths
from dmask import masks as dmasks
from dmask import records as drec

LAYERS = {f"model.layers.{i}.mlp.gate_proj.weight": (32, 64) for i in range(2)}
A100, T4 = "NVIDIA A100-SXM4-40GB", "Tesla T4"
VARIANTS4 = ["plain", "null", "bos", "bos_null"]
VARIANTS2 = ["plain", "null"]


def bits(seed: int, p: float) -> dict[str, np.ndarray]:
    """Return a random deletion set (per layer, bool) with rate ``p``."""
    rng = np.random.default_rng(seed)
    return {name: rng.random(shape) < p for name, shape in LAYERS.items()}


def union(*sets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the per-layer union of deletion sets."""
    return {name: np.logical_or.reduce([s[name] for s in sets]) for name in LAYERS}


def empty() -> dict[str, np.ndarray]:
    """Return an empty deletion set."""
    return {name: np.zeros(shape, dtype=bool) for name, shape in LAYERS.items()}


def save_mask(folder: Path, deleted: dict[str, np.ndarray]) -> None:
    """Save a deletion set as a mask folder in the authors' format (KEEP = not deleted)."""
    dmasks.save({name: torch.from_numpy(~np.asarray(d, dtype=bool)) for name, d in deleted.items()}, str(folder))


def wanda(t: int):
    """W_t: the Wanda set of task t (the same in every run)."""
    return bits(100 + t, 0.02)


def noise(s: int, p: float = 0.01):
    """N_s: the noise component of noise seed s."""
    return bits(1000 + s, p)


def signal(t: int):
    """S_t: the training-signal component of task t."""
    return bits(2000 + t, 0.01)


def data_order(d: int, t: int):
    """Q_dt: the data-order component of data seed d and task t."""
    return bits(3000 + 100 * d + t, 0.003)


def dt_masks(run: str) -> tuple[dict, dict]:
    """Return ``(final, initial)`` deletion-set factories (task index -> set) of a synthetic DT run (``-t4``: as the
    A100 run of the same name)."""
    run = run.removesuffix("-t4")
    n, d = {"dt-n1d0": (1, 0), "dt-n0d1": (0, 1), "dt-n2d2": (2, 2)}.get(run, (0, 0))
    if run == "dt-nonoise":
        return (lambda t: union(wanda(t), signal(t))), wanda
    if run == "dt-keepall":
        return signal, (lambda t: empty())
    if run == "dt-randpos":
        return (lambda t: union(bits(4000, 0.02), signal(t))), (lambda t: bits(4000, 0.02))
    if run == "dt-sharp1000":
        return (lambda t: union(wanda(t), noise(0))), (lambda t: union(wanda(t), noise(0)))
    p = {"dt-sigma0.005": 0.03, "dt-sigma0.02": 0.004}.get(run, 0.01)
    extra = (lambda t: bits(5000 + t, 0.0005)) if run == "dt-n0d0-rep" else (lambda t: empty())

    def final(t: int):
        return union(wanda(t), noise(n, p), signal(t), data_order(d, t), extra(t))

    return final, (lambda t: union(wanda(t), noise(n, p)))


def fraction(deleted: dict[str, np.ndarray]) -> float:
    """Return the deleted fraction of a deletion set."""
    return sum(int(d.sum()) for d in deleted.values()) / sum(d.size for d in deleted.values())


class Policy:
    """Synthetic option losses over the real option table."""

    def __init__(self, options):
        """Precompute the relative option length (n_char / the question's longest n_char)."""
        self.options = options
        longest = options.groupby(["task_index", "test_idx"])["n_char"].transform("max")
        self.rel_len = (options["n_char"] / longest).to_numpy()
        self.correct = options["correct"].to_numpy()
        self.n_tok = (options["n_tok"] if "n_tok" in options else options["n_char"] // 4 + 1).to_numpy()
        self.task = options["task_index"].to_numpy()

    def records(self, seed: int, skill: float, length_bias: float, mask_task=None, null: bool = False,
                eval_tasks=None) -> dict[str, np.ndarray]:
        """Return records of one variant: ``mask_task`` None = the task's own mask, -1 = base, or a fixed index."""
        rng = np.random.default_rng(seed)
        loss = 2.0 + 0.3 * rng.standard_normal(len(self.rel_len)) - length_bias * self.rel_len
        if not null:
            loss = loss - skill * self.correct
        parts = []
        for t in eval_tasks if eval_tasks is not None else range(len(paths.TASKS)):
            rows = self.task == t
            label = t if mask_task is None else mask_task
            parts.append(drec.from_rows({
                "mask_task": [label] * int(rows.sum()), "eval_task": [t] * int(rows.sum()),
                "test_idx": self.options["test_idx"].to_numpy()[rows],
                "opt_idx": self.options["opt_idx"].to_numpy()[rows],
                "correct": self.correct[rows], "loss": loss[rows].astype(np.float32), "n_tok": self.n_tok[rows]}))
        return drec.concat(parts)


def write_json(path: Path, obj) -> None:
    """Write JSON, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def done(folder: Path) -> None:
    """Mark a run finished, as run.sh does."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "DONE").write_text("")


def eval_run(root: Path, run: str, settings: dict[str, dict[str, dict]], pairs: str = "own", gpu: str = A100,
             finished: bool = True) -> None:
    """Write an eval-only run: ``settings[name][variant] = records``, summary.json, run.json (and DONE)."""
    folder = root / run
    summary = {"tasks": list(paths.TASKS), "pairs": pairs, "matrix_axes": "rows = mask task, columns = eval task",
               "results": {}}
    run_json = {"args": {"what": "base" if run.startswith("e-base") else "masks", "pairs": pairs},
                "environment": {"gpu": gpu}, "settings": [], "complete": True, "seconds": 600.0}
    for name, variants in settings.items():
        label, _, transform = name.partition("/")
        meta = {"label": label, "transform": transform or "none", "pairs": pairs, "limit_per_task": None}
        for variant, rec in variants.items():
            drec.save(rec, str(folder / "eval" / name), variant, meta)
        summary["results"][name] = evaluate.summarize(variants, list(paths.TASKS),
                                                      matrix=pairs == "all" and run != "e-base")
        run_json["settings"].append({"name": name, "seconds": 300.0, "peak_gpu_memory_gb": 4.1,
                                     "deleted_weights": {}})
    write_json(folder / "summary.json", summary)
    write_json(folder / "run.json", run_json)
    if finished:
        done(folder)


def train_run(root: Path, run: str, policy: Policy, seed: int, skill: float, length_bias: float,
              variants: list[str], gpu: str = A100, finished: bool = True, tasks: list[str] | None = None) -> None:
    """Write a training run: records, run.json, history.jsonl, the masks of a DT run (and DONE).

    ``tasks`` limits the run to some categories (a partial run, as ``--tasks math``); default all 14.
    """
    folder = root / run
    method = "dt" if run.startswith("dt-") else "fft"
    indices = [paths.TASKS.index(task) for task in (tasks or paths.TASKS)]
    recs = {}
    for i, variant in enumerate(variants):
        rec = policy.records(seed * 10 + i, skill, length_bias, null=variant.endswith("null"), eval_tasks=indices)
        drec.save(rec, str(folder / "eval"), variant, {"method": method, "limit_eval_per_task": None})
        recs[variant] = rec
    tasks_json, history = {}, []
    for t in indices:
        task = paths.TASKS[t]
        entry = {"train_samples": 500, "train_seconds": 180.0 if method == "dt" else 240.0,
                 "peak_gpu_memory_gb_train": 9.5 if method == "dt" else 21.0, "eval_seconds": 25.0,
                 "peak_gpu_memory_gb_eval": 3.2,
                 "accuracy": {v: drec.accuracy(r)[(t, t)] for v, r in recs.items()}}
        if method == "dt":
            final, initial = (f(t) for f in dt_masks(run))
            save_mask(folder / "masks" / paths.task_folder(task), final)
            save_mask(folder / "masks_init" / paths.task_folder(task), initial)
            save_mask(folder / "masks_wanda" / paths.task_folder(task), wanda(t))
            if run.removesuffix("-t4") in ("dt-n0d0", "dt-math"):
                for step in (100, 200, 300):
                    keep_part = np.random.default_rng(6000 + step + t)
                    partial = {name: final[name] & (initial[name] | (keep_part.random(shape) < step / 400))
                               for name, shape in LAYERS.items()}
                    save_mask(folder / f"masks_step{step}" / paths.task_folder(task), partial)
            entry.update(initial={"sparsity": fraction(initial)}, final_sparsity=fraction(final))
            start, end = fraction(initial), fraction(final)
        for step in range(10, 401, 10):
            line = {"task": task, "step": step, "ce_loss": 2.0 - step / 400}
            if method == "dt":
                line.update(sharpness=100 + 900 * step / 400, sparsity=start + (end - start) * step / 400)
            history.append(line)
        tasks_json[task] = entry
    (folder / "history.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (folder / "history.jsonl").write_text("".join(json.dumps(line) + "\n" for line in history))
    write_json(folder / "run.json", {
        "args": {"method": method, "train_steps": 400, "lr": 5e-4 if method == "dt" else 3e-6},
        "environment": {"gpu": gpu}, "tasks": tasks_json,
        "mean_accuracy": {v: drec.macro_mean(drec.accuracy(r)) for v, r in recs.items()},
        "complete": True, "seconds": 3600.0})
    if finished:
        done(folder)


def build_tree(root: Path, options) -> None:
    """Write every run of the run list under ``root`` (a synthetic ``runs/`` folder)."""
    policy = Policy(options)
    root.mkdir(parents=True, exist_ok=True)
    done(root / "smoke")
    write_json(root / "smoke" / "smoke.json", {"ok": True})
    eval_run(root, "e-base", {"base": {v: policy.records(1 + i, 0.05, -0.1, mask_task=drec.NO_MASK,
                                                          null=v.endswith("null")) for i, v in enumerate(VARIANTS4)}})
    eval_run(root, "e-authors", {"authors": {v: policy.records(11 + i, 0.15, 0.5, null=v.endswith("null"))
                                             for i, v in enumerate(VARIANTS4)}})
    transfer = {}
    for i, variant in enumerate(VARIANTS2):
        parts = [policy.records(100 * m + i, 0.15, 0.45, mask_task=m, null=variant == "null") for m in
                 range(len(paths.TASKS))]
        transfer[variant] = drec.concat(parts)
    eval_run(root, "e-authors-transfer", {"authors": transfer}, pairs="all")
    eval_run(root, "e-authors-parts", {f"authors/{name}": {v: policy.records(21 + 2 * j + i, skill, bias,
                                                                             null=v == "null")
                                                           for i, v in enumerate(VARIANTS2)}
                                       for j, (name, skill, bias) in enumerate([
                                           ("core_only", 0.05, 0.0), ("tail_only", 0.12, 0.4),
                                           ("half", 0.1, 0.3), ("random_count", 0.05, 0.0)])})
    eval_run(root, "e-dt-steps", {f"step{step}": {v: policy.records(31 + step + i, 0.1, step / 800,
                                                                    null=v == "null")
                                                  for i, v in enumerate(VARIANTS2)} for step in (100, 200, 300)})
    for k, (run, skill, bias) in enumerate([
            ("dt-n0d0", 0.15, 0.5), ("fft-lr3e-6-d0", 0.2, 0.2), ("dt-n0d0-rep", 0.15, 0.5), ("dt-n1d0", 0.15, 0.5),
            ("dt-nonoise", 0.12, 0.4), ("dt-shufq", 0.02, 0.5), ("fft-lr1e-5-d0", 0.25, 0.2), ("dt-n0d1", 0.15, 0.5),
            ("fft-lr3e-6-d1", 0.2, 0.2), ("fft-lr3e-6-d2", 0.2, 0.2), ("dt-randpos", 0.1, 0.4),
            ("dt-keepall", 0.1, 0.4), ("dt-sigma0.005", 0.15, 0.5), ("dt-sigma0.02", 0.15, 0.5),
            ("dt-sharp1000", 0.05, 0.1), ("fft-shufq", 0.05, 0.2), ("dt-n2d2", 0.15, 0.5)]):
        variants = VARIANTS4 if run in ("dt-n0d0", "fft-lr3e-6-d0") else VARIANTS2
        train_run(root, run, policy, 50 + k, skill, bias, variants)


T4_RUNS = [  # (run, skill, length bias): the T4 copies of runs.sh's DT runs (scripts/kaggle), plain and null only
    ("dt-n0d0-t4", 0.15, 0.5), ("dt-n0d0-rep-t4", 0.15, 0.5), ("dt-sigma0.005-t4", 0.15, 0.5),
    ("dt-sigma0.02-t4", 0.15, 0.5), ("dt-nonoise-t4", 0.12, 0.4), ("dt-randpos-t4", 0.1, 0.4),
    ("dt-keepall-t4", 0.1, 0.4), ("dt-sharp1000-t4", 0.05, 0.1)]


def build_t4_runs(root: Path, options) -> None:
    """Add the Kaggle T4 runs under ``root``: e-base-t4, e-authors-t4, their old-parquet copies (plain only), the
    ``T4_RUNS`` and the partial dt-math-t4.

    As on Kaggle: GPU "Tesla T4", no DONE file, other record seeds than the A100 runs (so A100 minus T4 is not 0).
    """
    policy = Policy(options)
    eval_run(root, "e-base-t4", {"base": {v: policy.records(501 + i, 0.05, -0.1, mask_task=drec.NO_MASK,
                                                             null=v.endswith("null"))
                                          for i, v in enumerate(VARIANTS4)}}, gpu=T4, finished=False)
    eval_run(root, "e-authors-t4", {"authors": {v: policy.records(511 + i, 0.15, 0.5, null=v.endswith("null"))
                                                for i, v in enumerate(VARIANTS4)}}, gpu=T4, finished=False)
    eval_run(root, "e-base-oldpq-t4", {"base": {"plain": policy.records(521, 0.05, -0.1, mask_task=drec.NO_MASK)}},
             gpu=T4, finished=False)
    eval_run(root, "e-authors-oldpq-t4", {"authors": {"plain": policy.records(522, 0.15, 0.5)}}, gpu=T4,
             finished=False)
    for k, (run, skill, bias) in enumerate(T4_RUNS):
        train_run(root, run, policy, 150 + k, skill, bias, VARIANTS2, gpu=T4, finished=False)
    train_run(root, "dt-math-t4", policy, 170, 0.15, 0.5, VARIANTS2, gpu=T4, finished=False, tasks=["math"])
