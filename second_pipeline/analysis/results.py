"""Where the pulled runs live and how to read them (docs/DESIGN.md sections 4, 7 and 9).

``scripts/pull_results.sh`` unpacks each finished run into ``<results root>/runs/<run>/`` (``analysis.runs_root``):

- training runs (``dt-*``, ``fft-*``): ``eval/<variant>.npz|.json`` (records, all tasks), ``masks/<task_folder>/``
  (DT final masks), ``masks_init/``, ``masks_wanda/``, ``masks_step<N>/`` (DT), ``history.jsonl``, ``run.json``;
- eval-only runs (``e-*``): ``eval/<label>[/<transform>]/<variant>.npz|.json``, ``summary.json``, ``run.json``;
- every run: ``DONE`` once it finished (exit 0), plus ``command.txt`` and ``gpu.txt``.

A record source is named ``<run>`` (a training run's records) or ``<run>:<label>[/<transform>]`` (an eval-only run's
setting), e.g. ``e-base:base``, ``e-authors-parts:authors/core_only``, ``e-dt-steps:step100``.

Runs from Kaggle's T4 GPUs live in the same root under the same names with a ``-t4`` suffix (``dt-n0d0-t4``,
``e-base-t4``, ...; no ``DONE`` file, plain and null records only). ``hardware`` tells the two apart, ``base_name``
strips the suffix (to look up a prediction made for the A100 name), and ``baseline_for`` gives the base-model records
on the same hardware and data, so that no comparison mixes GPUs unless it is meant to (A100 vs T4). ``RUNS`` is the
HPC run list (scripts/hpc/runs.sh, same order); ``T4_RUNS`` the Kaggle runs; ``KNOWN_RUNS`` both. Folders that are
in neither are still found (``present_runs``), so a new run shows up without a code change.
"""

import json
import os
from pathlib import Path

import pandas as pd

from analysis import runs_root
from dmask import paths, records

# The run list in priority order (scripts/hpc/runs.sh RUNS, DESIGN.md section 9) and what each run is.
RUNS = {
    "smoke": "GPU smoke test",
    "e-base": "base model, without and with BOS",
    "e-authors": "authors' released masks, own task",
    "dt-n0d0": "DT, noise seed 0, data seed 0",
    "fft-lr3e-6-d0": "FFT, lr 3e-6, data seed 0",
    "dt-shufq": "DT, question-shuffled training data",
    "dt-n1d0": "DT, noise seed 1, data seed 0",
    "e-authors-parts": "authors' masks: core only, tail only, random half, random positions",
    "e-authors-transfer": "authors' masks, 14 x 14 transfer",
    "fft-lr1e-5-d0": "FFT, lr 1e-5, data seed 0",
    "dt-n0d0-rep": "DT, noise 0, data 0, repeat (GPU nondeterminism floor)",
    "e-dt-steps": "dt-n0d0 masks at steps 100, 200, 300",
    "dt-n0d1": "DT, noise seed 0, data seed 1",
    "fft-lr3e-6-d1": "FFT, lr 3e-6, data seed 1",
    "fft-lr3e-6-d2": "FFT, lr 3e-6, data seed 2",
    "fft-shufq": "FFT, lr 3e-6, question-shuffled training data",
    "dt-n2d2": "DT, noise seed 2, data seed 2",
    "dt-nonoise": "DT, Wanda prior without noise (sigma = 0)",
    "dt-randpos": "DT, random initial positions (Wanda's per-layer count)",
    "dt-sigma0.005": "DT, noise std 0.005",
    "dt-sigma0.02": "DT, noise std 0.02",
    "dt-keepall": "DT, keep-all start (+0.03 everywhere)",
    "dt-sharp1000": "DT, sharpness 1000 from the start",
}
# Kaggle T4 runs (code 6f0cb04 / 5fb938c): checks, and the initialisation variants against a T4 dt-n0d0. Kept out
# of RUNS, which must equal scripts/hpc/runs.sh's list (tests/hpc/test_hpc_submit.py).
T4_RUNS = {
    "smoke-t4": "GPU smoke test (T4; FFT out of memory there)",
    "e-base-t4": "base model, without and with BOS (T4)",
    "e-authors-t4": "authors' released masks, own task (T4)",
    "e-base-oldpq-t4": "base model on the older parquet revision 95f42cf8 (T4, plain only)",
    "e-authors-oldpq-t4": "authors' released masks on the older parquet revision 95f42cf8 (T4, plain only)",
    "dt-math-t4": "DT, noise 0, data 0, math only (T4; one category)",
    "dt-n0d0-t4": "DT, noise seed 0, data seed 0 (T4)",
    "dt-sigma0.005-t4": "DT, noise std 0.005 (T4)",
    "dt-sigma0.02-t4": "DT, noise std 0.02 (T4)",
    "dt-nonoise-t4": "DT, Wanda prior without noise (sigma = 0) (T4)",
    "dt-randpos-t4": "DT, random initial positions (Wanda's per-layer count) (T4)",
    "dt-keepall-t4": "DT, keep-all start (+0.03 everywhere) (T4)",
    "dt-sharp1000-t4": "DT, sharpness 1000 from the start (T4)",
    "dt-n0d0-rep-t4": "DT, noise 0, data 0, repeat (T4 nondeterminism floor)",
}
KNOWN_RUNS = {**RUNS, **T4_RUNS}  # every run with a description: the HPC list, then the Kaggle runs
T4_SUFFIX = "-t4"
OLD_PARQUET_SUFFIX = "-oldpq"  # runs evaluated on the older MMLU-Pro parquet (95f42cf8)


def is_t4(run: str) -> bool:
    """Return whether a run (or record source ``<run>:<setting>``) ran on a Kaggle T4 (its name ends in ``-t4``)."""
    return parse_source(run)[0].endswith(T4_SUFFIX)


def hardware(run: str) -> str:
    """Return ``T4`` for a ``-t4`` run (or record source), else ``A100`` (NYU HPC; ``gpu_name`` has the exact GPU)."""
    return "T4" if is_t4(run) else "A100"


def base_name(run: str) -> str:
    """Return a run's name without the ``-t4`` suffix (``dt-nonoise-t4`` -> ``dt-nonoise``), for the plan's lookups."""
    return run.removesuffix(T4_SUFFIX)


def on_hardware(spec: str, gpu: str) -> str:
    """Return the name of a run or record source on another GPU type: ``on_hardware("e-base:base", "T4")`` is
    ``e-base-t4:base``; ``"A100"`` strips the suffix."""
    run, setting = parse_source(spec)
    run = base_name(run) + (T4_SUFFIX if gpu == "T4" else "")
    return f"{run}:{setting}" if setting else run


def baseline_for(spec: str) -> str:
    """Return the base-model record source on the same hardware and data as ``spec``.

    ``e-base:base`` for A100 runs, ``e-base-t4:base`` for T4 runs, ``e-base-oldpq-t4:base`` for the runs evaluated on
    the older parquet (``-oldpq-t4``).
    """
    run = parse_source(spec)[0]
    if base_name(run).endswith(OLD_PARQUET_SUFFIX):
        return "e-base-oldpq-t4:base"
    return on_hardware("e-base:base", hardware(run))


def run_dir(run: str, root: str | Path | None = None) -> Path:
    """Return a run's folder under the runs root (``analysis.runs_root()`` unless ``root`` is given)."""
    return Path(root or runs_root()) / run


def is_done(run: str, root: str | Path | None = None) -> bool:
    """Return whether a run finished (its ``DONE`` file exists)."""
    return (run_dir(run, root) / "DONE").is_file()


def read_json(run: str, name: str, root: str | Path | None = None) -> dict | None:
    """Return a run's JSON file (``run.json``, ``summary.json``, ``smoke.json``), or None if it is missing."""
    path = run_dir(run, root) / name
    if not path.is_file():
        return None
    with open(path) as f:
        return json.load(f)


def read_history(run: str, root: str | Path | None = None) -> pd.DataFrame | None:
    """Return a training run's ``history.jsonl`` (task, step, ce_loss, sharpness, sparsity), or None."""
    path = run_dir(run, root) / "history.jsonl"
    if not path.is_file() or path.stat().st_size == 0:
        return None
    return pd.read_json(path, lines=True)


def parse_source(spec: str) -> tuple[str, str]:
    """Split a record source ``<run>[:<label>[/<transform>]]`` into (run, setting path; "" for a training run)."""
    run, _, setting = spec.partition(":")
    return run, setting


def record_dir(spec: str, root: str | Path | None = None) -> Path:
    """Return the folder holding a record source's ``<variant>.npz`` files."""
    run, setting = parse_source(spec)
    return run_dir(run, root) / "eval" / setting if setting else run_dir(run, root) / "eval"


def has_records(spec: str, variant: str = "plain", root: str | Path | None = None) -> bool:
    """Return whether a record source has the records of ``variant``."""
    return (record_dir(spec, root) / f"{variant}.npz").is_file()


def load_records(spec: str, variant: str = "plain", root: str | Path | None = None):
    """Return ``(records, sidecar)`` of a record source's variant (``dmask.records.load``), or None if missing."""
    if not has_records(spec, variant, root):
        return None
    return records.load(str(record_dir(spec, root)), variant)


def mask_root(run: str, kind: str = "masks", root: str | Path | None = None) -> Path:
    """Return a DT run's mask folder: ``masks``, ``masks_init``, ``masks_wanda`` or ``masks_step<N>``."""
    return run_dir(run, root) / kind


def mask_dir(run: str, task: str, kind: str = "masks", root: str | Path | None = None) -> Path:
    """Return the folder of one task's mask in a run (``<run>/<kind>/<task_folder>``)."""
    return mask_root(run, kind, root) / paths.task_folder(task)


def tasks_with_masks(folder: str | Path) -> list[str]:
    """Return the tasks (in task order) with a mask folder (``<task_folder>/config.json``) under ``folder``."""
    return [task for task in paths.TASKS if (Path(folder) / paths.task_folder(task) / "config.json").is_file()]


def present_runs(root: str | Path | None = None) -> list[str]:
    """Return the run folders under the runs root: those of ``KNOWN_RUNS`` in its order, then any others, sorted.

    Unknown folders are included so that a new run is never silently ignored; folders whose name marks an
    unfinished attempt (``<run>.partial-<time>``) or starts with a dot are skipped.
    """
    folder = Path(root or runs_root())
    if not folder.is_dir():
        return []
    found = {p.name for p in folder.iterdir()
             if p.is_dir() and not p.name.startswith(".") and ".partial" not in p.name}
    return [run for run in KNOWN_RUNS if run in found] + sorted(found - set(KNOWN_RUNS))


def dt_runs(root: str | Path | None = None) -> list[str]:
    """Return the DT runs present (``dt-*`` folders with ``masks/``), A100 and T4, in ``present_runs`` order."""
    return [run for run in present_runs(root) if run.startswith("dt-") and mask_root(run, "masks", root).is_dir()]


def eval_settings(run: str, root: str | Path | None = None, variant: str = "plain") -> list[str]:
    """Return an eval-only run's settings with records of ``variant`` (``label`` or ``label/transform``), sorted."""
    folder = run_dir(run, root) / "eval"
    if not folder.is_dir():
        return []
    return sorted(str(path.parent.relative_to(folder)) for path in folder.rglob(f"{variant}.npz")
                  if path.parent != folder)


def record_tasks(spec: str, variant: str = "plain", root: str | Path | None = None) -> list[str] | None:
    """Return the eval tasks (names, task order) a record source has own-task records for, or None if missing.

    Own-task records: the task's own mask (``mask_task == eval_task``) or the base model. Fewer than 14 means a
    partial source (a cut run, or a run on some categories only).
    """
    loaded = load_records(spec, variant, root)
    if loaded is None:
        return None
    rec = loaded[0]
    own = (rec["mask_task"] == rec["eval_task"]) | (rec["mask_task"] == records.NO_MASK)
    return [paths.TASKS[t] for t in sorted(set(rec["eval_task"][own].tolist()))]


def gpu_name(run: str, root: str | Path | None = None) -> str | None:
    """Return the GPU a run used (``environment.gpu`` of run.json, else ``environment.versions.gpu`` of smoke.json)."""
    environment = (read_json(run, "run.json", root) or {}).get("environment") or {}
    if environment.get("gpu"):
        return environment["gpu"]
    smoke = (read_json(run, "smoke.json", root) or {}).get("environment") or {}
    return (smoke.get("versions") or {}).get("gpu") or None


def status(root: str | Path | None = None) -> list[dict]:
    """Return one entry per known run (``KNOWN_RUNS``), then per other run folder found: what it is, hardware, present,
    DONE, complete, the categories its records cover, and the record variants found.

    ``complete`` is run.json's flag; a smoke run has no run.json, so its smoke.json ``ok`` stands in; None when
    neither exists. ``n_tasks`` is the number of categories with plain records (the smallest over an eval run's
    settings), ``partial`` whether that is fewer than 14 (Kaggle runs have no DONE file, and a cut run keeps the
    records of the tasks it finished).
    """
    out = []
    for run in [*KNOWN_RUNS, *(r for r in present_runs(root) if r not in KNOWN_RUNS)]:
        folder = run_dir(run, root)
        run_json = read_json(run, "run.json", root)
        if run_json is not None:
            complete = bool(run_json.get("complete"))
        else:
            smoke = read_json(run, "smoke.json", root)
            complete = None if smoke is None else bool(smoke.get("ok"))
        variants = sorted({p.stem for p in (folder / "eval").rglob("*.npz")}) if (folder / "eval").is_dir() else []
        sources = [f"{run}:{s}" for s in eval_settings(run, root)] if run.startswith("e-") else [run]
        covered = [tasks for source in sources if (tasks := record_tasks(source, "plain", root)) is not None]
        n_tasks = min(len(tasks) for tasks in covered) if covered else None
        out.append({"run": run, "what": KNOWN_RUNS.get(run, "not in the run list"), "hardware": hardware(run),
                    "gpu": gpu_name(run, root), "present": folder.is_dir(), "done": is_done(run, root),
                    "complete": complete, "n_tasks": n_tasks,
                    "partial": n_tasks is not None and n_tasks < len(paths.TASKS), "variants": variants})
    return out


def environment_note() -> str:
    """Return where results are read from (for the reports printed by the CLIs)."""
    return f"results root: {runs_root()} ({'exists' if os.path.isdir(runs_root()) else 'missing'})"
