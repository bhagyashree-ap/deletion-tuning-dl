"""Write the results notebook, ``notebooks/results.ipynb``, and with ``--execute`` run it in place.

The notebook's cells live in this script (``CELLS``), so the notebook can be regenerated after a change. It recomputes
the study's main numbers and plots on a CPU with the ``analysis`` package, from the evaluation records committed in
``results/runs/`` (``DL3_RESULTS`` overrides), and shows the committed mask-forensics outputs of ``figures/`` and
``figures/data/`` (they need the masks, which are not in git). It downloads, only when missing, the pinned MMLU-Pro
test parquet and the tokenizer files and ``config.json`` of Llama 3.2 1B Instruct (about 13 MB) into ``$DL3_DATA``
(default ``~/dl3_data``); never the model weights.

    python scripts/make_notebook.py              # write notebooks/results.ipynb, not executed
    python scripts/make_notebook.py --execute    # write it, then run it in place (about 5 min on a CPU)

``--execute`` runs the notebook with nbclient in the Jupyter kernel named ``python3`` (``--kernel`` picks another),
which is the running interpreter's own ipykernel unless a ``python3`` kernelspec of another interpreter shadows it (a
note says so), with the repository's ``notebooks/`` folder as the working directory (also for an ``--out``
elsewhere) and a per-cell timeout (``--timeout``, default 1800 s); the environment (``DL3_RESULTS``, ``DL3_DATA``,
``N_BOOT``) passes through to the kernel. If a cell fails, times out or the kernel dies, the partly executed notebook
is still written (a failed cell's error is in its outputs) and the exit status is 1. The last cell also fails when a
claim of a Markdown reading no longer matches the computed numbers (``holds`` in the setup cell), for instance after
a change to the analysis code: the error lists the readings to update here.
"""
import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "notebooks" / "results.ipynb"
SIZE_WARNING_MB = 3.0  # the executed notebook should stay below this (PNGs embedded at modest resolution)

CELLS: list[tuple[str, str]] = []  # (cell type, source), in order


def md(source: str) -> None:
    """Add a Markdown cell."""
    CELLS.append(("markdown", source.strip("\n")))


def code(source: str) -> None:
    """Add a code cell."""
    CELLS.append(("code", source.strip("\n")))


# --------------------------------------------------------------------------------------------------------- intro

md(r'''
# What does a learned deletion mask learn? Results notebook

This notebook recomputes the study's main results on a CPU from the evaluation records committed in `results/`,
prints them with their 95% intervals and draws the plots. Every number comes from the `analysis` package, the code
that writes [`figures/data/report_numbers.md`](../figures/data/report_numbers.md), the file the report quotes; with
the default 10,000 bootstrap resamples the printed values are the same.

**The study.** Deletion Tuning (DT; [arXiv:2611.10866](https://arxiv.org/abs/2611.10866)) keeps the weights of
Llama 3.2 1B Instruct fixed and learns, for each of the 14 MMLU-Pro categories, a binary mask that deletes about 1% of
the weights of its 16 `gate_proj` matrices. In the paper it lifts accuracy from 10.37% to 18.62%, above full
fine-tuning (FFT, 16.97%). We ask: **(a)** is the gain subject knowledge, or something task-agnostic: format repair
(the missing BOS token) or an answer prior such as a preference for long options? **(b)** which deletions come from
the Wanda prior, which from the initial noise and which from training? **(c)** how does DT compare with FFT?

**What it reads.** `results/runs/<run>/` of all 33 runs (about 49 MB, in git): the per-option evaluation records
(`eval/`), `run.json` (arguments, environment, timings), `history.jsonl` (training curves) and the A100 runs' logs.
The mask forensics need the masks themselves (not in git: our DT runs' initial, Wanda, intermediate and final masks,
about 14-250 MB per run, and the 14 released masks, 59 MB), so for them the notebook shows the committed outputs in
`figures/` and `figures/data/` instead of recomputing them (section 8).

**What it downloads.** About 13 MB into `$DL3_DATA` (default `~/dl3_data`), only if missing: the MMLU-Pro test
parquet, and the tokenizer files and `config.json` of Llama 3.2 1B Instruct, at the revisions pinned in
`configs/pins.json`, each checked against its pinned sha256 (section 2). Never the 2.5 GB model weights.

**What it does not redo.** Training and evaluation on the GPU, and the mask forensics. In the README, "Reproducing":
(b)-(e) run and pull the GPU jobs, (f) `figures/make_figures.sh` remakes `figures/` and `figures/data/` (it needs
the masks), and (h) `python scripts/make_notebook.py --execute` regenerates and re-executes this notebook.

**Conventions.** Accuracy is the mean of the 14 per-category accuracies (%) on the 3,014 test questions of the
authors' split (seed 0); a model picks the option with the lowest mean answer loss, scored with the authors'
correctness rule. Intervals are 95% bootstrap intervals over questions resampled within categories, paired across
arms (10,000 resamples, seed 0). Gains and differences are in percentage points, paired against the base model
evaluated on the same GPU and data. Labels follow `report_numbers.md`: *pre-registered*
([`docs/plan.md`](../docs/plan.md)), *reading added after results* (a numeric reading of a pre-registered prediction,
fixed after the first results), *FFT by analogy*, *reported (no threshold)* and *exploratory (not pre-registered)*.
Every run of the plan is in (33 run folders) except four Kaggle T4 copies (`dt-randpos-t4`, `dt-keepall-t4`,
`dt-sharp1000-t4`, `dt-n0d0-rep-t4`): their kernels finished, but their outputs could not be downloaded, so they are
not part of the results, and the tables list them as *not pulled* or *not run*; their A100 runs are all here. Each
**Reading** comes after the outputs it reads; the code checks its numbers (`holds`) and the last cell fails if one no
longer matches.

**Contents.** 1 Setup; 2 Data; 3 Runs; 4 Accuracy, with the seed runs and FFT's learning rate (P1, P7); 5 Per
category; 6 Where the gain comes from: (a) BOS (P2), (b) answer length (P3), (c) answer prior and PMI (P3),
(d) repeated test questions, (e) question-shuffled training (P3), (f) the transfer run (P4); 7 Training dynamics;
8 Mask forensics: the released masks, their parts (P6), the noise and the overlap cells (P5), the initialisation
variants (P5, P6) and every run on the repeated questions; 9 Compute; 10 Failure cases; 11 Verdicts of P1-P7;
12 Summary.
''')

# --------------------------------------------------------------------------------------------------------- setup

md(r'''
## 1. Setup

Run from `notebooks/` or from the repository root: the next cell finds the root, puts the root, `src/` and
`third_party/deleting_weights/src` on `sys.path` (as in the README's commands, which run from the root) and reads the
records from `results/` unless `DL3_RESULTS` is set (`DL3_RESULTS=$HOME/dl3_results` reads the full run folders
instead). `N_BOOT` in the environment lowers the number of resamples for a quick look; the report uses 10,000, and
with fewer the checks of the readings only print a note. Printed paths are relative to the repository root,
`$DL3_DATA` or `$DL3_RESULTS`.
''')

code(r'''
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from importlib import metadata
from io import BytesIO
from pathlib import Path

START = time.time()
warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm without ipywidgets (progress bars are off)
REPO = Path.cwd().resolve()  # the repository root: the first folder upwards holding analysis/ and src/dmask/
while not ((REPO / "analysis" / "__init__.py").is_file() and (REPO / "src" / "dmask").is_dir()):
    if REPO == REPO.parent:
        raise RuntimeError("Start Jupyter inside the repository (notebooks/ or the root): analysis/ was not found.")
    REPO = REPO.parent
for folder in ("third_party/deleting_weights/src", "src", "."):
    if str(REPO / folder) not in sys.path:
        sys.path.insert(0, str(REPO / folder))
os.environ.setdefault("DL3_RESULTS", str(REPO / "results"))  # the committed records: results/runs/<run>/
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analysis import FIGURE_DATA_DIR, FIGURES_DIR, plan, questions, records, results, review, runs_root, shortcut, stats
from analysis import figures as F  # the report's colours and style (importing it selects matplotlib's Agg backend)
from analysis import report_numbers as rn
from dmask import fetch, paths

DATA = fetch.default_dest()  # $DL3_DATA, else ~/dl3_data
RUNS = runs_root()  # $DL3_RESULTS/runs
N_BOOT = int(os.environ.get("N_BOOT", stats.N_BOOT))  # bootstrap resamples per interval (the report: 10,000)
SEED = 0  # bootstrap seed, as in figures/data/report_numbers.md
BASE, AUTHORS, DT, FFT = rn.BASE, rn.AUTHORS, rn.DT, rn.FFT  # e-base:base, e-authors:authors, dt-n0d0, fft-lr3e-6-d0
NAMES = {BASE: "base model", AUTHORS: "released DT masks (the authors')", DT: "our DT (dt-n0d0)",
         FFT: "FFT, lr 3e-6 (fft-lr3e-6-d0)"}
PAPER = {BASE: plan.PAPER_TABLE5["base"], AUTHORS: plan.PAPER_TABLE5["dt"], DT: plan.PAPER_TABLE5["dt"],
         FFT: plan.PAPER_TABLE5["fft"]}  # the paper's Table 5 (%)
ARMS3 = [("authors_masks", "released masks", AUTHORS), ("dt_n0d0", "our DT (dt-n0d0)", DT),
         ("fft_lr3e-6_d0", "FFT (lr 3e-6)", FFT)]  # the trained arms, as analysis.report_numbers labels them


def show_path(path) -> str:
    """A path for printing: relative to the repository, $DL3_DATA, $DL3_RESULTS or ~ (never an absolute path)."""
    path = Path(path).resolve()
    for root, prefix in ((REPO, ""), (DATA.resolve(), "$DL3_DATA"), (Path(os.environ["DL3_RESULTS"]).resolve(),
                                                                       "$DL3_RESULTS"), (Path.home().resolve(), "~")):
        if path == root or root in path.parents:
            rel = path.relative_to(root).as_posix()
            if not prefix:
                return rel
            return prefix if rel == "." else f"{prefix}/{rel}"
    return f".../{path.name}"


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def git(*args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(REPO), *args], check=False, capture_output=True, text=True,
                              timeout=60)
        return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def int_keys(obj):
    """JSON turns integer keys into strings; turn them back (the k-histograms are keyed by k)."""
    if isinstance(obj, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k): int_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [int_keys(v) for v in obj]
    return obj


def md_sections(lines: list[str]) -> dict[str, list]:
    """Split Markdown lines written by analysis.report_numbers into {heading: [text lines and tables (DataFrames)]}."""
    out, heading, table = {}, "", []
    for line in [*lines, ""]:
        if line.startswith("|"):
            table.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            continue
        if table:
            out.setdefault(heading, []).append(pd.DataFrame(table[2:], columns=table[0]))
            table = []
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        elif line.strip():
            out.setdefault(heading, []).append(line.strip())
    return out


def blocks_of(lines: list[str]) -> list:
    """The text lines and tables of Markdown lines under one heading (the ``*_lines`` functions of analysis.review)."""
    return [block for blocks in md_sections(lines).values() for block in blocks]


def table_with(blocks: list, column: str) -> pd.DataFrame | None:
    """The first table among ``blocks`` that has ``column``."""
    return next((b for b in blocks if isinstance(b, pd.DataFrame) and column in b.columns), None)


def text_starting(blocks: list, start: str) -> str:
    """The first text line among ``blocks`` that starts with ``start``."""
    return next((b for b in blocks if isinstance(b, str) and b.startswith(start)), f"({start}...: not found)")


PULLED = set(results.present_runs())


def ci_text(entry: dict, signed: bool = False) -> str:
    """``rn.ci`` (estimate [low, high]); an arm whose run was not pulled reads 'not pulled'."""
    if "missing" in entry and not any(name.split(":")[0].split(" ")[0] in PULLED for name in entry["missing"]):
        return "not pulled: " + ", ".join(entry["missing"])
    return rn.ci(entry, signed=signed)


def frame(rows: list, columns: list[str]) -> pd.DataFrame:
    """A table indexed by its first column."""
    return pd.DataFrame(rows, columns=columns).set_index(columns[0])


def est(entry: dict) -> float:
    """The point value of an accuracy, gain or difference entry (nan if its run is missing)."""
    for key in ("macro", "estimate", "fraction", "mean_over_tasks", "ratio"):
        if key in entry:
            return float(entry[key])
    return float("nan")


STALE = []  # claims of the Markdown readings that the numbers no longer support (the last cell fails on them)


def holds(claim: str, check) -> None:
    """Check one claim of the Markdown reading that follows (``check()`` true); a claim that fails, or cannot be
    checked because a number is missing, is listed at the end."""
    try:
        ok = bool(check())
    except (AttributeError, IndexError, KeyError, NameError, TypeError, ValueError, ZeroDivisionError) as error:
        ok, claim = False, f"{claim} ({type(error).__name__}: {error})"
    if not ok:
        STALE.append(claim)


pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 250)
pd.set_option("display.html.use_mathjax", False)  # a "$" in a question is text, not maths

STYLE = {**F.STYLE, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
         "ytick.labelsize": 8.5, "legend.fontsize": 8.5}
DPI = 110  # resolution of the figures the notebook draws (the PNGs in figures/ are 200 dpi; the report uses PDFs)


def show_figure(fig) -> None:
    """Embed a figure as a PNG and close it."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buffer.getvalue(), format="png"))


head = git("rev-parse", "--short", "HEAD")
# the notebook file is this run's output, not code: rewriting it leaves the code committed
changed = git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)notebooks/results.ipynb")
print(f"working directory: {show_path(Path.cwd()) or '.'} (repository root: .)")
print("code:", f"commit {head}" + (" with uncommitted changes" if changed else "") if head else "not a git checkout")
print(f"records: {show_path(RUNS)}/ ({len(PULLED)} run folders)")
print(f"data: {show_path(DATA)}/" + ("" if os.environ.get("DL3_DATA") else " (DL3_DATA is not set: the default)"))
print(f"bootstrap: {N_BOOT:,} resamples per interval, seed {SEED}" + (
    "" if N_BOOT == stats.N_BOOT else f" (N_BOOT is set; the report used {stats.N_BOOT:,}, so intervals differ)"))
print(f"python {platform.python_version()};", ", ".join(f"{p} {version(p)}" for p in (
    "numpy", "pandas", "matplotlib", "pyarrow", "transformers", "tokenizers", "huggingface_hub")))
''')

# ---------------------------------------------------------------------------------------------------------- data

md(r'''
## 2. Data: the MMLU-Pro questions and the tokenizer

The records hold one loss per question and option. To score them, and to build the answer-length rules, the length
subsets and the list of repeated questions, the analyses rebuild the authors' split from the MMLU-Pro test parquet
and count option lengths in characters and in tokens; the model's `config.json` gives FFT's parameter count.
`dmask.fetch.install` checks each file against its pin in `configs/pins.json` (size, sha256 and git blob id),
downloads it from the pinned revision only if it is missing or different, and moves it into place; the staging
folder is removed afterwards. Without network access, put the files in `$DL3_DATA` first (`python -m dmask.fetch`
fetches everything, model weights included).
''')

code(r'''
import huggingface_hub

huggingface_hub.utils.disable_progress_bars()
NEEDED = {  # pinned file -> what the analyses use it for
    "mmlu_pro/test.parquet": "questions, options and answers: the authors' split, option lengths, repeats",
    "model/tokenizer.json": "option lengths in tokens",
    "model/tokenizer_config.json": "option lengths in tokens (tokenizer settings)",
    "model/special_tokens_map.json": "option lengths in tokens (special tokens)",
    "model/config.json": "the model's shapes: FFT's number of trainable parameters",
}
pins = {entry["dest"]: entry for entry in json.loads(fetch.DEFAULT_PINS.read_text())["files"]}
staging = DATA / fetch.STAGING_DIR
try:
    for dest, use in NEEDED.items():
        entry = pins[dest]
        action, _ = fetch.install(entry, DATA, staging)  # "present" (verified), "downloaded" or "replaced"
        print(f"{action:10s} {show_path(DATA / dest)}: {entry['size']:,} bytes from {entry['repo']} at "
              f"{entry['revision'][:8]}; {use}")
        print(f"{'':10s} sha256 {entry['sha256']} (verified)")
finally:
    shutil.rmtree(staging, ignore_errors=True)
print("not downloaded: model/model.safetensors (the 2.5 GB weights) and the released masks; nothing here needs them")

OPTIONS, QUESTIONS = records.question_context()  # one row per test option / per test question (seed-0 split)
assert "n_tok" in OPTIONS and OPTIONS["n_tok"].notna().all(), "the tokenizer did not load from $DL3_DATA/model"
print(f"\nMMLU-Pro test parquet: {len(questions.read_rows()):,} questions; the authors' split (seed 0) tests "
      f"{len(QUESTIONS):,} of them ({QUESTIONS['task'].nunique()} categories, "
      f"{QUESTIONS.groupby('task').size().min()}-{QUESTIONS.groupby('task').size().max()} per category)")
''')

# ---------------------------------------------------------------------------------------------------------- runs

md(r'''
## 3. Runs

Every run folder in `results/runs/`, then the runs of the plan that were never pulled (`analysis.results`): four
Kaggle T4 copies whose kernels finished but whose outputs could not be downloaded; they are not part of the results.
A100 runs come from NYU HPC, T4 runs (`-t4`) from Kaggle; `e-*` runs only evaluate (the base model, the released
masks), `dt-*` and `fft-*` runs train one model per category and evaluate it, and `smoke*` are the GPU smoke tests.
The wall time is the whole job, model loading included (GPU hours per run are in section 9).
''')

code(r'''
def run_info(run: str) -> dict:
    """Code commit, wall time and completeness of a pulled run (run.json, or smoke.json for the smoke tests)."""
    run_json = results.read_json(run, "run.json")
    if run_json is not None:
        env = run_json.get("environment") or {}
        return {"commit": env.get("code_commit"), "seconds": run_json.get("seconds"),
                "complete": run_json.get("complete")}
    smoke = results.read_json(run, "smoke.json")
    if smoke is not None:
        versions = (smoke.get("environment") or {}).get("versions") or {}
        return {"commit": versions.get("code_commit"), "seconds": smoke.get("seconds"), "complete": smoke.get("ok")}
    return {}


STATUS = results.status()
pulled, planned = [], []
for r in STATUS:
    if not r["present"]:
        planned.append([r["run"], r["what"], r["hardware"], "not pulled"])
        continue
    info = run_info(r["run"])
    pulled.append([r["run"], r["what"], r.get("gpu") or r["hardware"], (info.get("commit") or "-")[:7],
                   "-" if r["n_tasks"] is None else f"{r['n_tasks']} of 14" + (" PARTIAL" if r["partial"] else ""),
                   ", ".join(r["variants"]) or "-",
                   "-" if info.get("seconds") is None else f"{info['seconds'] / 3600:.2f}",
                   rn.fmt(info.get("complete"))])
print(f"{len(pulled)} runs pulled into {show_path(RUNS)}/:")
display(frame(pulled, ["run", "what", "GPU", "code commit", "tasks", "record variants", "wall time (h)",
                       "complete"]))
print(f"{len(planned)} runs of the plan not pulled:")
display(frame(planned, ["run", "what", "GPU type", "status"]))
NOT_PULLED = ["dt-randpos-t4", "dt-keepall-t4", "dt-sharp1000-t4", "dt-n0d0-rep-t4"]  # Kaggle outputs not downloaded
holds("intro and 3: 33 run folders; not pulled: only the four T4 copies dt-randpos-t4, dt-keepall-t4, "
      "dt-sharp1000-t4 and dt-n0d0-rep-t4", lambda: len(pulled) == 33 and [row[0] for row in planned] == NOT_PULLED)
''')

# ------------------------------------------------------------------------------------------------------ accuracy

md(r'''
## 4. Accuracy

The main table: the two rules (no model), then every pulled record source with its paired gain over the base model
evaluated on the same GPU and data (`analysis.report_numbers.runs_section`). `PARTIAL` marks records covering fewer
than 14 categories: their value is the mean over those categories, not the paper's metric. This cell computes every
accuracy and interval of the section (every source under every scoring) and takes about a minute.
''')

code(r'''
t0 = time.time()
n = rn.Numbers(None, N_BOOT, SEED)  # the scored records of every pulled run (cached); intervals on demand
ACC = rn.accuracy_section(n)  # every record source under every scoring, and the rules
RUNS_ACC = rn.runs_section(n)  # plain accuracy and the gain over the base model on the same GPU
rows = [["chance (uniform guess)", "-", ci_text(ACC["rules"]["chance_authors"]), "", ""],
        ["longest option (a rule, no model)", "-", ci_text(ACC["rules"]["longest_char"]), "", ""]]
for source, entry in sorted(RUNS_ACC.items(), key=lambda item: item[1]["hardware"] != "A100"):
    rows.append([NAMES.get(source, source), entry["hardware"], ci_text(entry["accuracy"]),
                 ci_text(entry["gain"], signed=True) if "gain" in entry else "",
                 rn.fmt(PAPER[source]) if source in PAPER else ""])
display(frame(rows, ["arm", "GPU", "accuracy % [95% CI]", "gain over the base model [95% CI]",
                     "paper (Table 5)"]))
DT_FFT, DT_RELEASED = n.difference(DT, FFT), n.difference(DT, AUTHORS)
print(f"our DT minus FFT (paired): {ci_text(DT_FFT, True)} points; the paper's gap: +{plan.PAPER_DT_FFT_GAP}"
      + ("" if "missing" in DT_FFT else
         f" ({'inside' if DT_FFT['ci_low'] <= plan.PAPER_DT_FFT_GAP <= DT_FFT['ci_high'] else 'outside'} our CI)"))
print(f"our DT minus the released masks (paired): {ci_text(DT_RELEASED, True)} points")
A100_T4 = {}
for name, source in (("base model", BASE), ("released masks", AUTHORS), ("our DT", DT)):
    A100_T4[source] = n.difference(source, results.on_hardware(source, "T4"))
    print(f"A100 minus T4, {name} (same evaluation on two GPUs): {ci_text(A100_T4[source], True)} points")
print(f"({time.time() - t0:.0f} s)")
acc = {source: est(RUNS_ACC.get(source, {}).get("accuracy", {})) for source in (AUTHORS, DT, FFT)}
holds("4: released masks and our DT within one point of 18.62, about 9 above the base model",
      lambda: all(abs(acc[s] - PAPER[s]) < 1 and 8.5 <= est(RUNS_ACC[s]["gain"]) < 9.5 for s in (AUTHORS, DT)))
holds("4: the released masks 0.84 above 18.62", lambda: f"{acc[AUTHORS] - PAPER[AUTHORS]:.2f}" == "0.84")
holds("4: P1, our DT within 1.5 of 18.62 and the released masks more than 0.5 from it",
      lambda: abs(acc[DT] - PAPER[DT]) <= 1.5 and abs(acc[AUTHORS] - PAPER[AUTHORS]) > 0.5)
holds("4: DT minus FFT -0.07, its interval includes 0 and lies below the paper's +1.65",
      lambda: f"{est(DT_FFT):+.2f}" == "-0.07" and DT_FFT["ci_low"] < 0 < DT_FFT["ci_high"] < plan.PAPER_DT_FFT_GAP)
holds("4: the longest-option rule at least as high as every trained arm with records of all 14 categories", lambda: (
    est(ACC["rules"]["longest_char"]) >= max(est(entry["accuracy"]) for entry in RUNS_ACC.values()
                                              if "gain" in entry and not entry["accuracy"].get("partial"))))
holds("4: A100 and T4 copies within a few tenths", lambda: all(abs(est(d)) < 0.3 for d in A100_T4.values()))
''')

md(r'''
**Reading.** The released masks and our own DT run land within one point of the paper's DT accuracy (18.62), about 9
points above the base model (P1: our DT is within its pre-registered 1.5 points and holds; the released masks, 0.84
above, miss their stricter 0.5-point bar). FFT at the paper's learning rate does as well as DT: our DT minus FFT is
-0.07 points with an interval that includes 0, so P7's reading (an interval above 0) fails, and the paper's
DT-over-FFT gap of +1.65 points lies outside the interval. The longest-option rule alone, which uses no model, scores
as high as every trained arm evaluated on all 14 categories. The T4 copies of the evaluations agree with the A100 ones
within a few tenths of a point.
''')

code(r'''
def plain(source: str) -> dict | None:
    """A complete source's plain-scoring accuracy entry (None if missing or partial)."""
    entry = ACC["sources"].get(source, {}).get("scorings", {}).get("plain")
    return None if entry is None or "missing" in entry or entry.get("partial") else entry


bars = [("chance (uniform guess)", ACC["rules"].get("chance_authors"), F.COLOR["rule"], None),
        ("longest option (a rule)", ACC["rules"].get("longest_char"), F.COLOR["rule"], None),
        ("base model", plain(BASE), F.COLOR["base"], PAPER[BASE]),
        ("released masks", plain(AUTHORS), F.COLOR["authors"], PAPER[AUTHORS]),
        ("our DT (dt-n0d0)", plain(DT), F.COLOR["dt"], PAPER[DT]),
        ("FFT, lr 3e-6", plain(FFT), F.COLOR["fft"], PAPER[FFT])]
bars = [bar for bar in bars if bar[1] is not None]
with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(bars) + 0.9))
    ys = np.arange(len(bars))[::-1]
    for y, (_, entry, color, paper) in zip(ys, bars):
        value = entry.get("macro", entry.get("estimate"))
        ax.barh(y, value, height=0.6, color=color, zorder=2)
        ax.plot([entry["ci_low"], entry["ci_high"]], [y, y], color=F.INK, lw=1.2, zorder=3, solid_capstyle="butt")
        ax.text(entry["ci_high"] + 0.4, y, f"{value:.2f}", va="center", color=F.INK)
        if paper is not None:
            ax.scatter(paper, y, marker="D", s=34, facecolor="white", edgecolor=F.INK, linewidth=1.1, zorder=4)
    ax.set_yticks(ys, [bar[0] for bar in bars])
    ax.set_xlim(0, 25)
    ax.set_xlabel("accuracy, mean of the 14 categories (%)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=F.INK, lw=1.2, label="95% CI (paired bootstrap)"),
                       Line2D([], [], marker="D", ls="", markersize=6, markerfacecolor="white",
                              markeredgecolor=F.INK, label="paper, Table 5")],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    ax.set_title("Notebook figure 1. Accuracy on the 3,014 test questions (A100, plain scoring)")
    show_figure(fig)
''')

md(r'''
### Accuracy under each scoring

The same records scored in other ways (A100). `plain` is the paper's scoring (the mean answer loss); `plain_sum`
sums the loss over the answer tokens (exploratory); `option_only` scores each option without the question, an
answer prior; `pmi` subtracts the option-only loss from the plain one, summed over the answer tokens
(pre-registered); `pmi_token` does it per token (exploratory); the `bos_*` rows add the BOS token that the authors'
prompt lacks. Values: macro accuracy (%) [95% CI].
''')

code(r'''
rows = []
for scoring, spec in records.SCORINGS.items():
    row = [scoring + (" (exploratory)" if spec.exploratory else "")]
    for source in (BASE, AUTHORS, DT, FFT):
        entry = ACC["sources"].get(source, {}).get("scorings", {}).get(scoring)
        row.append("missing" if entry is None else ci_text(entry))
    rows.append(row)
display(frame(rows, ["scoring", "base model", "released masks", "our DT (dt-n0d0)", "FFT (lr 3e-6)"]))
''')

md(r'''
### Seeds and FFT's learning rate (P1, P7)

`dt-n0d0` is one draw of the initial noise and one order of the training data; `fft-lr3e-6-d0` is one data order.
The seed runs: DT with noise seed 1 (`dt-n1d0`), data seed 1 (`dt-n0d1`) and both at 2 (`dt-n2d2`); FFT with data
seeds 1 and 2; and an exact repeat of `dt-n0d0` (`dt-n0d0-rep`: the GPU's nondeterminism, left out of the mean and
sd). Then DT minus FFT for each data order, and FFT at P7's higher learning rate, 1e-5 (`fft-lr1e-5-d0`). Each run's
accuracy and its paired difference to the reference run, on all questions and without the 92 test questions that
repeat a training question (section 6d); `analysis.review` (exploratory) and `analysis.report_numbers.p7`.
''')

code(r'''
t0 = time.time()
n_without = rn.Numbers(None, N_BOOT, SEED, exclude=records.exclude_keys("repeats"))  # without the 92 repeats (6d)
SEEDS = {"dt_seeds": review.seeds_review(n, n_without, rn.DT_SEEDS, DT, (review.DT_REPEAT,)),
         "fft_seeds": review.seeds_review(n, n_without, rn.FFT_SEEDS, FFT)}
SEED_BLOCKS = blocks_of(review.seed_lines(SEEDS))
display(table_with(SEED_BLOCKS, "seeds").set_index("run"))
print("\n".join(b.removeprefix("- ") for b in SEED_BLOCKS if isinstance(b, str) and b.startswith("- ")))
BY_DATA_SEED = review.dt_minus_fft_review(n, n_without)
display(table_with(blocks_of(review.dt_minus_fft_lines(BY_DATA_SEED)), "data seed").set_index("data seed"))
P7 = rn.p7(n)
print(f"FFT at lr 1e-5 (fft-lr1e-5-d0): {ci_text(P7['fft_lr1e-5'])}; minus FFT at lr 3e-6 (paired) "
      f"{ci_text(P7['fft_lr1e-5_minus_lr3e-6'], True)}; our DT minus FFT at lr 1e-5 "
      f"{ci_text(P7['dt_minus_fft_lr1e-5'], True)}")
print(f"({time.time() - t0:.0f} s)")
DTS, FFTS = SEEDS["dt_seeds"]["all"], SEEDS["fft_seeds"]["all"]
holds("4: the four DT seed settings 19.09-19.16, mean 19.13, sd 0.03; the exact repeat 19.10, -0.05 [-0.22, +0.08]",
      lambda: [f"{DTS['spread'][k]:.2f}" for k in ("min", "max", "mean", "sd")] == ["19.09", "19.16", "19.13", "0.03"]
      and DTS["spread"]["n"] == 4 and rn.fmt(DTS["accuracy"][review.DT_REPEAT]["macro"]) == "19.10"
      and rn.ci(DTS["minus_reference"][review.DT_REPEAT], signed=True) == "-0.05 [-0.22, +0.08]")
holds("4: FFT's three data seeds 18.91-19.21, mean 19.04, sd 0.16", lambda: FFTS["spread"]["n"] == 3 and [
    f"{FFTS['spread'][k]:.2f}" for k in ("min", "max", "mean", "sd")] == ["18.91", "19.21", "19.04", "0.16"])
holds("4: DT minus FFT -0.07, +0.12, +0.17, mean +0.08 [-0.80, +0.94]; every interval includes 0 and lies below +1.65, "
      "also without the repeats (mean +0.28 [-0.60, +1.17])", lambda: (
          [rn.fmt(est(BY_DATA_SEED["all"][label]), signed=True) for label in BY_DATA_SEED["pairs"]]
          == ["-0.07", "+0.12", "+0.17"]
          and rn.ci(BY_DATA_SEED["all"]["mean"], signed=True) == "+0.08 [-0.80, +0.94]"
          and rn.ci(BY_DATA_SEED["without_repeats"]["mean"], signed=True) == "+0.28 [-0.60, +1.17]"
          and all(BY_DATA_SEED[which][label]["ci_low"] < 0 < BY_DATA_SEED[which][label]["ci_high"]
                  < plan.PAPER_DT_FFT_GAP for which in review.WHICH for label in [*BY_DATA_SEED["pairs"], "mean"])))
holds("4: FFT at lr 1e-5 17.04 [15.66, 18.47], within 0.1 of the paper's 16.97; -2.17 [-3.50, -0.86] from lr 3e-6; "
      "our DT +2.10 [+0.73, +3.51] above it", lambda: abs(est(P7["fft_lr1e-5"]) - PAPER[FFT]) < 0.1 and [
          ci_text(P7["fft_lr1e-5"]), ci_text(P7["fft_lr1e-5_minus_lr3e-6"], True),
          ci_text(P7["dt_minus_fft_lr1e-5"], True)] == ["17.04 [15.66, 18.47]", "-2.17 [-3.50, -0.86]",
                                                         "+2.10 [+0.73, +3.51]"])
''')

md(r'''
**Reading.** DT hardly depends on its seeds: the four seed settings score 19.09-19.16 (mean 19.13, sd 0.03), and the
exact repeat of dt-n0d0 scores 19.10, -0.05 points [-0.22, +0.08] from it, the floor set by the GPU's
nondeterminism. FFT's three data orders score 18.91-19.21 (mean 19.04, sd 0.16). DT minus FFT is -0.07, +0.12 and
+0.17 points for the three data orders, +0.08 [-0.80, +0.94] on average; every interval includes 0 and lies below
the paper's +1.65, also without the repeated questions (on average +0.28 [-0.60, +1.17]). At P7's higher learning
rate, 1e-5, FFT scores 17.04 [15.66, 18.47], -2.17 [-3.50, -0.86] from lr 3e-6 and close to the paper's FFT (16.97),
and our DT is +2.10 [+0.73, +3.51] above it: the higher learning rate opens a gap rather than closing one (P7's
verdicts are in section 11).
''')

# -------------------------------------------------------------------------------------------------- per category

md(r'''
## 5. Per category

Each category's accuracy (96-338 test questions each, so each value is noisy: a 95% interval is several points
wide), with the longest-option rule as a dashed mark.
''')

code(r'''
ARMS = [(source, label, F.COLOR[key]) for source, label, key in (
    (BASE, "base model", "base"), (AUTHORS, "released masks", "authors"), (DT, "our DT (dt-n0d0)", "dt"),
    (FFT, "FFT, lr 3e-6", "fft")) if plain(source) is not None]
PER_TASK = {source: plain(source)["per_task"] for source, _, _ in ARMS}
N_QUESTIONS = QUESTIONS.groupby("task").size()
RULE_RATE = shortcut.longest_option_rate(QUESTIONS, "char")  # % correct of the longest-option rule per category
ORDER = sorted(paths.TASKS, key=lambda task: PER_TASK[DT][task] - PER_TASK[BASE][task])  # bottom: smallest DT gain

with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    height, offsets = 0.19, [0.285, 0.095, -0.095, -0.285]
    for i, task in enumerate(ORDER):
        for (source, _, color), offset in zip(ARMS, offsets):
            ax.barh(i + offset, PER_TASK[source][task], height=height, color=color, zorder=2)
        ax.vlines(RULE_RATE[task], i - 0.43, i + 0.43, colors=F.INK2, linestyles=(0, (3, 2)), linewidth=1.5,
                  zorder=3)
    ax.set_yticks(range(len(ORDER)), [f"{task} ({N_QUESTIONS[task]})" for task in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel("accuracy (%)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Patch(color=color, label=label) for _, label, color in ARMS]
    handles.append(Line2D([], [], color=F.INK2, ls=(0, (3, 2)), lw=1.5, label="longest-option rule (no model)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.07), ncol=3)
    ax.set_title("Notebook figure 2. Accuracy per category (test questions), sorted by our DT's gain")
    show_figure(fig)
rows = [[task, N_QUESTIONS[task], *(rn.fmt(PER_TASK[source][task], 1) for source, _, _ in ARMS),
         rn.fmt(RULE_RATE[task], 1)] for task in paths.TASKS]
display(frame(rows, ["category", "test questions", *(label for _, label, _ in ARMS), "longest-option rule"]))
SPREAD = {}  # category -> (largest minus smallest accuracy of the trained arms, the highest arm, the lowest arm)
for task in paths.TASKS:
    values = {label: PER_TASK[source][task] for source, label, _ in ARMS if source != BASE}
    high, low = max(values, key=values.get), min(values, key=values.get)
    SPREAD[task] = (round(values[high] - values[low], 1), high, low)
WIDE = {task: s for task, s in sorted(SPREAD.items(), key=lambda item: -item[1][0]) if s[0] >= 4.0}
print(f"trained arms within 4 points of each other in {14 - len(WIDE)} of the 14 categories; 4 points or more apart:")
for task, (spread, high, low) in WIDE.items():
    print(f"  {task} ({N_QUESTIONS[task]} questions): {high} {spread:.1f} above {low}")
TOP2 = {}
for source, label, _ in ARMS:
    if source != BASE:
        gain = {task: PER_TASK[source][task] - PER_TASK[BASE][task] for task in paths.TASKS}
        TOP2[label] = sorted(gain, key=gain.get, reverse=True)[:2]
        print(f"largest gains, {label}: " + ", ".join(f"{task} {gain[task]:+.1f}" for task in TOP2[label]))
holds("5: history, law, computer science, philosophy 4 or more apart; the rest within 4",
      lambda: list(WIDE) == ["history", "law", "computer science", "philosophy"])
holds("5: history FFT 7.3 below DT; law FFT 5.1 above the released masks, 4.3 above DT; computer science the "
      "released masks 4.9 above DT", lambda: (
          f"{PER_TASK[DT]['history'] - PER_TASK[FFT]['history']:.1f}" == "7.3"
          and f"{PER_TASK[FFT]['law'] - PER_TASK[AUTHORS]['law']:.1f}" == "5.1"
          and f"{PER_TASK[FFT]['law'] - PER_TASK[DT]['law']:.1f}" == "4.3"
          and f"{PER_TASK[AUTHORS]['computer science'] - PER_TASK[DT]['computer science']:.1f}" == "4.9"))
holds("5: health and law gain the most under every trained arm",
      lambda: len(TOP2) == 3 and all(set(top) == {"health", "law"} for top in TOP2.values()))
''')

md(r'''
**Reading.** In 10 of the 14 categories the three trained arms lie within 4 points of each other. The widest spreads:
history (FFT 7.3 points below our DT, on 96 questions), law (FFT 5.1 points above the released masks and 4.3 above
our DT), computer science (the released masks 4.9 above our DT, 103 questions) and philosophy (4.0). With 96-338
questions per category a 95% interval of one category's accuracy is several points wide, so such single-category
differences are not resolved. Health and law gain the most under every arm; section 6d shows how much of that comes
from test questions that repeat a training question, and section 6b relates the per-category gain to the
longest-option rule (the dashed marks).
''')

# --------------------------------------------------------------------------------------------------- diagnostics

md(r'''
## 6. Where does the gain come from?

### 6a. Format repair: the BOS token (P2)

The authors' prompt has no BOS token. If the masks mainly repaired the format, adding BOS to the base model would
recover most of their gain. Pre-registered: BOS's share of the gain >= 0.50 means "mostly format repair" (for the
masks; FFT by analogy). The share's interval comes from the same resamples as both gains.
''')

code(r'''
P2 = rn.p2(n)
print("base model, with BOS minus without:", ci_text(P2["bos_effect_on_base"], True), "points")
rows = []
for label, name, _ in ARMS3:
    share = P2[f"bos_share_of_{label}_gain"]
    rows.append([name, ci_text(share), rn.fmt(share.get("meets_threshold")),
                 ci_text(P2[f"{label}_gain_with_bos"], True)])
display(frame(rows, ["arm", "BOS's share of the gain [95% CI]", "share >= 0.50 (mostly format repair)?",
                     "gain over base, both with BOS [95% CI]"]))
holds("6a: BOS lifts the base model by about one point", lambda: 0.5 <= est(P2["bos_effect_on_base"]) <= 1.5)
holds("6a: BOS's share about a tenth of each gain, its interval below 0.50", lambda: all(
    0.05 <= est(P2[f"bos_share_of_{label}_gain"]) <= 0.2 and P2[f"bos_share_of_{label}_gain"]["ci_high"] < 0.5
    for label, _, _ in ARMS3))
holds("6a: gains with BOS on both sides 7-8 points",
      lambda: all(6.5 <= est(P2[f"{label}_gain_with_bos"]) < 8.5 for label, _, _ in ARMS3))
''')

md(r'''
**Reading.** BOS lifts the base model by about one point, about a tenth of each arm's gain, far below the
pre-registered bar of one half; with BOS on both sides the gains stay at 7-8 points. The gain is not mainly format
repair.

### 6b. Answer length (P3)

The longest option is the answer far more often than chance. The rules below use no model (seed-0 split, % of test
questions; the macro row averages the 14 categories, the pooled row counts questions).
''')

code(r'''
RULES = rn.rules_section((0,))["seeds"][0]
columns = {"chance": "chance (by answer index)", "chance_authors": "chance (authors' rule)",
           "longest_char_index": "longest option, random tie (by index)",
           "longest_first_char_index": "longest option, first on ties (by index)",
           "longest_char": "longest option, random tie (authors' rule)", "shortest_char": "shortest option",
           "longest_tok": "longest in tokens", "share_shorter_char": "answer strictly shorter than the longest",
           "share_unique_longest_char": "answer the unique longest"}
display(frame([[row, *(rn.fmt(values.get(key)) for key in columns)] for row, values in RULES.items()],
              ["row", *columns.values()]))
''')

md(r'''
If the gain came from preferring long options, it would vanish on the questions whose answer is strictly shorter than
the longest option. Pre-registered: a gain on that subset below a third of the overall gain means a length shortcut.
Subsets are by length in characters and in tokens; gains are paired against the base model on the same questions.
''')

code(r'''
P3 = rn.p3(n, SEED)
SUBSET = {"shorter": "strictly shorter", "tied_longest": "tied for longest", "unique_longest": "the unique longest"}
for unit, unit_name in (("char", "characters"), ("tok", "tokens")):
    sizes = {relation: len(rn.subset_keys(relation, unit)) for relation in shortcut.RELATIONS}
    rows = []
    for label, name, _ in ARMS3:
        entry = P3[label]
        share = entry.get(f"shorter_share_of_gain_{unit}")
        rows.append([name, ci_text(entry["overall"], True),
                     *(ci_text(entry.get(f"{relation}_{unit}", {"missing": ["subset"]}), True)
                       for relation in shortcut.RELATIONS),
                     "n/a" if share is None else rn.fmt(share["ratio"])])
    print(f"Length in {unit_name}: gain over the base model [95% CI] by where the answer's length ranks")
    display(frame(rows, ["arm", f"all questions ({len(QUESTIONS):,})",
                         *(f"answer {SUBSET[r]} ({sizes[r]:,})" for r in shortcut.RELATIONS),
                         "shorter-subset gain / overall gain (shortcut if < 0.33)"]))
for label, name, _ in ARMS3:
    rho = P3[label].get("spearman_gain_vs_longest_rate")
    if rho:
        print(f"{name}: Spearman correlation of the per-category gain with the longest-option rule's accuracy "
              f"{rn.fmt(rho['rho'], signed=True)} (permutation p = {rn.fmt(rho['p_perm'], 3)}; reported, no threshold)")
holds("6b: shorter-subset ratios above 1 (characters and tokens) for every arm", lambda: all(
    P3[label][f"shorter_share_of_gain_{unit}"]["ratio"] > 1 for label, _, _ in ARMS3 for unit in ("char", "tok")))
holds("6b: tied-for-longest gains 7-11 points; unique-longest gains at most 3.7, intervals including 0", lambda: (
    all(7 <= est(P3[label][f"tied_longest_{unit}"]) < 11 for label, _, _ in ARMS3 for unit in ("char", "tok"))
    and f"{max(est(P3[label][f'unique_longest_{unit}']) for label, _, _ in ARMS3 for unit in ('char', 'tok')):.1f}"
    == "3.7" and all(P3[label][f"unique_longest_{unit}"]["ci_low"] < 0 < P3[label][f"unique_longest_{unit}"]["ci_high"]
                     for label, _, _ in ARMS3 for unit in ("char", "tok"))))
holds("6b: the rule is strongest in biology (43.7) and psychology (37.5), which gain less than each arm's overall "
      "gain", lambda: (
    sorted(paths.TASKS, key=lambda task: RULE_RATE[task], reverse=True)[:2] == ["biology", "psychology"]
    and [rn.fmt(RULE_RATE[task], 1) for task in ("biology", "psychology")] == ["43.7", "37.5"]
    and all(PER_TASK[source][task] - PER_TASK[BASE][task] < est(RUNS_ACC[source]["gain"])
            for source, _, _ in ARMS if source != BASE for task in ("biology", "psychology"))))
SPEARMAN = [P3[label].get("spearman_gain_vs_longest_rate", {}) for label, _, _ in ARMS3]
holds("6b: Spearman -0.22 to -0.54, permutation p from 0.048 to 0.449", lambda: (
    [f"{f(r['rho'] for r in SPEARMAN):.2f}" for f in (max, min)] == ["-0.22", "-0.54"]
    and [f"{f(r['p_perm'] for r in SPEARMAN):.3f}" for f in (min, max)] == ["0.048", "0.449"]))
''')

md(r'''
**Reading.** On the questions whose answer is strictly shorter than the longest option, every arm gains at least as
much as overall (ratios above 1, against the shortcut's < 0.33); on the questions whose answer is tied for the longest
the gain is about as large (7-11 points), and only on the few whose answer is the unique longest is it small (at most
3.7 points, intervals including 0). The two categories where the rule is strongest, biology (43.7%) and psychology
(37.5%), gain less than each arm's overall gain, and across the 14 categories the gain correlates negatively with the
rule's accuracy (Spearman -0.22 to -0.54, permutation p from 0.048 to 0.449; reported without a threshold). The gain
is not a length shortcut.

How often each arm picks a longest option (% of questions, macro); the last column is how often a random pick would.
''')

code(r'''
LONGEST = list(rn.LONGEST_SCORINGS)
rows, CHOSE = [], {}
for label, per_scoring in P3["chose_longest"].items():
    random_pick = next((v["expected_random_macro"] for v in per_scoring.values() if "missing" not in v), None)
    CHOSE[label] = {s: per_scoring[s].get("macro") for s in LONGEST} | {"random": random_pick}
    rows.append([rn.readable(label), *("missing" if "missing" in per_scoring[s] else rn.fmt(per_scoring[s]["macro"], 1)
                                       for s in LONGEST), rn.fmt(random_pick, 1)])
display(frame(rows, ["arm", *(s + (" (exploratory)" if records.SCORINGS[s].exploratory else "") for s in LONGEST),
                     "random choice"]))
trained = [CHOSE[label] for label, _, _ in ARMS3]
holds("6b: random pick 30%, the base model 36% (plain), the trained arms 31-32%", lambda: (
    all(round(c["random"]) == 30 for c in CHOSE.values()) and round(CHOSE["base"]["plain"]) == 36
    and all(31 <= round(c["plain"]) <= 32 for c in trained)))
holds("6b: plain_sum and per-token PMI 19-26%, option-only and summed PMI 37-40%", lambda: all(
    19 <= round(c[s]) <= 26 for c in CHOSE.values() for s in ("plain_sum", "pmi_token")) and all(
    37 <= round(c[s]) <= 40 for c in CHOSE.values() for s in ("option_only", "pmi")))
''')

md(r'''
**Reading.** Under the plain scoring the base model picks a longest option more often than a random pick would (36%
against 30%); the trained arms pick one less often than the base model (31-32%), about as often as a random pick.
Summing the loss over the answer tokens (`plain_sum`) or per-token PMI picks long options less often than a random
pick (19-26%); option-only and summed PMI scoring pick them more often (37-40%).
''')

md(r'''
### 6c. Answer prior and PMI (P3)

The gain of each trained arm over the base model under the other scorings (both arms scored the same way). Under
`option_only` the question is removed, so a gain there is a question-independent answer prior; PMI removes that
prior from the plain score. Pre-registered (P3): a gain gone under PMI scoring would sit in the answer prior; "gone"
(its interval includes 0 or lies below it) is a reading added after the results.
''')

code(r'''
rows = []
for scoring, spec in records.SCORINGS.items():
    if scoring == "plain":
        continue
    tag = " (exploratory)" if spec.exploratory else (" (pre-registered)" if scoring == "pmi" else "")
    rows.append([scoring + tag, *(ci_text(P3[label][f"gain_{scoring}"], True) for label, _, _ in ARMS3)])
display(frame(rows, ["scoring", *(name + ": gain [95% CI]" for _, name, _ in ARMS3)]))
holds("6c: option-only gains about 1.5 points, about 2 with BOS", lambda: all(
    1.3 <= est(P3[label]["gain_option_only"]) < 1.8 and 1.8 <= est(P3[label]["gain_bos_option_only"]) < 2.2
    for label, _, _ in ARMS3))
holds("6c: summed and per-token PMI gains 5-6 points of about 9, every interval above 0", lambda: all(
    5 <= est(P3[label][f"gain_{s}"]) < 6.1 and P3[label][f"gain_{s}"]["ci_low"] > 0 and 8.5 <= est(P3[label]["overall"])
    < 9.5 for label, _, _ in ARMS3 for s in ("pmi", "pmi_token")))
''')

md(r'''
**Reading.** Without the question, the arms gain only about 1.5 points (2 with BOS): a small answer prior. Under PMI,
summed or per token, 5-6 of the 9 points remain, all with intervals above 0, so most of the gain depends on the
question.

### 6d. Repeated test questions

The authors' split leaves some test questions identical to a training question of the same category. Below:
`repeats` have the same question and answer after stripping surrounding whitespace (the 92 left out further down),
`repeated_questions` only the same question, and the `verbatim_*` counts compare the texts without stripping.
''')

code(r'''
t0 = time.time()
REP = rn.repeats_section(n, n_without, SEED)  # n_without (section 4) has every number without the repeats
N_REPEATS = REP["counts"]["repeats"]["n"]
for subset, value in REP["counts"].items():
    print(f"{subset}: {value['n']} (" + ", ".join(f"{task} {k}" for task, k in value["per_task"].items()) + ")")
rows = [[rn.readable(label), "not pulled" if "missing" in v else v["n_questions"],
         "-" if "missing" in v else rn.fmt(v["pooled"], 1),
         "-" if "missing" in v else ", ".join(f"{task} {rn.fmt(acc, 1)}" for task, acc in v["per_task"].items())]
        for label, v in REP["accuracy_on_repeats"].items()]
display(frame(rows, ["arm", "repeats", "% correct on them", "% correct per category"]))
W = REP["without"]
rows = []
for label, name, source in [("base", "base model", BASE), *ARMS3, ("dt_n0d0_t4", "our DT on the T4", "dt-n0d0-t4")]:
    gain_without = W["P3"].get(label, {}).get("overall")
    rows.append([name, ci_text(RUNS_ACC[source]["accuracy"]) if source in RUNS_ACC else "not pulled",
                 ci_text(W["P1"][label]),
                 ci_text(RUNS_ACC[source]["gain"], True) if "gain" in RUNS_ACC.get(source, {}) else "",
                 "" if gain_without is None else ci_text(gain_without, True)])
display(frame(rows, ["arm", "accuracy, all questions", f"accuracy without the {N_REPEATS} repeats",
                     "gain, all questions", "gain without the repeats"]))
print(f"without the {N_REPEATS} repeats:")
print("  our DT minus FFT:", ci_text(W["P7"]["dt_minus_fft_lr3e-6"], True))
print("  our DT minus the released masks:", ci_text(W["P1"]["dt_n0d0_minus_authors_masks"], True))
for label, name, _ in ARMS3:
    ratios = [W["P3"][label].get(f"shorter_share_of_gain_{unit}") for unit in ("char", "tok")]
    print(f"  {name}: BOS's share of the gain {ci_text(W['P2'][f'bos_share_of_{label}_gain'])}; "
          f"gain under summed PMI {ci_text(W['P3'][label]['gain_pmi'], True)}; shorter-subset gain / overall gain "
          + " and ".join("n/a" if r is None else rn.fmt(r["ratio"]) for r in ratios) + " (characters and tokens)")
print(f"({time.time() - t0:.0f} s)")
ON_REPEATS = REP["accuracy_on_repeats"]
holds("6d: 92 repeats, all in health and law (46 each)", lambda: N_REPEATS == 92
      and REP["counts"]["repeats"]["per_task"] == {"health": 46, "law": 46})
holds("6d: trained arms 89-99% correct on the repeats, the base model 11%", lambda: round(ON_REPEATS["base"]["pooled"])
      == 11 and all(89 <= round(ON_REPEATS[label]["pooled"]) <= 99 for label, _, _ in ARMS3))
holds("6d: in law FFT answers all 46 repeats, our DT 36", lambda: ON_REPEATS["fft_lr3e-6_d0"]["per_task"]["law"] == 100
      and round(ON_REPEATS["dt_n0d0"]["per_task"]["law"] * 46 / 100) == 36)
holds("6d: gains drop by about 2 points, from about 9 to about 7", lambda: all(
    8.5 <= est(RUNS_ACC[source]["gain"]) < 9.5 and 6.5 <= est(W["P3"][label]["overall"]) < 7.5
    and 1.8 <= est(RUNS_ACC[source]["gain"]) - est(W["P3"][label]["overall"]) < 2.4 for label, _, source in ARMS3))
holds("6d: without the repeats DT minus FFT includes 0; BOS share below 0.5, PMI gains above 0, length ratios "
      "above 1", lambda: W["P7"]["dt_minus_fft_lr3e-6"]["ci_low"] < 0 < W["P7"]["dt_minus_fft_lr3e-6"]["ci_high"]
      and all(W["P2"][f"bos_share_of_{label}_gain"]["ci_high"] < 0.5 and W["P3"][label]["gain_pmi"]["ci_low"] > 0
              and min(W["P3"][label][f"shorter_share_of_gain_{u}"]["ratio"] for u in ("char", "tok")) > 1
              for label, _, _ in ARMS3))
''')

code(r'''
TRAINED = [(source, label, color) for source, label, color in ARMS if source != BASE]
REPEAT_TASKS = list(REP["counts"]["repeats"]["per_task"])
GAIN = {source: records.gains(records.task_accuracy(n.choices(source)), records.task_accuracy(n.choices(BASE)))
        for source, _, _ in TRAINED}
GAIN_WITHOUT = {source: records.gains(records.task_accuracy(n_without.choices(source)),
                                      records.task_accuracy(n_without.choices(BASE))) for source, _, _ in TRAINED}
with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    height, offsets = 0.25, [0.27, 0.0, -0.27]
    for i, task in enumerate(ORDER):
        for (source, _, color), offset in zip(TRAINED, offsets):
            ax.barh(i + offset, GAIN[source][task], height=height, color=color, zorder=2)
            if task in REPEAT_TASKS:
                ax.scatter(GAIN_WITHOUT[source][task], i + offset, marker="D", s=30, facecolor="white",
                           edgecolor=F.INK, linewidth=1.1, zorder=4)
    ax.axvline(0, color=F.INK, lw=0.8, zorder=3)
    repeats = REP["counts"]["repeats"]["per_task"]
    ax.set_yticks(range(len(ORDER)), [task + (f" ({repeats[task]} repeats)" if task in repeats else "")
                                      for task in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel("gain over the base model (percentage points)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Patch(color=color, label=label + ", all questions") for _, label, color in TRAINED]
    handles.append(Line2D([], [], marker="D", ls="", markersize=6, markerfacecolor="white", markeredgecolor=F.INK,
                          label=f"the same arm without the {N_REPEATS} repeated questions"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.07), ncol=2)
    ax.set_title("Notebook figure 3. Gain per category; health and law also without the repeated questions")
    show_figure(fig)
WITH = [GAIN[source][task] for source, _, _ in TRAINED for task in REPEAT_TASKS]
WITHOUT = [GAIN_WITHOUT[source][task] for source, _, _ in TRAINED for task in REPEAT_TASKS]
OTHERS = [GAIN[source][task] for source, _, _ in TRAINED for task in paths.TASKS if task not in REPEAT_TASKS]
print(f"gains in {' and '.join(REPEAT_TASKS)} (trained arms): {min(WITH):.1f} to {max(WITH):.1f} points with the "
      f"repeats, {min(WITHOUT):.1f} to {max(WITHOUT):.1f} without them; the other categories: {min(OTHERS):.1f} to "
      f"{max(OTHERS):.1f}")
holds("6d: health and law gain 14-27 points with the repeats and 3-11 without, inside the others' 1-13", lambda: (
    f"{min(WITH):.0f}-{max(WITH):.0f}" == "14-27" and f"{min(WITHOUT):.0f}-{max(WITHOUT):.0f}" == "3-11"
    and f"{min(OTHERS):.0f}-{max(OTHERS):.0f}" == "1-13"
    and min(OTHERS) <= min(WITHOUT) <= max(WITHOUT) <= max(OTHERS)))
''')

md(r'''
**Reading.** The trained arms answer 89-99% of the 92 repeated questions (the base model 11%), all of them in health
and law; in law FFT answers all 46 and our DT 36, which accounts for most of FFT's lead there (section 5). Without
the repeats, the gains in health and law fall from 14-27 points to 3-11, inside the range of the other categories
(1-13; notebook figure 3), the overall gains drop by about 2 points (from about 9 to about 7), and DT still matches
FFT. The other conclusions of this section hold without the repeats: BOS's share of the gain stays far below one
half, the gain under summed PMI stays above 0 and the shorter-subset ratios stay above 1.
''')

md(r'''
### 6e. Question-shuffled training (P3)

`dt-shufq` and `fft-shufq` train like `dt-n0d0` and `fft-lr3e-6-d0` on answers paired with other questions of their
category: they can learn which texts are answers, but not how a question selects one. Pre-registered (P3): if
question-shuffled DT recovers >= 2/3 of DT's gain, the gain is mainly question-independent (FFT by analogy); the
share's interval comes from the same resamples as both gains. Then the shuffled runs (and FFT at lr 1e-5) under the
plain, option-only, summed-PMI and per-token PMI scorings, each minus the base model scored the same way
(`analysis.review`, exploratory).
''')

code(r'''
t0 = time.time()
SHARES = [("dt", "question-shuffled DT (dt-shufq) / our DT (dt-n0d0)"),
          ("fft", "question-shuffled FFT (fft-shufq) / FFT (lr 3e-6), by analogy")]
rows = [[name, ci_text(P3[f"shufq_share_of_{label}_gain"]), rn.fmt(P3[f"shufq_share_of_{label}_gain"].get(
    "meets_threshold")), ci_text(W["P3"][f"shufq_share_of_{label}_gain"])] for label, name in SHARES]
display(frame(rows, ["share of the gain over the base model", "share [95% CI]",
                     "share >= 2/3 (mainly question-independent)?", f"without the {N_REPEATS} repeats [95% CI]"]))
SCORED = review.scorings_review(n, n_without)
display(table_with(blocks_of(review.scorings_lines(SCORED)), "scoring").set_index(["run", "scoring"]))
print(f"({time.time() - t0:.0f} s)")


def scored(run: str, scoring: str, key: str = "minus_base", which: str = "all") -> dict:
    """One entry of the table above (``analysis.review.scorings_review``)."""
    return SCORED["models"][run][scoring][which][key]


holds("6e: shares 0.37 [0.23, 0.50] (DT) and 0.49 [0.36, 0.62] (FFT), below 2/3; without the repeats 0.25 "
      "[0.08, 0.42] and 0.37 [0.20, 0.53]", lambda: (
          [ci_text(P3[f"shufq_share_of_{label}_gain"]) for label, _ in SHARES] == ["0.37 [0.23, 0.50]",
                                                                                   "0.49 [0.36, 0.62]"]
          and [ci_text(W["P3"][f"shufq_share_of_{label}_gain"]) for label, _ in SHARES] == ["0.25 [0.08, 0.42]",
                                                                                            "0.37 [0.20, 0.53]"]
          and not any(P3[f"shufq_share_of_{label}_gain"]["meets_threshold"] for label, _ in SHARES)
          and all(P3[f"shufq_share_of_{label}_gain"]["ci_high"] < plan.P3_SHUFQ_FRACTION for label, _ in SHARES)))
holds("6e: shuffled DT gains +3.24 [+1.96, +4.52] (plain); option-only 13.30 and 14.02 against 13.55 and 14.64 plain",
      lambda: rn.ci(scored("dt-shufq", "plain"), signed=True) == "+3.24 [+1.96, +4.52]" and [
          rn.fmt(scored(run, scoring, "accuracy")["macro"]) for run in ("dt-shufq", "fft-shufq")
          for scoring in ("option_only", "plain")] == ["13.30", "13.55", "14.02", "14.64"])
holds("6e: under summed PMI both shuffled runs fall below the base model (-2.13 [-3.61, -0.64], -1.48 [-2.95, -0.03]); "
      "under per-token PMI -0.62 and -0.64, intervals including 0", lambda: (
          [rn.ci(scored(run, "pmi"), signed=True) for run in ("dt-shufq", "fft-shufq")]
          == ["-2.13 [-3.61, -0.64]", "-1.48 [-2.95, -0.03]"]
          and [rn.fmt(est(scored(run, "pmi_token")), signed=True) for run in ("dt-shufq", "fft-shufq")]
          == ["-0.62", "-0.64"]
          and all(scored(run, "pmi_token")["ci_low"] < 0 < scored(run, "pmi_token")["ci_high"]
                  for run in ("dt-shufq", "fft-shufq"))))
holds("6e: FFT at lr 1e-5 keeps +2.85 [+1.21, +4.49] over the base model under summed PMI",
      lambda: rn.ci(scored("fft-lr1e-5-d0", "pmi"), signed=True) == "+2.85 [+1.21, +4.49]")
''')

md(r'''
**Reading.** Trained on answers paired with other questions, DT gains +3.24 [+1.96, +4.52] points, 0.37 [0.23, 0.50]
of dt-n0d0's gain, and FFT 0.49 [0.36, 0.62] of its own: both below P3's bar of 2/3 for a mainly question-independent
gain (upper bounds 0.50 and 0.62; without the repeats 0.25 [0.08, 0.42] and 0.37 [0.20, 0.53]). The shuffled runs score
almost as well without the question (option-only 13.30 and 14.02, against 13.55 and 14.64 plain) and fall below the
base model under summed PMI (DT -2.13 [-3.61, -0.64], FFT -1.48 [-2.95, -0.03]); under per-token PMI they are level
with it (-0.62 and -0.64, intervals including 0). They learn which texts are answers, not how a question selects one;
FFT at lr 1e-5, trained on the right pairs, keeps +2.85 [+1.21, +4.49] points under summed PMI.

### 6f. Specific to the category: the transfer run (P4)

`e-authors-transfer` evaluates every released mask on every category (14 x 14). Pre-registered (P4): the gain is
specific to the subject if a category's own mask beats the other 13 masks on its questions; the statistic is the mean
of the diagonal minus the mean of the off-diagonal, per evaluated category and overall, paired by question (95% CIs
from the within-category bootstrap). Then the other masks against the base model on the same questions
(`analysis.review`, exploratory), and how the released masks' gain splits into the repeats, what any category's mask
brings and what only the category's own mask brings.
''')

code(r'''
t0 = time.time()
P4 = rn.p4(n)
OM = review.other_masks_review(n, n_without)
OTHERS_PER_TASK = {which: {task: review.noise_free(v["others_minus_base"]) for task, v in OM[which]["per_task"].items()}
                   for which in review.WHICH}
rows = [[task, ci_text(P4["by_eval_task"][task], True), ci_text(W["P4"]["by_eval_task"][task], True),
         *(rn.fmt(OTHERS_PER_TASK[which][task], signed=True) for which in review.WHICH)] for task in paths.TASKS]
rows.append(["all categories (macro)", ci_text(P4["diagonal_minus_off_diagonal"], True),
             ci_text(W["P4"]["diagonal_minus_off_diagonal"], True),
             *(ci_text(OM[which]["others_minus_base"], True) for which in review.WHICH)])
display(frame(rows, ["evaluated category", "own mask minus the other 13 (P4) [95% CI]",
                     f"own minus the other 13, without the {N_REPEATS} repeats", "other masks minus base",
                     "other masks minus base, without the repeats"]))
DECOMPOSITION = OM["decomposition"]
print(f"the released masks' gain {DECOMPOSITION['gain']:.3f} = {DECOMPOSITION['repeats']:+.3f} (the {N_REPEATS} "
      f"repeats) {DECOMPOSITION['other_masks_minus_base']:+.3f} (any category's mask: the other masks minus the base) "
      f"{DECOMPOSITION['own_minus_other_masks']:+.3f} (the category's own mask: own minus the other masks) "
      f"{review.noise_free(DECOMPOSITION['residual']):+.3f} (residual); the last three without the repeats")
print(f"({time.time() - t0:.0f} s)")
display(Image(filename=str(FIGURES_DIR / "F3_own_minus_others.png"), width=480))
F3_DATA = pd.read_csv(FIGURE_DATA_DIR / "F3_own_minus_other.csv").set_index("eval_task")
P4_BY_TASK = {"all": {**P4["by_eval_task"], F.OVERALL: P4["diagonal_minus_off_diagonal"]},
              "without_repeats": {**W["P4"]["by_eval_task"], F.OVERALL: W["P4"]["diagonal_minus_off_diagonal"]}}
holds("6f: the committed figure's data (figures/data/F3_own_minus_other.csv, 4 decimals) match the numbers above",
      lambda: all(abs(F3_DATA.loc[task, key + suffix] - P4_BY_TASK[which][task][key]) < 1e-4
                  for which, suffix in (("all", ""), ("without_repeats", "_without_repeats"))
                  for task in P4_BY_TASK[which] for key in ("estimate", "ci_low", "ci_high")) and len(F3_DATA) == 15)
holds("6f: own minus the other 13 +7.01 [+5.77, +8.28], +4.99 [+3.79, +6.21] without the repeats; above 0 in 12 "
      "categories (all but business and engineering), below 0 in none", lambda: (
          ci_text(P4["diagonal_minus_off_diagonal"], True) == "+7.01 [+5.77, +8.28]"
          and ci_text(W["P4"]["diagonal_minus_off_diagonal"], True) == "+4.99 [+3.79, +6.21]"
          and sorted(set(paths.TASKS) - set(P4["eval_tasks_above_0"])) == ["business", "engineering"]
          and P4["eval_tasks_below_0"] == []))
holds("6f: health (+18.12) and law (+12.65) the largest; without the repeats +1.31 and +1.14, intervals including 0; "
      "10 of 14 above 0", lambda: (
          sorted(P4["by_eval_task"], key=lambda task: est(P4["by_eval_task"][task]))[-2:] == ["law", "health"]
          and [rn.fmt(est(P4_BY_TASK[which][task]), signed=True) for which in review.WHICH
               for task in ("health", "law")] == ["+18.12", "+12.65", "+1.31", "+1.14"]
          and all(W["P4"]["by_eval_task"][task]["ci_low"] < 0 < W["P4"]["by_eval_task"][task]["ci_high"]
                  for task in ("health", "law"))
          and len(W["P4"]["eval_tasks_above_0"]) == 10 and W["P4"]["eval_tasks_below_0"] == []))
holds("6f: the other masks +2.13 [+1.29, +2.99] over the base (+2.10 [+1.22, +2.99] without the repeats), most on "
      "health (+6.75)", lambda: (
          [ci_text(OM[which]["others_minus_base"], True) for which in review.WHICH]
          == ["+2.13 [+1.29, +2.99]", "+2.10 [+1.22, +2.99]"]
          and max(OTHERS_PER_TASK["all"], key=OTHERS_PER_TASK["all"].get) == "health"
          and rn.fmt(OTHERS_PER_TASK["all"]["health"], signed=True) == "+6.75"))
holds("6f: gain 9.143 = 2.056 (repeats) + 2.099 (other masks) + 4.988 (own mask) + 0.000 (residual)", lambda: [
    f"{abs(DECOMPOSITION[key]):.3f}" for key in ("gain", "repeats", "other_masks_minus_base", "own_minus_other_masks",
                                                 "residual")] == ["9.143", "2.056", "2.099", "4.988", "0.000"])
''')

md(r'''
**Reading.** On average over the 14 categories, a released mask gains 7.01 [5.77, 8.28] points more on its own
category than the other 13 masks gain on it, with 95% intervals above 0 in 12 of the 14 categories (all but business
and engineering) and below 0 in none: P4 reads subject-specific. Health (+18.12) and law (+12.65) lead, but without
the 92 repeated questions their own-mask advantage falls to +1.31 and +1.14 (intervals including 0), and the average
over the 14 categories to 4.99 [3.79, 6.21] (10 of 14 categories above 0). The other masks still gain +2.13
[+1.29, +2.99] points over the base model (+2.10 [+1.22, +2.99] without the repeats), most on health (+6.75). Of
the released masks' 9.14-point gain, 2.06 come from the repeats, 2.10 arise with any category's mask and 4.99 only
with the category's own mask (the last two without the repeats; the residual is 0.00).
''')

# ------------------------------------------------------------------------------------------------------ dynamics

md(r'''
## 7. Training dynamics of our DT run

From `results/runs/dt-n0d0/history.jsonl`, logged every 10 of the 400 steps for each category: the sparsity (the
share of mask logits at or below 0, i.e. the weights the hard mask deletes; step 0 from `run.json`) and the training
loss of that step's batch (cross-entropy per answer token), with FFT's loss for comparison. The grey band is the range
of the 14 released masks (from `figures/data/report_numbers.json`).
''')

code(r'''
SAVED = int_keys(json.loads((FIGURE_DATA_DIR / "report_numbers.json").read_text()))  # the committed report numbers
history = results.read_history(DT)
initial = results.read_json(DT, "run.json")["tasks"]
sparsity = pd.concat([pd.DataFrame([{"task": task, "step": 0, "sparsity": value["initial"]["sparsity"]}
                                    for task, value in initial.items()]),
                      history[["task", "step", "sparsity"]]], ignore_index=True)
sparsity["percent"] = 100 * sparsity["sparsity"]
mean_sparsity = sparsity.groupby("step")["percent"].mean()
fft_history = results.read_history(FFT)
released_low, released_high = SAVED["released_masks"]["percent_min"], SAVED["released_masks"]["percent_max"]

with plt.rc_context(STYLE):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    left.axhspan(released_low, released_high, color=F.GRID, zorder=1)
    for _, group in sparsity.groupby("task"):
        left.plot(group["step"], group["percent"], color=F.RULE, lw=0.7, alpha=0.7, zorder=2)
    left.plot(mean_sparsity.index, mean_sparsity.values, color=F.COLOR["dt"], lw=2, zorder=3)
    left.annotate(f"{mean_sparsity[0]:.2f}% at the start", (0, mean_sparsity[0]), xytext=(8, -6),
                  textcoords="offset points", ha="left", va="top", color=F.INK)
    left.annotate(f"{mean_sparsity[400]:.2f}%", (400, mean_sparsity[400]), xytext=(6, 0), textcoords="offset points",
                  ha="left", va="center", color=F.INK, annotation_clip=False)
    left.set_ylim(0, None)
    left.set_xlabel("training step")
    left.set_ylabel("deleted weights (% of the gate_proj weights)")
    left.set_title("Sparsity of the hard mask")
    for _, group in history.groupby("task"):
        right.plot(group["step"], group["ce_loss"], color=F.RULE, lw=0.7, alpha=0.7, zorder=2)
    right.plot(*zip(*history.groupby("step")["ce_loss"].mean().items()), color=F.COLOR["dt"], lw=2, zorder=4)
    if fft_history is not None:
        right.plot(*zip(*fft_history.groupby("step")["ce_loss"].mean().items()), color=F.COLOR["fft"], lw=2, zorder=3)
    right.set_ylim(0, None)
    right.set_xlabel("training step")
    right.set_ylabel("training loss (nats per answer token)")
    right.set_title("Loss of each step's batch")
    for ax in (left, right):
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlim(0, 400)
        ax.set_xticks(range(0, 401, 100))
    handles = [Line2D([], [], color=F.RULE, lw=0.7, label="one category (DT)"),
               Line2D([], [], color=F.COLOR["dt"], lw=2, label="our DT, mean of the 14 categories"),
               Line2D([], [], color=F.COLOR["fft"], lw=2, label="FFT (lr 3e-6), mean of the 14 categories"),
               Patch(color=F.GRID, label=f"released masks: {released_low:.3f}-{released_high:.3f}%")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    fig.suptitle("Notebook figure 4. dt-n0d0 during training (A100)", x=0.07, ha="left", fontsize=10)
    fig.tight_layout()
    show_figure(fig)

steps = [0, 100, 200, 300, 400]
print("mean sparsity (%) at steps " + ", ".join(map(str, steps)) + ": "
      + ", ".join(f"{mean_sparsity[s]:.3f}" for s in steps))
start = [v["initial"] for v in initial.values() if "wanda_deleted" in v["initial"]]
if start:  # run.json: the initial mask's deletions, and those in the Wanda set (the prior puts them below 0)
    in_wanda = 100 * np.mean([s["wanda_deleted"] / (s["deleted"] / s["sparsity"]) for s in start])
    outside = 100 * np.mean([(s["deleted"] - s["wanda_deleted"]) / (s["deleted"] / s["sparsity"]) for s in start])
    print(f"at the start: {in_wanda:.3f}% of the weights deleted in the Wanda set and {outside:.3f}% outside it, "
          f"where the initial noise lies below -3 standard deviations (expected share: Phi(-3) = 0.135%)")
    holds("7: the start is 0.049% in the Wanda set and 0.135% outside it",
          lambda: f"{in_wanda:.3f}" == "0.049" and f"{outside:.3f}" == "0.135")
else:
    STALE.append("7: the start composition (no wanda_deleted in run.json)")
holds("7: 0.18% at the start, 0.96% at the end, inside the released masks' range; most growth by step 200", lambda: (
    f"{mean_sparsity[0]:.2f}" == "0.18" and f"{mean_sparsity[400]:.2f}" == "0.96"
    and released_low <= mean_sparsity[400] <= released_high
    and mean_sparsity[200] - mean_sparsity[0] > 0.75 * (mean_sparsity[400] - mean_sparsity[0])))
loss = history.groupby("step")["ce_loss"].mean()
fft_loss = None if fft_history is None else fft_history.groupby("step")["ce_loss"].mean()
print(f"mean training loss, step 10 -> 400: DT {loss[10]:.2f} -> {loss[400]:.2f}"
      + ("" if fft_loss is None else f"; FFT {fft_loss[10]:.2f} -> {fft_loss[400]:.2f}"))
sharpness = history.groupby("step")["sharpness"].mean()
line = np.polyfit(sharpness.index, sharpness.values, 1)
print(f"sharpness of the soft mask at steps 10 and 400: {sharpness[10]:g} and {sharpness[400]:g} (a straight line "
      f"through all {len(sharpness)} logged steps misses by at most "
      f"{np.abs(sharpness.values - np.polyval(line, sharpness.index)).max():.2g})")
holds("7: the sharpness rises linearly", lambda: np.abs(sharpness.values - np.polyval(line, sharpness.index)).max() < 1)
holds("7: DT's loss falls about as fast as FFT's", lambda: abs((loss[10] - loss[400]) - (fft_loss[10] - fft_loss[400]))
      < 0.5 and (loss - fft_loss).abs().max() < 0.5)
STEPS = rn.steps_section(n)
rows = [["0 (the base model)", ci_text(STEPS["step0_base"]), "-", "-"]]
rows += [[str(step), ci_text(STEPS[f"step{step}"]["accuracy"]), ci_text(STEPS[f"step{step}"]["minus_base"], True),
          ci_text(STEPS[f"step{step}"]["minus_final"], True)] for step in rn.STEPS]
rows.append(["400 (the final masks)", ci_text(STEPS["step400_final"]), "-", "-"])
print("accuracy of dt-n0d0's masks saved during training (evaluated by e-dt-steps):")
display(frame(rows, ["step", "accuracy [95% CI]", "minus the base model", "minus the final masks"]))
''')

md(r'''
**Reading.** The masks start at 0.18% deleted (0.049% of the weights in the Wanda set, which the prior shifts below the
deletion threshold, and 0.135% outside it, where the initial noise lies below -3 standard deviations) and end at
0.96%, inside the released masks' range; most of the growth happens in the first half of training, while the
sharpness of the soft mask rises linearly. DT's loss falls about as fast as FFT's.
''')

# ----------------------------------------------------------------------------------------------------- forensics

md(r'''
## 8. Mask forensics (committed outputs; they need the masks)

The forensics read the masks themselves: the 14 released masks and our runs' initial, Wanda and final masks (outside
git; see the introduction). The notebook does not recompute them; it shows the committed figures and prints the key
numbers from `figures/data/report_numbers.json`, formatted by the same `analysis.report_numbers` functions that write
`report_numbers.md`. To recompute them, with `DL3_RESULTS` pointing at the full run folders and `DL3_DATA` holding
the released masks (README, "Reproducing" (f)):

```bash
python -m analysis.forensics authors --root "$DL3_RESULTS/runs" --out figures/data  # released masks: k, overlaps
python -m analysis.forensics runs --root "$DL3_RESULTS/runs" --out figures/data     # our runs, P5, shared-start null
python -m analysis.figures --root "$DL3_RESULTS/runs" --out figures --only F4,F5    # Figures F4 and F5
python -m analysis.report_numbers --out figures/data                                # report_numbers.md / .json
figures/make_figures.sh                                                             # or every step in order
```
''')

code(r'''
settings = SAVED["settings"]
saved_runs = {r["run"] for r in SAVED["status"] if r["present"]}
print(f"{show_path(FIGURE_DATA_DIR / 'report_numbers.json')}: {settings['n_boot']:,} resamples, seed "
      f"{settings['seed']}; shared-start null: {settings['shared_start_null']}")
newer = sorted(PULLED - saved_runs)
print("runs in results/ that figures/data does not include yet:", ", ".join(newer) if newer else "none",
      "(rerun figures/make_figures.sh)" if newer else "")
RM = md_sections(rn.released_lines(SAVED["released_masks"]))["Released masks (forensics)"]
print("\n" + text_starting(RM, "14 masks") if SAVED["released_masks"].get("n_masks") else "released masks: missing")
display(Image(filename=str(FIGURES_DIR / "F4_k_histogram.png"), width=720))
''')

md(r'''
**How many released masks delete each weight** (k = 0-14), against two nulls. The pre-registered null: independent
masks at their per-layer rates. The exploratory shared-start null: every mask starts from the same noisy Wanda logits
and deletes independently given that start, with P(deleted | initial noise) measured on dt-n0d0, whose masks are
larger than the released ones (0.964% deleted on average against 0.850%); hence it is also scaled to each released
mask's size (the solid and dotted line in the figure above). Then the pairwise overlaps, in multiples of the overlap
two independent masks would have.
''')

code(r'''
display(table_with(RM, "k").set_index("k"))
PAIRS = table_with(RM, "weights compared").set_index("weights compared")
display(PAIRS)
NULL_K = SAVED["released_masks"].get("shared_start_null") or {}
RATIO = NULL_K.get("k_observed_over_expected") or {}
SCALED = (NULL_K.get("scaled") or {}).get("k_observed_over_expected") or {}


def span(ratios: dict, ks) -> str:
    """The range of observed / expected over ``ks``."""
    values = [ratios[k] for k in ks]
    return f"{min(values):.2f}-{max(values):.2f}"


if RATIO and SCALED:
    print(f"released masks, observed / expected: shared-start null as measured on {NULL_K.get('run')}: "
          f"{span(RATIO, range(1, 15))} for k = 1-14; scaled to the released masks' sizes: {span(SCALED, range(1, 6))} "
          f"for k = 1-5, {span(SCALED, range(6, 9))} for k = 6-8, {span(SCALED, range(9, 14))} for k = 9-13 "
          f"(dotted in the figure), {SCALED[14]:.2f} at k = 14 (the core)")
holds("8: dt-n0d0's masks 0.964% against the released 0.850%, 13% larger", lambda: (
    f"{NULL_K['run_final_percent_mean']:.3f}" == "0.964" and f"{SAVED['released_masks']['percent_mean']:.3f}" == "0.850"
    and round(100 * (NULL_K["run_final_percent_mean"] / SAVED["released_masks"]["percent_mean"] - 1)) == 13))
holds("8: independent null about 1,300 weights at k = 4 against 733,979 observed", lambda: round(
    SAVED["released_masks"]["k_expected_independent"][4], -2) == 1300 and SAVED["released_masks"]["k_observed"][4]
    == 733979)
holds("8: shared-start null as measured 0.83-1.19; scaled 0.88-1.04 (k 1-5), 1.10-1.27 (6-8), 1.40-2.42 (9-13)",
      lambda: span(RATIO, range(1, 15)) == "0.83-1.19" and span(SCALED, range(1, 6)) == "0.88-1.04"
      and span(SCALED, range(6, 9)) == "1.10-1.27" and span(SCALED, range(9, 14)) == "1.40-2.42")
holds("8: outside the Wanda sets the released masks share 26.9x chance, the scaled null 21.6x (mean of ratios)",
      lambda: [PAIRS.loc[next((i for i in PAIRS.index if key in i), None), "x chance (mean of ratios)"]
               for key in ("outside our Wanda sets", "scaled to the released masks, outside")] == ["26.9", "21.6"])
''')

md(r'''
**Reading.** Independent masks would almost never share a weight between more than three masks (about 1,300
expected at k = 4, against 733,979 observed): the released masks share far more than chance. The shared-start null
comes much closer. As measured on dt-n0d0, it stays within 0.83-1.19 of the released counts at every k, but its
masks are 13% larger. Scaled to each released mask's size, the like-for-like comparison drawn in the figure, it fits
the weights deleted by few masks (0.88-1.04 for k = 1-5) and predicts too few of those deleted by many: observed over
expected rises to 1.10-1.27 at k = 6-8 and to 1.40-2.42 at k = 9-13, where the null also depends on how the authors'
unreleased Wanda sets are modelled (the dotted part). Pairwise, outside the Wanda sets, the released masks share 26.9
times the chance overlap against the scaled null's 21.6. The released masks thus agree beyond what one shared noise
draw explains (exploratory; possible causes, not tested here: shared learning, or a steeper dependence on the noise
in the authors' run, whose draw we do not have).
''')

md(r'''
**The released masks cut into parts** (P6). Pre-registered: the k = 14 core alone scores like the base model (within
1 point), i.e. the shared core, which the Wanda prior seeds, adds almost nothing; Wanda against random positions is
reported. `e-authors-parts` evaluates every released mask cut to its core (`core_only`), without its core
(`tail_only`), cut to a random half of its deletions in each layer (`half`), and replaced by as many random positions
per layer (`random_count`); each part against the base model and against the full masks, paired by question
(`analysis.report_numbers.p6`).
''')

code(r'''
P6 = rn.p6(n)
PARTS = {"core_only": "the k = 14 core only", "tail_only": "without the core (the tails)",
         "half": "a random half of each mask", "random_count": "random positions, each mask's per-layer count"}
rows = [[f"{part}: {name}", ci_text(RUNS_ACC[f"e-authors-parts:authors/{part}"]["accuracy"]),
         ci_text(P6[f"{part}_minus_base"], True), ci_text(P6[f"{part}_minus_authors_masks"], True)]
        for part, name in PARTS.items()]
display(frame(rows, ["released masks cut to", "accuracy [95% CI]", "minus the base model [95% CI]",
                     "minus the full released masks [95% CI]"]))
print(f"P6: the core within {plan.P6_CORE_TOLERANCE:g} point of the base model: "
      f"{rn.fmt(P6['core_only_minus_base'].get('within_tolerance'))}")
print("without noise, the Wanda set's positions minus random positions (dt-nonoise minus dt-randpos, A100):",
      ci_text(P6["wanda_minus_random_positions_sigma0"], True))
holds("8: the core +0.28 [+0.03, +0.58] above the base model, within P6's 1 point", lambda: (
    ci_text(P6["core_only_minus_base"], True) == "+0.28 [+0.03, +0.58]"
    and P6["core_only_minus_base"]["within_tolerance"]))
holds("8: without the core +0.04 [-0.29, +0.38] from the full masks; a random half +3.73 [+2.57, +4.89] over the base; "
      "random positions -0.02 [-0.50, +0.47]", lambda: [
          ci_text(P6[key], True)
          for key in ("tail_only_minus_authors_masks", "half_minus_base", "random_count_minus_base")]
      == ["+0.04 [-0.29, +0.38]", "+3.73 [+2.57, +4.89]", "-0.02 [-0.50, +0.47]"])
holds("8: without noise, the Wanda positions minus random positions +0.04 [-0.42, +0.48]",
      lambda: ci_text(P6["wanda_minus_random_positions_sigma0"], True) == "+0.04 [-0.42, +0.48]")
''')

md(r'''
**Reading.** Cut to their core, the released masks score 0.28 [0.03, 0.58] points above the base model, inside P6's
1 point: the core adds almost nothing, and P6 holds. Without the core the masks keep their accuracy (+0.04 [-0.29,
+0.38] against the full masks); a random half of each mask keeps +3.73 [+2.57, +4.89] of the 9.14 points, and
deleting as many random weights per layer does nothing (-0.02 [-0.50, +0.47]). Without noise, starting from random
positions instead of the Wanda set changes nothing either (+0.04 [-0.42, +0.48]; the variants below). The gain lies in
the tails.
''')

md(r'''
**Our DT run and the shared-start null** (exploratory). What the null is built from: in dt-n0d0, the share of weights
that end deleted, by their standardised initial noise z (outside the Wanda set), and the pairwise overlaps of its
masks against the null's. Then P5's overlap cells (pre-registered): if the noise drives the deletions, one category
trained from two noise draws overlaps about as little as two categories from two draws, and far less than two
categories from one draw; if the training signal drives them, one category overlaps highly across draws. The cells
use `dt-n1d0` (another noise draw) and `dt-n0d0-rep` (an exact repeat: the floor); `dt-n0d1` (another data order)
and the released masks (another draw, trained by the authors) are exploratory.
''')

code(r'''
NULL = md_sections(rn.null_lines(SAVED["dt_runs"].get("shared_start_null")))
NULL = NULL.get("Shared-start null (exploratory)", [])
print(text_starting(NULL, "M masks") + "\n")
display(table_with(NULL, "initial z, outside the Wanda set").set_index("initial z, outside the Wanda set"))
print(text_starting(NULL, "Inside the Wanda set"))
print(text_starting(NULL, "Pairwise x chance"))
DTR = md_sections(rn.dt_runs_lines(SAVED["dt_runs"]))
cells = table_with(DTR.get("P5 overlaps of the final deletions, A100 runs", []), "cell")
if cells is not None:
    done = ~cells["runs"].str.startswith("not run")
    print("\nP5 overlaps of the final deletions (A100; mean Jaccard outside the Wanda sets and x chance):")
    display(cells[done].set_index("cell"))
    if not done.all():
        print("not pulled:", "; ".join(f"{c} {r.removeprefix('not run ')}" for c, r in
                                       zip(cells.loc[~done, "cell"], cells.loc[~done, "runs"])))
ratios = table_with(DTR.get("P5 overlaps of the final deletions, A100 runs", []),
                    "ratio of mean Jaccard (outside Wanda)")
if ratios is not None:
    display(ratios.set_index("ratio of mean Jaccard (outside Wanda)"))
FORENSICS_RUNS = json.loads((FIGURE_DATA_DIR / "forensics_runs.json").read_text())  # also lists every pair of masks
TWO_DRAWS = {}  # P5's cell "same task diff noise" (one category trained from two noise draws), by basis
for basis, key in (("outside the Wanda sets", "noise_table"), ("all deletions", "noise_table_all_deletions")):
    overlap = SAVED["dt_runs"][key]["same_task_diff_noise"]
    pairs = FORENSICS_RUNS[key]["cells"]["same_task_diff_noise"]["pairs"]
    TWO_DRAWS[basis] = {**overlap, "percent": 100 * overlap["mean_intersection"] / overlap["mean_size"],
                        "pair_percents": [100 * p["intersection"] / ((p["size_a"] + p["size_b"]) / 2) for p in pairs],
                        "pair_mean_intersection": float(np.mean([p["intersection"] for p in pairs]))}
print(f"\none category from two noise draws ({' vs '.join(TWO_DRAWS['all deletions']['runs'])}, a pair of masks per "
      "category): the share of a mask's deletions that the other mask also makes (mean intersection over mean size; "
      "the range over the pairs: each pair's intersection over its mean size) and the mean Jaccard")
for basis, overlap in TWO_DRAWS.items():
    print(f"  {basis}: {overlap['percent']:.0f}% ({overlap['mean_intersection']:,.0f} of {overlap['mean_size']:,.0f}; "
          f"{min(overlap['pair_percents']):.1f}-{max(overlap['pair_percents']):.1f}% over the "
          f"{len(overlap['pair_percents'])} pairs), mean Jaccard {overlap['mean_jaccard']:.3f}")
display(Image(filename=str(FIGURES_DIR / "F5_noise.png"), width=720))
Z = table_with(NULL, "initial z, outside the Wanda set").set_index("initial z, outside the Wanda set")
CELLS = cells.set_index("cell")
RATIOS = ratios.set_index("ratio of mean Jaccard (outside Wanda)")["value"]
holds("8: P(final deleted) 0.001% at z >= 0, 1.3% at -1.5..-1, 43% at -3..-2.75, 62% at -4..-3, 93% below -4",
      lambda: [Z.loc[z, "P(final deleted) %"] for z in ("z >= 0", "-1.5 <= z < -1", "-3 <= z < -2.75", "-4 <= z < -3",
                                                         "z < -4")] == ["0.001", "1.300", "42.927", "62.144", "93.272"])
holds("8: 95.5% of the newly deleted weight-tasks started at z < -1",
      lambda: "95.5% started at z < -1" in text_starting(NULL, "Inside the Wanda set"))
holds("8: dt-n0d0's masks 22.5x chance outside the Wanda sets, the null 21.6x (means of the per-pair ratios); "
      "22.3x and 21.4x as ratios of means",
      lambda: "22.3x outside the Wanda sets; the null expects 24.4x and 21.4x" in text_starting(NULL, "Pairwise x")
      and CELLS.loc["diff task same noise", "x chance"] == "22.5"
      and PAIRS.loc["shared-start null, outside the Wanda sets (expected)", "x chance (mean of ratios)"] == "21.6")
holds("8: every P5 cell measured: the repeat 0.992 (109.0x), one category from two draws 0.036 (7.5x), two "
      "categories from one draw 0.114 (22.5x), from two draws 0.005 (1.1x), another data order 0.389 (60.6x); the "
      "released masks 4.9x (same category) and 1.1x (different)", lambda: done.all() and [
          (CELLS.loc[c, "outside Wanda: mean Jaccard [min, max]"].split()[0], CELLS.loc[c, "x chance"])
          for c in ("same task same noise", "same task diff noise", "diff task same noise", "diff task diff noise",
                    "same task same noise diff data", "same task released", "diff task released")] == [
          ("0.9922", "109.0"), ("0.0363", "7.5"), ("0.1142", "22.5"), ("0.0052", "1.1"), ("0.3890", "60.6"),
          ("0.0215", "4.9"), ("0.0048", "1.1")])
holds("8: ratios 7.05 (one category / two categories, two draws), 3.15 (two categories one draw / one category two "
      "draws) and 8.69 (the repeat / two categories one draw)", lambda: [RATIOS.iloc[i] for i in (0, 1, 4)]
      == ["7.05", "3.15", "8.69"] and RATIOS.index[4].startswith("same task same noise (repeat)"))
holds("8: the two draws score 19.16 and 19.15 with masks whose mean Jaccard outside the Wanda sets is under 0.04",
      lambda: [rn.fmt(DTS["accuracy"][run]["macro"]) for run in ("dt-n1d0", DT)] == ["19.16", "19.15"]
      and float(CELLS.loc["same task diff noise", "outside Wanda: mean Jaccard [min, max]"].split()[0]) < 0.04)
holds("8: one category from two draws: each mask shares about 7% of its deletions outside the Wanda sets with the "
      "other (mean Jaccard 0.036) and about 12% of all its deletions (0.062); report_numbers.json and "
      "forensics_runs.json agree", lambda: (
          [f"{overlap['percent']:.0f}" for overlap in TWO_DRAWS.values()] == ["7", "12"]
          and [f"{overlap['mean_jaccard']:.3f}" for overlap in TWO_DRAWS.values()] == ["0.036", "0.062"]
          and all(len(overlap["pair_percents"]) == overlap["n_pairs"]
                  and abs(overlap["pair_mean_intersection"] - overlap["mean_intersection"]) < 1e-6
                  for overlap in TWO_DRAWS.values())))
''')

md(r'''
**Reading.** In dt-n0d0 the chance that a weight ends deleted rises steeply as its initial noise falls: 0.001% at
z >= 0, 1.3% at -1.5 <= z < -1 and 43% just above the deletion threshold (-3 <= z < -2.75), while 62-93% of the
weights that start below it (z < -3) stay deleted; 95.5% of the newly deleted weights started at z < -1. Under the
shared-start null, two categories trained from one noise draw overlap 21.6 times as much as independent masks outside
the Wanda sets; dt-n0d0's masks overlap 22.5 times (means of the per-pair ratios, as in the report and in P5's cells;
as ratios of means 21.4 and 22.3). P5's cells separate the draw from the category
(mean Jaccard outside the Wanda sets): an exact repeat shares 0.992 (109.0 times chance), one category trained from
two draws 0.036 (7.5 times), two categories from one draw 0.114 (22.5 times), two categories from two draws 0.005
(1.1 times), and changing only the data order leaves 0.389 (60.6 times; exploratory). Neither pure reading holds: the
draw decides more than the category (two categories of one draw overlap 3.15 times as much as one category of two
draws), but the category's own choice is well above chance (one category of two draws overlaps 7.05 times as much as
two categories of two draws). The two draws reach the same accuracy (19.16 and 19.15) with masks that share about 7%
of their deletions outside the Wanda sets (mean Jaccard 0.036) and about 12% of all their deletions (mean Jaccard
0.062). Against the released masks, trained from another draw, our masks overlap 4.9 times chance in the same category
and 1.1 times in different ones (exploratory).
''')

md(r'''
**Initialisation variants** (P5: pre-registered ranges for the final sparsity; P6: Wanda against random positions).
One run each on the A100, all with dt-n0d0's seeds: the noise std (0 = `dt-nonoise`, 0.005, 0.02; the paper's 0.01 is
dt-n0d0), random initial positions without noise (`dt-randpos`), a start with nothing deleted and no noise
(`dt-keepall`: +0.03 everywhere) and the sharpness at 1000 from the start (`dt-sharp1000`); then the seed runs. Below
them the Kaggle T4 copies, which ran first. The accuracy columns are computed live from the records; the mask columns
come from `figures/data`.
''')

code(r'''
VARIANTS = rn.variants_section(n)  # accuracies live; the mask statistics come from the committed dt_runs section
VS = md_sections(rn.variant_summary_lines(VARIANTS, SAVED["dt_runs"]))
VARIANT_TABLES = {}
for gpu in rn.GPUS:
    summary = table_with(VS.get(f"Initialisation variants, {gpu} runs: summary", []), "run")
    if summary is None:
        continue
    ran = summary["tasks"] != "not run"
    VARIANT_TABLES[gpu] = summary[ran].set_index("run")
    print(f"{gpu} runs:")
    display(VARIANT_TABLES[gpu])
    if not ran.all():
        print("not pulled (Kaggle outputs not downloaded):", ", ".join(summary.loc[~ran, "run"]))


def bounds_text(bounds: tuple) -> str:
    """A predicted range of analysis.plan (an end may be open)."""
    low, high = bounds
    return f"<= {high:.3f}" if low is None else f">= {low:.3f}" if high is None else f"{low:.3f}-{high:.3f}"


print("P5's predicted final sparsity (%): " + "; ".join(
    f"{run} " + ", ".join(f"{basis} {bounds_text(bounds)}" for basis, bounds in ranges.items())
    for run, ranges in plan.PREDICTED_SPARSITY.items()))
print(f"without noise, the Wanda start minus the keep-all start (dt-nonoise minus dt-keepall, A100): "
      f"{ci_text(P6['sigma0_minus_keep_all'], True)}")
display(Image(filename=str(FIGURES_DIR / "F5_noise_t4.png"), width=720))
A100V, T4V = VARIANT_TABLES.get("A100"), VARIANT_TABLES.get("T4")
NOISE_RUNS = ["dt-nonoise", "dt-sigma0.005", DT, "dt-sigma0.02"]  # noise std 0, 0.005, 0.01, 0.02


def cell_value(table: pd.DataFrame, run: str, column: str) -> str:
    """The first word of a cell of a variant table (the value without its interval or note)."""
    return table.loc[run, column].split()[0]


FINAL = {run: cell_value(A100V, run, "final % mean [range]") for run in A100V.index}
holds("8: A100 final sparsity 0.152, 4.188, 0.964, 0.397% for noise std 0, 0.005, 0.01, 0.02, each mean in its "
      "noise-driven range", lambda: [FINAL[run] for run in NOISE_RUNS] == ["0.152", "4.188", "0.964", "0.397"]
      and all(plan.in_range(float(FINAL[run]), plan.predicted_sparsity(run)["noise-driven"])
              for run in NOISE_RUNS if run != DT))
holds("8: accuracy highest at 0.01: 0.93 [-0.38, 2.25] above 0.005 on the A100, an interval including 0 (T4: 1.44 "
      "[0.16, 2.72]); 4.40 and 4.95 above no noise and 0.02", lambda: (
          max(NOISE_RUNS, key=lambda run: float(cell_value(A100V, run, "accuracy [95% CI]"))) == DT
          and A100V.loc["dt-sigma0.005", "minus dt-n0d0 [95% CI]"] == "-0.93 [-2.25, +0.38]"
          and T4V.loc["dt-sigma0.005-t4", "minus dt-n0d0-t4 [95% CI]"] == "-1.44 [-2.72, -0.16]"
          and [cell_value(A100V, run, "minus dt-n0d0 [95% CI]") for run in ("dt-nonoise", "dt-sigma0.02")]
          == ["-4.40", "-4.95"]))
holds("8: random positions end at 0.151%; the keep-all start goes from 0.000% to 0.103% and scores +0.06 [-0.34, "
      "+0.48] below the Wanda start", lambda: (
          FINAL["dt-randpos"] == "0.151"
          and [cell_value(A100V, "dt-keepall", column) for column in ("start %", "final % mean [range]")]
          == ["0.000", "0.103"] and ci_text(P6["sigma0_minus_keep_all"], True) == "+0.06 [-0.34, +0.48]"))
holds("8: sharpness 1000 ends at 0.496%, outside P5's noise-driven 0.138-0.230%, Jaccard 0.285 with dt-n0d0, "
      "-3.69 [-4.82, -2.61]", lambda: (
          FINAL["dt-sharp1000"] == "0.496"
          and [f"{v:.3f}" for v in plan.predicted_sparsity("dt-sharp1000")["noise-driven"]] == ["0.138", "0.230"]
          and not plan.in_range(0.496, plan.predicted_sparsity("dt-sharp1000")["noise-driven"])
          and cell_value(A100V, "dt-sharp1000", "J vs dt-n0d0 outside Wanda") == "0.2850"
          and A100V.loc["dt-sharp1000", "minus dt-n0d0 [95% CI]"] == "-3.69 [-4.82, -2.61]"))
holds("8: the T4 copies within 0.003 points of sparsity and 0.4 points of accuracy of their A100 runs", lambda: all(
    round(abs(float(cell_value(T4V, run + "-t4", column)) - float(cell_value(A100V, run, column))), 3) <= limit
    for run in NOISE_RUNS for column, limit in (("final % mean [range]", 0.003), ("accuracy [95% CI]", 0.4))))
''')

md(r'''
**Reading.** The noise scale sets the final sparsity, and not monotonically: without noise the masks end at 0.152%
deleted, with noise std 0.005 at 4.188%, with the paper's 0.01 at 0.964% and with 0.02 at 0.397%; each mean lies in
its pre-registered noise-driven range (at most 0.2%, at least 2% and 0.3-0.4%, the last at its edge; the verdicts are
in section 11). Accuracy peaks at the paper's 0.01: 0.93 points [-0.38, 2.25] above std 0.005 on the A100, an
interval that includes 0 (T4: 1.44 [0.16, 2.72]), and 4.40 and 4.95 points above no noise and std 0.02. Without
noise, random initial positions end at 0.151% and score as the Wanda set (P6, above), and a start with nothing
deleted ends at 0.103% and scores as both (+0.06 [-0.34, +0.48] for the Wanda start). With the sharpness at 1000 from
the start, P5 expected the mask to stay near its start (0.138-0.230%) if the noise drove the deletions; it ends at
0.496%, outside that range, with a Jaccard overlap of 0.285 with dt-n0d0 (same draw) and 3.69 points [2.61, 4.82]
less accuracy. The T4 copies agree with their A100 runs to within 0.003 points of sparsity and 0.4 points of
accuracy.

**Every run on the 92 repeated questions** (exploratory). The correct answers on the test questions that repeat a
training question with the same answer (section 6d), for every run with records of all 14 categories (A100, then T4),
split into health / law; under the option-only scoring where the run has those records; and each DT run's mean final
sparsity (from `figures/data`; `analysis.review.repeats_by_run`).
''')

code(r'''
RB = review.repeats_by_run(n, n_without.exclude, SAVED["dt_runs"])
RB_BLOCKS = blocks_of(review.repeats_by_run_lines(RB))
display(table_with(RB_BLOCKS, "record source").set_index("record source"))
print(text_starting(RB_BLOCKS, "Not counted"))


def recalled(*sources: str, scoring: str = "plain") -> list[int]:
    """Correct answers on the repeats (``RB``) of each source."""
    return [RB["sources"][source][scoring]["correct"] for source in sources]


holds("8: the table equals the committed one (figures/data/report_numbers.json, review)",
      lambda: RB == SAVED["review"]["repeats_by_run"])
holds("8: the base model 10 of 92, the released masks and dt-n0d0 82, FFT 91; DT seed runs 80-84, FFT seeds 90-91; "
      "shuffled DT 60, shuffled FFT 75", lambda: (
          recalled(BASE, AUTHORS, DT, FFT, "dt-shufq", "fft-shufq") == [10, 82, 82, 91, 60, 75]
          and (min(recalled(*rn.DT_SEEDS, review.DT_REPEAT)), max(recalled(*rn.DT_SEEDS, review.DT_REPEAT))) == (80, 84)
          and (min(recalled(*rn.FFT_SEEDS)), max(recalled(*rn.FFT_SEEDS))) == (90, 91)))
NOISE_ORDER = ["dt-nonoise", "dt-sigma0.02", DT, "dt-sigma0.005"]  # noise std 0, 0.02, 0.01, 0.005
holds("8: 27, 39, 82 and 91 at noise std 0, 0.02, 0.01 and 0.005 (mean sparsity 0.152, 0.397, 0.964, 4.188%); random "
      "positions 27, keep-all 28, sharpness 1000 48", lambda: (
          recalled(*NOISE_ORDER, "dt-randpos", "dt-keepall", "dt-sharp1000") == [27, 39, 82, 91, 27, 28, 48]
          and [f"{RB['sources'][run]['final_sparsity_mean']:.3f}" for run in NOISE_ORDER]
          == ["0.152", "0.397", "0.964", "4.188"]))
holds("8: the core 11, random positions 9, a random half 55, the tails 82; dt-n0d0 at steps 100-300 41, 69, 79",
      lambda: recalled(*(f"e-authors-parts:authors/{part}" for part in ("core_only", "random_count", "half",
                                                                         "tail_only"))) == [11, 9, 55, 82]
      and recalled(*(f"e-dt-steps:step{step}" for step in (100, 200, 300))) == [41, 69, 79])
holds("8: option-only, the shuffled runs 43 and 66, dt-n0d0 17, FFT 30, the base model 4",
      lambda: recalled("dt-shufq", "fft-shufq", DT, FFT, BASE, scoring="option_only") == [43, 66, 17, 30, 4])
''')

md(r'''
**Reading.** The base model answers 10 of the 92 repeated questions, the released masks and dt-n0d0 82 (the other DT
seed runs 80-84), FFT 91 (its seeds 90-91). Masks with more deletions recall more of them: 27, 39, 82 and 91 at noise
std 0, 0.02, 0.01 and 0.005 (mean sparsity 0.152, 0.397, 0.964 and 4.188%); random initial positions 27, the keep-all
start 28 and the sharpness at 1000 from the start 48. Within dt-n0d0's training the count grows with the steps (41, 69
and 79 at steps 100, 200 and 300, 82 at the end). Of the released masks' parts, the tails keep all 82 and a random half
55, while the core (11) and random positions (9) answer about as many as the base model (10). Question-shuffled
training answers 60 (DT) and 75 (FFT), and 43 and 66 without the question (option-only; dt-n0d0 17, FFT 30): much of
this recall is of answer texts, not of their questions.
''')

# ------------------------------------------------------------------------------------------------------- compute

md(r'''
## 9. Compute

From each run's `run.json`: GPU hours are the training and evaluation time measured per category (model loading
excluded); the wall time is the whole job. A100 and T4 hours are never added together. Peak memory is PyTorch's peak
allocation in GiB (2^30 bytes). DT trains one mask logit per `gate_proj` weight; FFT trains every weight of the model.
''')

code(r'''
COMPUTE = rn.compute_section()
tp = COMPUTE["trainable_parameters"]
rows = []
for run, r in COMPUTE["runs"].items():
    seconds = run_info(run).get("seconds")
    rows.append([run, r["kind"], r.get("method") or "-", r.get("gpu") or r["hardware"],
                 "-" if seconds is None else rn.fmt(seconds / 3600), rn.fmt(r["gpu_hours"]),
                 rn.fmt(r.get("train_minutes_per_task"), 1),
                 rn.fmt(r.get("peak_memory_train_gb", r.get("peak_memory_gb")), 1),
                 rn.fmt(r.get("peak_memory_eval_gb"), 1)])
display(frame(rows, ["run", "kind", "method", "GPU", "wall time (h)", "GPU hours (train + eval)",
                     "train min / category", "peak GiB (train, or eval run)", "peak GiB (eval)"]))
for method, per_gpu in COMPUTE["by_method"].items():
    for gpu, m in per_gpu.items():
        print(f"{method.upper()} on {gpu}: {m['runs']} run{'' if m['runs'] == 1 else 's'}, "
              f"{rn.fmt(m['gpu_hours'])} GPU hours, {rn.fmt(m['train_minutes_per_task_mean'], 1)} min of training "
              f"per category, peak {rn.fmt(m['peak_memory_train_gb'], 1)} GiB training, "
              f"{rn.fmt(m['peak_memory_eval_gb'], 1)} GiB evaluation")
wall = {}
for r in STATUS:
    seconds = run_info(r["run"]).get("seconds") if r["present"] else None
    if seconds is not None:
        wall.setdefault(r["hardware"], []).append(seconds)
for gpu in rn.GPUS:
    print(f"total on {gpu}: {rn.fmt(COMPUTE['total_gpu_hours'][gpu])} GPU hours (train + eval); wall time "
          f"{sum(wall.get(gpu, [])) / 3600:.2f} h over {len(wall.get(gpu, []))} jobs, smoke tests included")
print(f"trainable parameters: DT {tp['dt_mask_logits']:,} mask logits ({rn.fmt(100 * tp['dt_share_of_fft'], 1)}% of "
      f"the model); FFT {tp['fft']:,} ({tp['fft_counted_from']})")
''')

# ------------------------------------------------------------------------------------------------------ failures

md(r'''
## 10. Failure cases

Questions each trained arm fixes (the base model wrong, the arm right) or breaks (the reverse), from the records;
"with a longest option" counts fixes where the arm picked a longest option. Then a few questions from
`figures/data/failures_*.csv`.
''')

code(r'''
FAIL = rn.failure_section(n)
COUNTS = ("fixed", "broken", "fixed_by_choosing_a_longest_option", "both_wrong_run_longest")
rows = [[NAMES[source], *(["missing"] * 4 if "missing" in v else [v[key] for key in COUNTS])]
        for source, v in FAIL.items()]
display(frame(rows, ["arm", "fixed", "broken", "fixed with a longest option", "both wrong, the arm chose a longest"]))
per_task = {}
for source, name, _ in TRAINED:
    cases = records.failure_cases(n.choices(BASE), n.choices(source))
    for kind in ("fixed", "broken"):
        per_task[(name, kind)] = cases[cases["case"] == kind].groupby("task").size()
per_task = pd.DataFrame(per_task).reindex(paths.TASKS).fillna(0).astype(int)
per_task.insert(0, ("", "test questions"), N_QUESTIONS.reindex(paths.TASKS))
per_task.index.name = "category"
display(per_task)
''')

code(r'''
CSV = {source: FIGURE_DATA_DIR / f"failures_{source.replace(':', '_')}.csv" for source, _, _ in TRAINED}
CASES = {source: pd.read_csv(path) for source, path in CSV.items() if path.is_file()}
REPEAT_KEYS = records.exclude_keys("repeats")


def short(text, width: int = 150) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def is_repeat(task: str, test_idx: int) -> bool:
    return (paths.task_index(task), int(test_idx)) in REPEAT_KEYS


dt_cases = CASES.get(DT)
if dt_cases is not None:
    print(f"examples from {show_path(CSV[DT])}: the first in each of three categories (questions up to 150 "
          "characters, not repeats; the fixed ones with an answer shorter than the longest option):")
    picks = []
    for kind, extra in (("fixed", dt_cases["answer_vs_longest"] == "shorter"), ("broken", True)):
        chosen = dt_cases[(dt_cases["case"] == kind) & extra & (dt_cases["question"].str.len() <= 150)]
        chosen = chosen[[not is_repeat(t, i) for t, i in zip(chosen["task"], chosen["test_idx"])]]
        picks.append(chosen.drop_duplicates("task").head(3))
    examples = pd.concat(picks)
    display(frame([[row.case, row.task, short(row.question), short(row.answer, 60), short(row.base_pick, 60),
                    short(row.run_pick, 60), row.answer_vs_longest.replace("_", " ")]
                   for row in examples.itertuples()],
                  ["case", "category", "question", "answer", "base model's pick", "our DT's pick",
                   "answer vs the longest option"]))
print("the report's example (section 'Failure cases': the 7-hp motor) and a single-fact health question:")
rows = []
for pattern in ("7-hp motor", "inhibit herpes"):
    found = {source: df[df["question"].str.contains(pattern, regex=False)] for source, df in CASES.items()}
    first = next((df.iloc[0] for df in found.values() if len(df)), None)
    if first is None:
        continue
    rows.append([first["task"], short(first["question"]), first["answer"], first["base_pick"],
                 *(found[source].iloc[0]["run_pick"] if len(found.get(source, [])) else "(as the base model)"
                   for source, _, _ in TRAINED),
                 rn.fmt(is_repeat(first["task"], first["test_idx"]))])
display(frame(rows, ["category", "question", "answer", "base model", *(label for _, label, _ in TRAINED),
                     "repeated question"]))
''')

# ------------------------------------------------------------------------------------------------------ verdicts

md(r'''
## 11. The pre-registered predictions: verdicts

`analysis.report_numbers.verdicts` on the numbers computed above (P1-P4, P6, P7 live; P5, which needs the masks, from
`figures/data/report_numbers.json`). The basis column says what a threshold rests on; 'not run' marks the two rows
whose input is a Kaggle T4 copy that was never pulled (`dt-sharp1000-t4`, `dt-randpos-t4`): the A100 row above each
answers the same question. The last two columns repeat the row without the 92 repeated questions.
''')

code(r'''
PRED = {"P1": rn.p1(n), "P2": P2, "P3": P3, "P4": P4, "P5": SAVED["predictions"]["P5"], "P6": P6, "P7": P7}
without = {(row["prediction"], row["claim"]): row for row in rn.verdicts(REP["without"], paper=False)}
rows = []
for row in rn.verdicts(PRED):
    other = without.get((row["prediction"], row["claim"]))
    rows.append([row["prediction"], row["claim"], row["threshold"], row["basis"], rn.value_text(row["value"]),
                 row["verdict"] + (f"; {row['note']}" if row["note"] else ""),
                 "-" if other is None else rn.value_text(other["value"]), "-" if other is None else other["verdict"]])
VERDICTS = pd.DataFrame(rows, columns=["", "prediction", "threshold", "basis", "value", "verdict",
                                       "value without repeats", "verdict without repeats"])
display(VERDICTS.set_index(""))


def verdict_rows(prediction: str, claim: str = "") -> pd.DataFrame:
    """The rows of one prediction whose claim contains ``claim``."""
    return VERDICTS[(VERDICTS[""] == prediction) & VERDICTS["prediction"].str.contains(claim, regex=False)]


def first_words(column: pd.Series) -> list[str]:
    """Each verdict without its note."""
    return [text.split(";")[0] for text in column]


def values(rows: pd.DataFrame) -> list[float]:
    """The point values of the rows (the value column's first number)."""
    return [float(text.split()[0]) for text in rows["value"]]


holds("11: P1 fails for the released masks (19.46) and holds for our DT on both GPUs (19.15, 19.32)", lambda: (
    first_words(verdict_rows("P1")["verdict"]) == ["fails", "holds", "holds"]
    and [text.split()[0] for text in verdict_rows("P1")["value"]] == ["19.46", "19.15", "19.32"]))
holds("11: P2 and P3 fail in every row with a threshold, with and without the repeats; BOS's share 0.11-0.12, the "
      "shuffled shares 0.37 and 0.49, the shorter-subset ratios 1.15-1.41, the PMI gains +5.44 to +5.83", lambda: (
          all(set(first_words(verdict_rows(p)[column])) <= {"fails", "reported"} for p in ("P2", "P3")
              for column in ("verdict", "verdict without repeats"))
          and [f"{f(values(verdict_rows('P2'))):.2f}" for f in (min, max)] == ["0.11", "0.12"]
          and values(verdict_rows("P3", "shufq")) == [0.37, 0.49]
          and [f"{f(values(verdict_rows('P3', 'strictly-shorter'))):.2f}" for f in (min, max)] == ["1.15", "1.41"]
          and [f"{f(values(verdict_rows('P3', 'summed PMI'))):.2f}" for f in (min, max)] == ["5.44", "5.83"]))
holds("11: P4 subject-specific, also without the repeats", lambda: (
    list(verdict_rows("P4")["verdict"]) == ["subject-specific"]
    and list(verdict_rows("P4")["verdict without repeats"]) == ["subject-specific"]))
holds("11: P5's sparsity: no noise, 0.005 and 0.02 in the noise-driven ranges on both GPUs, dt-n0d0 in the released "
      "masks' range, dt-sharp1000 in no predicted range", lambda: (
          list(verdict_rows("P5", "final sparsity")["verdict"]) == [
              "in: released masks' range", *["in: noise-driven"] * 3, "in no predicted range",
              "in: released masks' range", *["in: noise-driven"] * 3, "not run (dt-sharp1000-t4)"]))
holds("11: P6 holds (+0.28); P7 fails in both rows (-0.07, +2.10)", lambda: (
    first_words(verdict_rows("P6")["verdict"]) == ["holds", "reported", "not run (dt-randpos-t4)"]
    and first_words(verdict_rows("P7")["verdict"]) == ["fails", "fails"]
    and [text.split()[0] for text in verdict_rows("P7")["value"]] == ["-0.07", "+2.10"]))
holds("11: 'not run' only in the rows of dt-sharp1000-t4 and dt-randpos-t4", lambda: sorted(
    text for text in VERDICTS["verdict"] if "not run" in text)
      == ["not run (dt-randpos-t4)", "not run (dt-sharp1000-t4)"])
''')

md(r'''
**Reading.** P1 holds for our DT run on both GPUs (19.15 on the A100, 19.32 on the T4) and fails for the released
masks (19.46: 0.84 above the paper's 18.62, against a bar of 0.5). P2 and every P3 test fail, with and without the
repeated questions: the gain is not format repair (BOS's share 0.11-0.12), not mainly question-independent (shuffled
shares 0.37 and 0.49), not a length shortcut (shorter-subset ratios 1.15-1.41), and it survives PMI scoring (+5.44 to
+5.83). P4 reads subject-specific, also without the repeats. P5's sparsity means lie in the noise-driven ranges for no
noise, std 0.005 and std 0.02 on both GPUs, dt-n0d0's in the released masks' range, and dt-sharp1000's in no
predicted range; its overlap cells fit neither pure reading (section 8). P6 holds (the core: +0.28). P7 fails: there
is no gap at the paper's learning rate (-0.07), and FFT at 1e-5 opens one (+2.10) instead of closing it.
''')

# ------------------------------------------------------------------------------------------------------- summary

md(r'''
## 12. Summary
''')

code(r'''
print(f"Headline results: MMLU-Pro, 14 categories, the {len(QUESTIONS):,} test questions of the authors' split; "
      "mean of the per-category accuracies (%), 95% paired-bootstrap intervals "
      f"({N_BOOT:,} resamples, seed {SEED}), A100 runs.")
print(f"- chance (uniform guess): {ci_text(ACC['rules']['chance_authors'])}")
print(f"- longest-option rule (no model): {ci_text(ACC['rules']['longest_char'])}")
for source in (BASE, AUTHORS, DT, FFT):
    entry = RUNS_ACC.get(source)
    if entry is None:
        print(f"- {NAMES[source]}: not pulled")
        continue
    gain = f"; gain over the base model {ci_text(entry['gain'], True)}" if "gain" in entry else ""
    print(f"- {NAMES[source]}: {ci_text(entry['accuracy'])}{gain} (paper {rn.fmt(PAPER[source])})")
print(f"- our DT minus FFT: {ci_text(DT_FFT, True)} points (paper +{plan.PAPER_DT_FFT_GAP}); "
      f"P7 (DT beats FFT): {VERDICTS.loc[VERDICTS[''] == 'P7', 'verdict'].iloc[0]}")
print(f"- our DT minus the released masks: {ci_text(DT_RELEASED, True)} points")
print(f"- without the {N_REPEATS} repeated questions: gains " + ", ".join(
    f"{name} {ci_text(W['P3'][label]['overall'], True)}" for label, name, _ in ARMS3)
      + f"; our DT minus FFT {ci_text(W['P7']['dt_minus_fft_lr3e-6'], True)}")
print("- BOS's share of the gain (format repair, pre-registered bar 0.50): " + ", ".join(
    f"{name} {ci_text(P2[f'bos_share_of_{label}_gain'])}" for label, name, _ in ARMS3))
print("- gain under summed PMI (the question's contribution): " + ", ".join(
    f"{name} {ci_text(P3[label]['gain_pmi'], True)}" for label, name, _ in ARMS3))
print(f"- seeds: DT {DTS['spread']['min']:.2f}-{DTS['spread']['max']:.2f} over its four seed settings (sd "
      f"{DTS['spread']['sd']:.2f}), FFT {FFTS['spread']['min']:.2f}-{FFTS['spread']['max']:.2f} over three data seeds "
      f"(sd {FFTS['spread']['sd']:.2f}); DT minus FFT, mean over the data seeds "
      f"{ci_text(BY_DATA_SEED['all']['mean'], True)}")
print(f"- FFT at lr 1e-5: {ci_text(P7['fft_lr1e-5'])}, {ci_text(P7['fft_lr1e-5_minus_lr3e-6'], True)} from lr 3e-6")
print("- question-shuffled training, share of the gain (P3's bar 2/3): " + ", ".join(
    f"{name} {ci_text(P3[f'shufq_share_of_{label}_gain'])}" for label, name in (("dt", "DT"), ("fft", "FFT"))))
print(f"- own category's mask minus the other 13 (P4): {ci_text(P4['diagonal_minus_off_diagonal'], True)}; the other "
      f"masks over the base model {ci_text(OM['all']['others_minus_base'], True)}")
print(f"- the released masks cut to their core (P6's bar: 1 point): {ci_text(P6['core_only_minus_base'], True)} over "
      "the base model")
print(f"- trainable parameters: DT {tp['dt_mask_logits']:,} mask logits, {rn.fmt(100 * tp['dt_share_of_fft'], 1)}% "
      f"of FFT's {tp['fft']:,} weights")
print("- compute: " + "; ".join(f"{rn.fmt(hours)} {gpu} GPU hours"
                                for gpu, hours in COMPUTE["total_gpu_hours"].items()))
print(f"\nnotebook run time: {(time.time() - START) / 60:.1f} min")
if STALE and N_BOOT == stats.N_BOOT:  # a Markdown reading no longer matches its numbers: update it
    raise AssertionError("readings to update in scripts/make_notebook.py:\n- " + "\n- ".join(STALE))
if STALE:  # the readings quote intervals from 10,000 resamples
    print(f"N_BOOT is {N_BOOT:,}, not {stats.N_BOOT:,}: {len(STALE)} checks of the readings differ (not an error)")
else:
    print("every number quoted in the readings matches the outputs above")
''')


# ---------------------------------------------------------------------------------------------------- the script

def build() -> nbformat.NotebookNode:
    """Return the notebook (not executed), with stable cell ids."""
    cells = []
    for index, (kind, source) in enumerate(CELLS):
        cell = new_markdown_cell(source) if kind == "markdown" else new_code_cell(source)
        cell["id"] = f"cell-{index:02d}"
        cells.append(cell)
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
        "language_info": {"name": "python"}})


def shown(path: Path) -> str:
    """``path`` relative to the repository root when it lies inside it."""
    return str(path.relative_to(REPO)) if REPO in path.parents else str(path)


def kernel_note(kernel: str) -> str | None:
    """A note when the kernel ``kernel`` would not run this interpreter (another interpreter's kernelspec)."""
    try:
        from jupyter_client.kernelspec import KernelSpecManager
        argv = KernelSpecManager().get_kernel_spec(kernel).argv
    except Exception as error:  # noqa: BLE001 - only a note; nbclient reports a missing kernel itself
        return f"note: could not read the {kernel} kernelspec ({error})"
    major, minor = sys.version_info[:2]
    if not argv or argv[0] in ("python", f"python{major}", f"python{major}.{minor}"):  # jupyter_client: sys.executable
        return None
    if Path(argv[0]).resolve() == Path(sys.executable).resolve():
        return None
    return (f"note: the {kernel} kernel runs another interpreter than this one ({Path(argv[0]).name}); if the "
            f"setup cell fails to import, install the requirements there or pass --kernel")


def execute(path: Path, timeout: int, kernel: str) -> bool:
    """Run the notebook at ``path`` in place (working directory: notebooks/); False if a cell failed."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

    note = kernel_note(kernel)
    if note:
        print(note, file=sys.stderr)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=timeout, kernel_name=kernel, record_timing=False,
                            resources={"metadata": {"path": str(DEFAULT_OUT.parent)}})
    try:
        client.execute()
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as error:
        nbformat.write(notebook, path)
        print(f"a cell failed; the partly executed notebook is in {shown(path)}:\n{error}", file=sys.stderr)
        return False
    nbformat.write(notebook, path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Default: notebooks/results.ipynb")
    parser.add_argument("--execute", action="store_true", help="Run the notebook in place after writing it")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per cell (default 1800)")
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel name (default python3)")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    notebook = build()
    nbformat.validate(notebook)
    nbformat.write(notebook, out)
    print(f"wrote {shown(out)} ({len(notebook.cells)} cells)")
    if not args.execute:
        return 0
    ok = execute(out, args.timeout, args.kernel)
    size_mb = out.stat().st_size / 1e6
    print(f"{'executed' if ok else 'FAILED'}: {shown(out)} ({size_mb:.2f} MB)")
    if size_mb > SIZE_WARNING_MB:
        print(f"warning: the notebook is larger than {SIZE_WARNING_MB} MB", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
