"""CPU analyses of the Deletion Tuning study: answer-length shortcuts, evaluation records, mask forensics, figures.

Everything here runs on a CPU from files: the MMLU-Pro parquet, the authors' released masks, and the results pulled
from the cluster (``scripts/pull_results.sh``) into ``$DL3_RESULTS/runs/<run>/`` (default ``~/dl3_results``), laid
out as in docs/DESIGN.md sections 4, 7 and 9. What each analysis computes, its inputs, and the pre-registered
prediction (docs/plan.md, P1-P7) it tests are listed in docs/analysis.md. The outputs name folders under the results
and data roots as ``$DL3_RESULTS/...`` and ``$DL3_DATA/...`` (``portable_path``), not as one machine's paths.

Modules:

- ``questions``      the authors' train/test split rebuilt from the parquet, per-option tables (text, lengths), and
                     the test questions that repeat a training question (``repeated_test_keys``)
- ``stats``          Spearman correlation, permutation test, question-level bootstrap within categories
- ``shortcut``       answer-length rules (longest / shortest option, chance) per category  (python -m analysis.shortcut)
- ``results``        where the pulled runs live and how to read them
- ``records``        accuracies from a run's evaluation records: PMI, option-only (and the exploratory scorings),
                     subsets, bootstrap, transfer, failure cases; ``--exclude repeats``   (python -m analysis.records)
- ``forensics``      mask statistics on bit-packed masks: sparsity, per-neuron counts, k-histogram, overlaps, noise
                     tests                                                                (python -m analysis.forensics)
- ``figures``        figures F1-F6 and F6b (the report prints F2, F3's strip, F4, F6b)      (python -m analysis.figures)
- ``report_numbers`` every number the report quotes, in one JSON and one Markdown table
                                                                                     (python -m analysis.report_numbers)
- ``review``         the numbers added in review of the report (seed spreads, BOS, repeats, scorings, masks), the
                     ``review`` section of report_numbers' JSON and Markdown (run through report_numbers)

The package imports ``dmask`` (``src/``) and the authors' vendored code; when they are not on ``sys.path`` already
(PYTHONPATH=src:third_party/deleting_weights/src), importing ``analysis`` adds them.
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _source in (REPO / "third_party" / "deleting_weights" / "src", REPO / "src"):
    if str(_source) not in sys.path:
        sys.path.insert(0, str(_source))

FIGURES_DIR = REPO / "figures"
FIGURE_DATA_DIR = FIGURES_DIR / "data"
RESULTS_ENV = "DL3_RESULTS"
DEFAULT_RESULTS = "~/dl3_results"


def results_root() -> Path:
    """Return the root of the pulled results: ``$DL3_RESULTS``, else ``~/dl3_results``."""
    return Path(os.path.expanduser(os.environ.get(RESULTS_ENV, DEFAULT_RESULTS)))


def runs_root() -> Path:
    """Return the folder holding one sub-folder per pulled run (``<results root>/runs``)."""
    return results_root() / "runs"


def _variable_roots() -> dict[str, Path]:
    """Return the folders that outputs name by variable: ``$DL3_RESULTS`` and ``$DL3_DATA`` (dmask's data folder,
    default ``~/dl3_data``)."""
    from dmask.paths import DATA_ENV, data_dir  # here, not at the top: it needs the sys.path setup above

    return {f"${RESULTS_ENV}": results_root(), f"${DATA_ENV}": Path(data_dir())}


def portable_path(path: str | Path) -> str:
    """Return ``path`` as the outputs record it: ``$DL3_RESULTS/...`` under the results root, ``$DL3_DATA/...`` under
    the data folder (the deeper of the two if they nest), any other path unchanged. The path is compared as given,
    then with symbolic links resolved."""
    roots = _variable_roots()
    for form in (os.path.abspath, os.path.realpath):
        target = Path(form(path))
        bases = {name: Path(form(root)) for name, root in roots.items()}
        under = [name for name, base in bases.items() if target.is_relative_to(base)]
        if under:
            name = max(under, key=lambda key: len(bases[key].parts))
            return "/".join([name, *target.relative_to(bases[name]).parts])
    return str(path)


def local_path(text: str) -> str:
    """Undo ``portable_path``: ``$DL3_RESULTS/...`` and ``$DL3_DATA/...`` become paths under the current folders;
    any other text is returned unchanged."""
    head, _, tail = text.partition("/")
    roots = _variable_roots()
    return str(roots[head] / tail) if head in roots else text
