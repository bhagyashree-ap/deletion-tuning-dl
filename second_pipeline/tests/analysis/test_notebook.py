"""scripts/make_notebook.py builds a valid results notebook (nbformat), without executing it; the committed notebook
is the generator's, fully executed with the report's 10,000 resamples, and agrees with figures/data."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "results.ipynb"
REPORT_NUMBERS = REPO / "figures" / "data" / "report_numbers.md"
ABSOLUTE = ("/home/", "/root/", "/tmp/", "/scratch/", "/Users/", "C:\\")  # container or personal paths
INTERVAL = re.compile(r"[+-]?\d+\.\d+ \[[+-]?\d+\.\d+, [+-]?\d+\.\d+\]")  # "19.15 [17.65, 20.66]"


def stream_text(cell) -> str:
    """The printed (stream) output of a code cell."""
    return "".join(output.get("text", "") for output in cell.get("outputs", []) if output.output_type == "stream")


def committed_notebook():
    """The committed notebook (skips if it was not generated yet)."""
    if not NOTEBOOK.is_file():
        pytest.skip("notebooks/results.ipynb not generated yet")
    return nbformat.read(NOTEBOOK, as_version=4)


def load_generator():
    """Import scripts/make_notebook.py as a module."""
    spec = importlib.util.spec_from_file_location("make_notebook", REPO / "scripts" / "make_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builds_a_valid_notebook(tmp_path):
    generator = load_generator()
    notebook = generator.build()
    nbformat.validate(notebook)
    assert notebook.cells[0].cell_type == "markdown"
    assert notebook.metadata.kernelspec.name == "python3"
    ids = [cell.id for cell in notebook.cells]
    assert len(ids) == len(set(ids))
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")  # plain Python, no IPython magics
            assert not cell.outputs and cell.execution_count is None
    assert generator.main(["--out", str(tmp_path / "results.ipynb")]) == 0  # writes without executing
    written = nbformat.read(tmp_path / "results.ipynb", as_version=4)
    nbformat.validate(written)
    assert [cell.source for cell in written.cells] == [cell.source for cell in notebook.cells]


def test_every_reading_follows_the_outputs_it_reads():
    cells = load_generator().build().cells
    readings = [i for i, cell in enumerate(cells) if cell.cell_type == "markdown"
                and cell.source.startswith("**Reading.**")]
    assert len(readings) >= 10
    for i in readings:
        assert cells[i - 1].cell_type == "code", f"the reading in {cells[i].id} does not follow a code cell"
        start = i - 1
        while start > 0 and cells[start - 1].cell_type == "code":
            start -= 1
        assert any("holds(" in cell.source for cell in cells[start:i]), \
            f"the code cells before the reading in {cells[i].id} do not check it (holds)"


def test_committed_notebook_is_executed_with_the_reports_settings():
    committed = committed_notebook()
    code = [cell for cell in committed.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code), "not fully executed: --execute"
    setup = stream_text(code[0])
    assert "bootstrap: 10,000 resamples per interval, seed 0\n" in setup, "executed with N_BOOT set"
    assert "every number quoted in the readings matches the outputs above" in stream_text(code[-1])


def test_committed_notebook_headline_numbers_are_in_report_numbers():
    committed = committed_notebook()
    if not REPORT_NUMBERS.is_file():
        pytest.skip("figures/data/report_numbers.md missing")
    report = REPORT_NUMBERS.read_text().replace("\u2212", "-")
    summary = stream_text([cell for cell in committed.cells if cell.cell_type == "code"][-1])
    intervals = INTERVAL.findall(summary)
    assert len(intervals) >= 15
    missing = [value for value in intervals if value not in report]
    assert not missing, f"in the notebook's summary but not in report_numbers.md (rerun one of them): {missing}"


def test_committed_notebook_matches_the_generator():
    committed = committed_notebook()
    nbformat.validate(committed)
    built = load_generator().build()
    assert [(c.cell_type, c.source) for c in committed.cells] == [(c.cell_type, c.source) for c in built.cells], \
        "rerun: python scripts/make_notebook.py --execute"
    texts = []  # every text output (PNG data is left out)
    for cell in committed.cells:
        for output in cell.get("outputs", []):
            texts.append(output.get("text", ""))
            texts += [str(value) for key, value in output.get("data", {}).items() if not key.startswith("image/")]
            texts += output.get("traceback", [])
            assert output.output_type != "error", "a cell failed"
    text = json.dumps(texts)
    for prefix in ABSOLUTE:
        assert prefix not in text, f"an absolute path ({prefix}...) in the notebook's outputs"
