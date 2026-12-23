"""Build and run notebooks/results.ipynb: the tables and figures of the report, from the saved results.
  python src/make_notebook.py"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Results: Deletion Tuning on Llama-3.2-1B-Instruct and MMLU-Pro\n\nThis notebook rebuilds the report's tables and figures from the saved per-question answers in `results/runs`. It needs no GPU and no model. Run it from the repo root or from `notebooks/`."),
    code("import json, os, sys\nfrom pathlib import Path\nif Path.cwd().name == 'notebooks':\n    os.chdir('..')\nsys.path.insert(0, 'src')\nfrom IPython.display import Image, display\nimport analyze"),
    md("## Check: do the saved scores match the saved answers?\nFor every question, the pick is recomputed from the option losses and graded again."),
    code("%run checks/rebuild_scores.py results/runs"),
    md("## All numbers of the report\n`clean` = without the 96 test questions that also sit in the training part. SE = standard error over test questions."),
    code("analyze.main()"),
    md("## One question, as an example\nThe options are scored by their mean token loss. The lowest loss is the model's pick."),
    code("base, dt = analyze.load('base')['biology'], analyze.load('wanda_s0')['biology']\nshown = next((b, d) for b, d in zip(base, dt) if d['correct'] and not b['correct'])\nfor name, q in zip(('base model', 'Deletion Tuning'), shown):\n    print(name)\n    for loss, option in sorted(zip(q['losses'], q['options']))[:4]:\n        print(f'  {loss:6.2f}', 'RIGHT' if option == q['answer'] else '     ', option[:90])"),
    md("## Figures"),
    code("%run src/make_figures.py\nfor f in sorted(Path('figures').glob('*.png')):\n    print(f.name)\n    display(Image(str(f), width=640))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
Path("notebooks").mkdir(exist_ok=True)
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbf.write(nb, "notebooks/results.ipynb")
print("notebooks/results.ipynb written and executed")
