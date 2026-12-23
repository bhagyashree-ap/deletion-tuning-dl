"""Figure 1 of the report: the experiment design. Same drawing as in Deletion_Tuning_Final.ipynb (cell 34), with the labels of the final runs.
  python src/make_design_figure.py   -> figures/fig_design.pdf and .png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["pdf.fonttype"] = 42
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.set_xlim(0, 13); ax.set_ylim(0.1, 5.5); ax.axis("off")


def box(x, y, w, h, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.3, edgecolor="black", facecolor="white"))
    ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", weight="bold", fontsize=13)
    ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=11.5)


box(.2, 2.15, 2.3, 1.55, "Base model", "Llama 3.2 1B\nMMLU-Pro,\n14 categories")
box(3.2, 4.0, 2.6, 1.3, "Initialization", "Wanda /\nrandom")
box(3.2, 2.15, 2.6, 1.3, "Ablations", "Initial fraction /\ntraining duration")
box(3.2, .3, 2.6, 1.3, "Reference", "Full fine-tuning,\nsame step counts")
box(6.6, 2.15, 2.4, 1.55, "Evaluation", "Same questions,\noption-loss\naccuracy")
box(9.8, 3.55, 3.0, 1.35, "Performance", "Seed-paired gaps,\nduplicates removed")
box(9.8, .9, 3.0, 1.35, "Mask structure", "Controls, overlap,\ntransfer")
for a, b in [((2.6, 2.95), (3.1, 4.6)), ((2.6, 2.95), (3.1, 2.8)), ((2.6, 2.95), (3.1, .95)), ((5.9, 4.6), (6.5, 3.3)), ((5.9, 2.8), (6.5, 2.95)),
             ((5.9, .95), (6.5, 2.6)), ((9.1, 3.2), (9.7, 4.15)), ((9.1, 2.6), (9.7, 1.6))]:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="black"))
for ext in ("pdf", "png"):
    fig.savefig(Path("figures") / f"fig_design.{ext}", bbox_inches="tight", dpi=160)
