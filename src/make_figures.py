"""Make the report figures from results/analysis.json (run src/analyze.py first). Static PDF and PNG.
  python src/make_figures.py"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A, OUT = json.loads((Path(os.environ.get("RUNS_DIR", "results/runs")).parent / "analysis.json").read_text()), Path("figures")
S = A["scores"]
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
RANDOM = "randomp" if "randomp" in S else "random_old"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main_result():
    rows = [("Base model", "base", 10.37), ("Start mask, no training", "untrained_wanda", None),
            ("Trained mask, positions shuffled", "shuffled_wanda_s0", None), ("Full fine-tuning", "fft", 16.97),
            ("Deletion Tuning, Wanda start", "wanda", 18.62), ("Deletion Tuning, random start", RANDOM, None),
            ("Deletion Tuning, random start 1/8", "random_sp8", None),
            ("Authors' released masks", "released", 18.62)]
    rows = [r for r in rows if r[1] in S]
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 0.75))
    for y, (name, g, paper) in enumerate(rows):
        for part, dy, color, mark, label in (("all", -0.15, BLUE, "o", "Ours, all test questions"), ("clean", 0.19, AQUA, "s", "Ours, without duplicates")):
            m, se = S[g][part]
            ax.errorbar(m, y + dy, xerr=se, fmt=mark, ms=6, color=color, elinewidth=1.7, label=label if y == 0 else None)
            left = m < 12
            ax.annotate(f"{m:.1f}", (m - se if left else m + se, y + dy), (-4 if left else 4, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=7, zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
        if paper:
            ax.plot(paper, y - 0.15, "D", ms=5.5, mfc="white", mec=ORANGE, mew=1.6, label="Paper" if y == 0 else None, zorder=4)
    ax.axvline(A["guess"]["all"][0], color=MUTED, lw=1, ls=":")
    ax.axvline(A["longest"]["clean"][0], color=MUTED, lw=1, ls="--")
    ax.text(A["guess"]["all"][0] + 0.12, len(rows) - 0.72, "guessing", fontsize=7, color=MUTED)
    ax.text(A["longest"]["clean"][0] + 0.12, 0.1, "always pick the\nlongest option", fontsize=7, color=MUTED, va="center")
    ax.set_yticks(range(len(rows)), [f"{n} ({S[g]['n']} seeds)" if S[g]["n"] > 1 else n for n, g, _ in rows], color=INK)
    ax.set_ylim(len(rows) - 0.45, -0.6); ax.set_xlim(8.5, 23.5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy, mean of 14 categories (%). Bars: 1 SE over questions")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=3, fontsize=8, handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig_main")


def start_sparsity():
    levels = [("1/2048", "wanda", RANDOM), ("1/512", "wanda_sp512", None), ("1/128", "wanda_sp128", None),
              ("1/32", "wanda_sp32", "random_sp32"), ("1/8", "wanda_sp8", "random_sp8")]
    levels = [lv for lv in levels if lv[1] in S]  # a partial rerun may miss some
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    for col, dx, color, mark, label in ((1, -0.08, BLUE, "o", "Wanda start"), (2, 0.08, ORANGE, "D", "Random start")):
        pts = [(x + dx, *S[lv[col]]["clean"]) for x, lv in enumerate(levels) if lv[col] in S]
        if pts:
            x, m, se = zip(*pts)
            ax.errorbar(x, m, yerr=se, fmt=mark, ms=6.5, color=color, elinewidth=1.8, label=label)
    ax.axhline(S["base"]["clean"][0], color=MUTED, lw=1, ls=":")
    ax.text(len(levels) - 0.55, S["base"]["clean"][0] + 0.2, "base model", fontsize=7.5, color=MUTED, ha="right")
    ax.set_xticks(range(len(levels)), [f"{n}\n({S[w]['start']:.1f}%)" for n, w, _ in levels]); ax.set_xlim(-0.5, len(levels) - 0.5); ax.set_ylim(9, 20)
    ax.set_xlabel("Start sparsity setting (measured share deleted at the start)"); ax.set_ylabel("Accuracy without\nduplicates (%)")
    ax.grid(axis="x", visible=False); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0, 0.42))
    ax.set_title("Same questions for all points, so the paired gap is more precise than the bars", fontsize=7.5, color=MUTED, loc="left")
    save(fig, "fig_sparsity")


def training_length():
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for stem, dx, color, mark, label in (("wanda", -6, BLUE, "o", "Deletion Tuning (Wanda start)"), ("fft", 6, AQUA, "s", "Full fine-tuning")):
        pts = [(k + dx, *S[g]["clean"]) for k, g in ((100, f"{stem}_st100"), (200, f"{stem}_st200"), (400, stem)) if g in S]
        x, m, se = zip(*pts)
        ax.errorbar(x, m, yerr=se, fmt=mark + "-", ms=6.5, lw=1.6, color=color, elinewidth=1.8, label=label)
        for a, b, e in zip(x, m, se):  # the higher point of each pair gets its label above, the lower one below
            other = S[{94: "fft_st100", 194: "fft_st200", 394: "fft", 106: "wanda_st100", 206: "wanda_st200", 406: "wanda"}[a]]["clean"][0]
            ax.annotate(f"{b:.1f}", (a, b + e if b > other else b - e), (0, 3 if b > other else -3), textcoords="offset points", ha="center", va="bottom" if b > other else "top", fontsize=7.5)
    ax.axhline(S["base"]["clean"][0], color=MUTED, lw=1, ls=":")
    ax.text(62, S["base"]["clean"][0] + 0.15, "base model, no training", fontsize=7.5, color=MUTED)
    ax.set_xticks([100, 200, 400]); ax.set_xlim(55, 440); ax.set_ylim(9, 19); ax.grid(axis="x", visible=False)
    ax.set_xlabel("Training steps per category"); ax.set_ylabel("Accuracy without\nduplicates (%)"); ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.13))
    save(fig, "fig_length")


def memorization():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"wspace": 0.35, "width_ratios": [1.1, 1]})
    for g, color, mark, name in (("wanda", BLUE, "o", "DT, Wanda"), (RANDOM, ORANGE, "D", "DT, random"), ("fft", AQUA, "s", "Full fine-tuning")):
        e = A["epoch_loss"][g]
        a.plot([int(k) for k in e], [v[0] for v in e.values()], marker=mark, ms=8 if g == "wanda" else 4.5, lw=3.2 if g == "wanda" else 1.5, color=color, label=name)
    a.set_xlabel("Pass over the training questions\n(from pass 4 on: small categories only)"); a.set_ylabel("Mean training loss"); a.set_ylim(0, 2.6); a.legend(fontsize=7.5)
    names = [("Base", "base"), ("Full\nfine-tuning", "fft"), ("DT,\nWanda", "wanda"), ("DT,\nrandom", RANDOM)]
    for dx, part, color, label in ((-0.19, "dup", BLUE, "96 duplicates"), (0.19, "clean", AQUA, "all other questions")):
        v = [S[g][part][0] for _, g in names]
        b.bar(np.arange(4) + dx, v, 0.34, color=color, label=label)
        for x, y in enumerate(v):
            b.annotate(f"{y:.0f}", (x + dx, y), (0, 2), textcoords="offset points", ha="center", fontsize=7.5)
    b.set_xticks(range(4), [n for n, _ in names], fontsize=8); b.set_ylim(0, 128); b.set_yticks([0, 25, 50, 75, 100]); b.set_ylabel("Accuracy (%)"); b.grid(axis="x", visible=False)
    b.legend(fontsize=7.5, ncol=2, loc="upper center", columnspacing=1, handlelength=1.2)
    save(fig, "fig_memorization")


def categories():
    base, w = A["categories"]["base"], A["categories"]["wanda"]
    cats = sorted(w, key=lambda c: w[c][1] - base[c][1])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for y, c in enumerate(cats):
        ax.plot([base[c][1], max(w[c])], [y, y], color="#d0d0d0", lw=1.6, zorder=1)
        ax.plot(base[c][1], y, "o", ms=5.5, mfc="white", mec=MUTED, mew=1.5, label="Base model" if y == 0 else None)
        ax.plot(w[c][0], y, "o", ms=6.5, color=BLUE, mec="white", mew=0.8, label="Deletion Tuning, all test questions" if y == 0 else None)
        ax.plot(w[c][1], y, "s", ms=6, color=AQUA, mec="white", mew=0.8, label="Deletion Tuning, without duplicates" if y == 0 else None)
    ax.set_yticks(range(len(cats)), [c.replace("_", " ") for c in cats], color=INK, fontsize=8); ax.set_xlim(0, 40); ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="y", visible=False); ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "fig_categories")


def transfer():
    M, base = np.array(A["transfer"]["matrix"]), np.array([A["categories"]["base"][c][1] for c in sorted(A["categories"]["base"])])
    names, G = [c.replace("_", " ") for c in sorted(A["categories"]["base"])], M - base
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    lim = np.abs(G).max()
    im = ax.imshow(G, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("div", [ORANGE, "#f2f2f2", BLUE]), vmin=-lim, vmax=lim)
    for i in range(14):
        for j in range(14):
            ax.text(j, i, f"{round(G[i, j]) + 0:d}", ha="center", va="center", fontsize=7.6, color="white" if abs(G[i, j]) > 0.62 * lim else INK, fontweight="bold" if i == j else None)
    ax.set_xticks(range(14), names, rotation=45, ha="right", fontsize=8.5); ax.set_yticks(range(14), names, fontsize=8.5); ax.grid(False)
    ax.set_xlabel("Tested on"); ax.set_ylabel("Mask trained on"); fig.colorbar(im, shrink=0.8).set_label("Points above the base model", fontsize=8)
    save(fig, "fig_transfer")


if __name__ == "__main__":
    main_result(); start_sparsity(); memorization(); categories()
    if "wanda_st100" in S or "fft_st100" in S:
        training_length()
    if "transfer" in A:
        transfer()
