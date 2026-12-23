"""Compute every number and table of the report from the saved per-question answers.

  python src/analyze.py                             # the saved results in results/
  RUNS_DIR=rerun/runs python src/analyze.py         # your own rerun
Prints the tables and writes analysis.json next to the runs folder.
Runs that do not exist yet are skipped. "Clean" = without test questions that also sit in the training part
(results/duplicate_test_questions.json, made by checks/clean_subset.py). SE = standard error over test questions,
paired for gaps, stratified by category. Accuracy = mean of the 14 category accuracies, as in the paper.
"""

import json
import os
import re
from pathlib import Path

import numpy as np

RUNS = Path(os.environ.get("RUNS_DIR", "results/runs"))
OUT = RUNS.parent / "analysis.json"
DUP = json.loads(Path("results/duplicate_test_questions.json").read_text())
CATS = sorted(DUP)
cache = {}


def load(run):
    if run not in cache:
        cache[run] = {c: sorted(json.loads((RUNS / run / f"{c}.json").read_text())["questions"], key=lambda q: q["test_idx"])
                      for c in CATS}
    return cache[run]


def meta(run, key):
    return np.array([json.loads((RUNS / run / f"{c}.json").read_text())["row"][key] for c in CATS], float)


def seeds(stem, n):
    return [f"{stem}_s{i}" for i in range(n)]


GROUPS = {"base": ["base"], "fft": seeds("fft", 3), "released": ["released"], "wanda": seeds("wanda", 3),
          "randomp": seeds("randomp", 3), "random_old": seeds("random", 3),
          **{f"wanda_sp{k}": seeds(f"wanda_sp{k}", 2) for k in (512, 128, 32, 8)}, "wanda_sp8": seeds("wanda_sp8", 3), "random_sp8": seeds("random_sp8", 3), "wanda2": seeds("wanda", 2),
          "random_sp32": seeds("random_sp32", 2), "randomp2": seeds("randomp", 2),
          **{f"{m}_st{k}": seeds(f"{m}_st{k}", 3) for m in ("wanda", "fft") for k in (100, 200)},
          **{r: [r] for r in ("untrained_wanda", "untrained_random", "untrained_wanda_sp8", "untrained_random_sp8",
                              "shuffled_wanda_s0", "shuffled_randomp_s0", "wanda_s0", "randomp_s0")}}
GROUPS = {g: [r for r in runs if (RUNS / r / "results.csv").exists()] for g, runs in GROUPS.items()}
GROUPS = {g: runs for g, runs in GROUPS.items() if runs}
KEEP = {c: ~np.isin([q["test_idx"] for q in load("base")[c]], DUP[c]) for c in CATS}


def values(run, f=lambda q: q["correct"]):
    return {c: 100.0 * np.array([f(q) for q in load(run)[c]], float) for c in CATS}


def group(name):
    v = [values(r) for r in GROUPS[name]]
    return {c: np.mean([x[c] for x in v], 0) for c in CATS}


def stat(v, part="clean"):
    """Mean over categories and its SE. part: all | clean | dup (pooled over the duplicates)."""
    if part == "dup":
        x = np.concatenate([v[c][~KEEP[c]] for c in CATS])
        return float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5)
    x = [v[c][KEEP[c]] if part == "clean" else v[c] for c in CATS]
    return float(np.mean([a.mean() for a in x])), float(np.sqrt(sum(a.var(ddof=1) / len(a) for a in x)) / len(x))


def gap(a, b, part="clean"):
    va = group(a) if isinstance(a, str) else a
    vb = group(b) if isinstance(b, str) else b
    return stat({c: va[c] - vb[c] for c in CATS}, part)


def seed_gaps(a, b, part="clean"):
    """The gap for every single seed, if both groups have the same seeds (at least 2)."""
    ra, rb = GROUPS[a], GROUPS[b]
    if len(ra) != len(rb) or len(ra) < 2:
        return None
    return [gap(values(x), values(y), part)[0] for x, y in zip(ra, rb)]


def seed_sd(name, part="clean"):
    m = [stat(values(r), part)[0] for r in GROUPS[name]]
    return float(np.std(m, ddof=1)) if len(m) > 1 else None


def main():
    res = {"scores": {}, "gaps": {}}
    print(f"{'group':22s} seeds  all (SE)       clean (SE)     duplicates  start% end%")
    for g, runs in GROUPS.items():
        a, c, d = stat(group(g), "all"), stat(group(g)), stat(group(g), "dup")
        masked = [r for r in runs if not r.startswith(("base", "fft"))]
        end = 100 * np.mean([meta(r, "end_deleted").mean() for r in masked]) if masked else None
        start = 100 * np.mean([meta(r, "start_deleted").mean() for r in masked]) if masked and not g.startswith(("released", "shuffled")) else None
        res["scores"][g] = dict(n=len(runs), all=a, clean=c, dup=d, sd_all=seed_sd(g, "all"), sd_clean=seed_sd(g), start=start, end=end)
        print(f"{g:22s} {len(runs)}  {a[0]:6.2f} ({a[1]:.2f})  {c[0]:6.2f} ({c[1]:.2f})  {d[0]:5.1f} ({d[1]:.1f})  {start and round(start, 2)} {end and round(end, 2)}")

    longest = values("base", lambda q: max(q["options"], key=len).strip().lower() == q["answer"].strip().lower())
    guess = values("base", lambda q: 1 / len(q["options"]))
    res["longest"], res["guess"] = {p: stat(longest, p) for p in ("all", "clean")}, {p: stat(guess, p) for p in ("all", "clean")}
    print("longest option", res["longest"], "guess", res["guess"])

    pairs = [("wanda", "base"), ("wanda", "fft"), ("wanda", "randomp"), ("wanda", "random_old"), ("randomp", "fft"), ("wanda", "released"),
             *[(f"wanda_sp{k}", "wanda2") for k in (512, 128, 32)], ("wanda_sp8", "wanda" if len(GROUPS.get("wanda_sp8", [])) == 3 else "wanda2"), ("random_sp8", "wanda_sp8"), ("random_sp32", "wanda_sp32"),
             ("random_sp8", "randomp" if len(GROUPS.get("random_sp8", [])) == 3 else "randomp2"), ("random_sp32", "randomp2"),
             *[(u, "base") for u in ("untrained_wanda", "untrained_random", "untrained_wanda_sp8", "untrained_random_sp8", "shuffled_wanda_s0", "shuffled_randomp_s0")],
             ("shuffled_wanda_s0", "wanda_s0"), ("shuffled_randomp_s0", "randomp_s0"),
             *[(f"wanda_st{k}", f"fft_st{k}") for k in (100, 200)], ("wanda_st200", "wanda_st100"), ("wanda", "wanda_st200"), ("wanda", "wanda_st100"),
             ("fft_st200", "fft_st100"), ("fft", "fft_st200"), ("fft", "fft_st100"), ("wanda_st100", "base"), ("wanda_st200", "base"),
             ("wanda_st200", "fft_st100"), ("wanda", "fft_st200")]  # the last two: about the same training time
    for a, b in pairs:
        if a in GROUPS and b in GROUPS:
            res["gaps"][f"{a}-{b}"] = {p: gap(a, b, p) for p in ("all", "clean", "dup")}
            g = res["gaps"][f"{a}-{b}"]
            by_seed = seed_gaps(a, b)
            if by_seed:  # total SE = question noise and seed noise together (a little conservative)
                g["by_seed"] = by_seed
                g["total_se"] = float(np.hypot(g["clean"][1], np.std(by_seed, ddof=1) / len(by_seed) ** 0.5))
            print(f"gap {a} - {b}: clean {g['clean'][0]:+.2f} (SE {g['clean'][1]:.2f}, {abs(g['clean'][0] / g['clean'][1]):.1f} SE) | dup {g['dup'][0]:+.1f} (SE {g['dup'][1]:.1f})" + (f" | seeds {' '.join(f'{x:+.2f}' for x in by_seed)} total SE {g['total_se']:.2f}" if by_seed else ""))
    g = gap(longest, "wanda"); res["gaps"]["longest-wanda"] = {"clean": g}
    print(f"gap longest option - wanda: clean {g[0]:+.2f} (SE {g[1]:.2f})")

    res["categories"] = {g: {c: [float(group(g)[c].mean()), float(group(g)[c][KEEP[c]].mean())] for c in CATS} for g in ("base", "wanda", "fft", *(["randomp"] if "randomp" in GROUPS else []))}

    # Failure analysis on clean questions only.
    flat = lambda v: np.concatenate([np.asarray(v[c])[KEEP[c]] for c in CATS])
    dt = GROUPS["wanda"] + GROUPS.get("randomp", GROUPS.get("random_old", []))
    right = np.sum([flat(values(r)) > 50 for r in dt], 0)
    rank = {r: flat({c: [sorted(q["losses"]).index(q["losses"][[o.strip().lower() for o in q["options"]].index(q["answer"].strip().lower())]) + 1 for q in load(r)[c]] for c in CATS}) for r in ("base", "wanda_s0", "fft_s0")}
    digit = flat({c: [bool(re.search(r"\d", q["answer"])) for q in load("base")[c]] for c in CATS}).astype(bool)
    margin = flat({c: [np.diff(sorted(q["losses"])[:2])[0] for q in load("wanda_s0")[c]] for c in CATS})
    quarter = np.digitize(margin, np.quantile(margin, [.25, .5, .75]))
    b, w = flat(values("base")) > 50, flat(values("wanda_s0")) > 50
    res["failure"] = dict(n=int(len(b)), runs=len(dt), none_right=100 * float(np.mean(right == 0)), all_right=100 * float(np.mean(right == len(dt))),
        lost=int((b & ~w).sum()), base_right=int(b.sum()), gained=int((~b & w).sum()), base_wrong=int((~b).sum()),
        digit=float(flat(group("wanda"))[digit].mean()), no_digit=float(flat(group("wanda"))[~digit].mean()),
        longest_picks={r: 100 * float(np.mean([q["picked"] == max(q["options"], key=len) for c in CATS for q, k in zip(load(r)[c], KEEP[c]) if k])) for r in ("base", "wanda_s0", "fft_s0")},
        top={r: [100 * float(np.mean(k <= j)) for j in (1, 2, 3)] for r, k in rank.items()}, quarters=[100 * float(w[quarter == i].mean()) for i in range(4)])
    print("failure", json.dumps(res["failure"]))

    # Training loss by pass over the data: batches per pass = training questions // 4 (sizes as printed by the training code).
    size = json.loads(Path("results/train_sizes.json").read_text())
    res["train_size"], res["epoch_loss"] = size, {}
    if set(size) == set(CATS):
        for g in ("wanda", "randomp", "random_old", "fft"):
            if g in GROUPS:
                e = {}
                for r in GROUPS[g]:
                    for c in CATS:
                        for step, loss in json.loads((RUNS / r / f"{c}.json").read_text())["losses"]:
                            e.setdefault((step - 1) // (size[c] // 4), []).append(loss)
                res["epoch_loss"][g] = {k + 1: [float(np.mean(v)), len(v)] for k, v in sorted(e.items())}
        print("epoch loss", json.dumps(res["epoch_loss"]))
        res["epochs"] = {c: 400 / (size[c] // 4) for c in CATS}
        print("epochs per category", {c: round(v, 1) for c, v in res["epochs"].items()})

    def loss_window(g, lo, hi):
        return float(np.mean([l for r in GROUPS[g] for c in CATS for s, l in json.loads((RUNS / r / f"{c}.json").read_text())["losses"] if lo < s <= hi]))
    res["loss"] = {g: dict(first100=loss_window(g, 0, 100), last100=loss_window(g, 300, 400)) for g in ("wanda", "randomp", "wanda_sp8", "random_sp8", "fft") if g in GROUPS}
    print("mean training loss, first and last 100 steps", {g: [round(x, 2) for x in v.values()] for g, v in res["loss"].items()})

    res["train_minutes"] = {g: float(np.mean([meta(r, "train_seconds").sum() for r in GROUPS[g]]) / 60) for g in ("wanda_st100", "wanda_st200", "wanda", "fft_st100", "fft_st200", "fft") if g in GROUPS}
    print("training minutes per run, without scoring", {g: round(v, 1) for g, v in res["train_minutes"].items()})

    # Does Deletion Tuning gain more from longer training than fine-tuning does? Gap at 400 steps minus gap at 100 steps.
    if all(len(GROUPS.get(g, [])) == 3 for g in ("wanda", "fft", "wanda_st100", "fft_st100")):
        four = ("wanda", "fft", "wanda_st100", "fft_st100")
        mix = lambda v: {c: (v[0][c] - v[1][c]) - (v[2][c] - v[3][c]) for c in CATS}
        by_seed = [stat(mix([values(GROUPS[g][i]) for g in four]))[0] for i in range(3)]
        m, se = stat(mix([group(g) for g in four]))
        res["length_interaction"] = dict(clean=[m, se], by_seed=by_seed, total_se=float(np.hypot(se, np.std(by_seed, ddof=1) / 3 ** 0.5)))
        print("(DT - FFT at 400) - (DT - FFT at 100)", res["length_interaction"])

    # The same length gaps without the 138 near-copies of checks/near_twins.py as well.
    near = json.loads(Path("results/near_twins.json").read_text())["ids"]
    keep2 = {c: KEEP[c] & ~np.isin([q["test_idx"] for q in load("base")[c]], near[c]) for c in CATS}
    res["strict"] = {}
    for a, b in (("wanda_st100", "fft_st100"), ("wanda_st200", "fft_st200"), ("wanda", "fft"), ("random_sp8", "wanda_sp8")):
        if a in GROUPS and b in GROUPS and len(GROUPS[a]) == len(GROUPS[b]):
            cut = lambda va, vb: {c: (va[c] - vb[c])[keep2[c]] for c in CATS}
            m, se = stat(cut(group(a), group(b)), "all")
            per = [stat(cut(values(x), values(y)), "all")[0] for x, y in zip(GROUPS[a], GROUPS[b])]
            res["strict"][f"{a}-{b}"] = [m, float(np.hypot(se, np.std(per, ddof=1) / len(per) ** 0.5))]
    print("without near-copies too", {k: [round(x, 2) for x in v] for k, v in res["strict"].items()})

    folder = RUNS.parent / "transfer" / "wanda_s0"
    if len(list(folder.glob("*.json"))) == 14:
        M, hits = np.zeros((14, 14)), []
        for i, s in enumerate(CATS):
            d = {k.replace(" ", "_"): v for k, v in json.loads((folder / f"{s}.json").read_text()).items()}
            for j, t in enumerate(CATS):
                ids = np.array([q["test_idx"] for q in load("base")[t]])[KEEP[t]]
                M[i, j] = 100 * np.isin(ids, d[t]["correct_ids"]).mean()
                hits.append(100.0 * np.isin(ids, d[t]["correct_ids"]))
        base = np.array([res["categories"]["base"][c][1] for c in CATS])
        own, other = np.diag(M).mean(), M[~np.eye(14, dtype=bool)].mean()
        res["transfer"] = dict(matrix=M.tolist(), own=float(own), other=float(other), base=float(base.mean()), kept=float((other - base.mean()) / (own - base.mean())))
        # Bootstrap over test questions: resample every category's questions, the same for all masks and the base model.
        rng, B = np.random.default_rng(0), values("base")
        base_hits, draws = [B[t][KEEP[t]] for t in CATS], []
        for _ in range(2000):
            pick = [rng.integers(0, len(b), len(b)) for b in base_hits]
            R = np.array([[hits[14 * i + j][pick[j]].mean() for j in range(14)] for i in range(14)])
            b0 = np.mean([b[k].mean() for b, k in zip(base_hits, pick)])
            draws.append((R[~np.eye(14, dtype=bool)].mean() - b0) / (np.diag(R).mean() - b0))
        res["transfer"]["kept_ci"] = [float(x) for x in np.quantile(draws, [.025, .975])]
        print("kept share, 95% bootstrap interval", res["transfer"]["kept_ci"])
        print("transfer own %.2f other %.2f base %.2f kept share of gain %.2f" % (own, other, base.mean(), res["transfer"]["kept"]))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
