"""Test questions that also sit in the training part (same question text AND same right answer), and scores without them.
Rebuilds the authors' split (sft_data.MMLUProSplits, seed 0) and checks it against the saved answers.
  python checks/clean_subset.py   -> prints the table, writes results/duplicate_test_questions.json"""
import json, math, random, re, sys
from pathlib import Path
import numpy as np
from datasets import load_dataset
root = Path("results/runs")
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
rows = [(r["category"], r["question"], r["options"][r["answer_index"]]) for r in ds]
load = lambda r, c: {q["test_idx"]: q for q in json.loads((root / r / f"{c}.json").read_text())["questions"]}
S3 = lambda p: [f"{p}_s{i}" for i in range(3)]
S2 = lambda p: [f"{p}_s{i}" for i in range(2)]
runs = {"base": ["base"], "fft": ["fft_s0"], "released": ["released"], "wanda": S3("wanda"), "random": S3("random"),
        **{f"wanda_sp{k}": S2(f"wanda_sp{k}") for k in (512, 128, 32, 8)}, "wanda (seeds 0,1)": S2("wanda")}
dup, V = {}, {m: {} for m in runs}
for c in sorted({r[0] for r in rows}):
    folder = c.replace(" ", "_"); part = [r for r in rows if r[0] == c]
    random.seed(0); random.shuffle(part)
    n = math.ceil(len(part) * 0.25); test, train = part[:n], {(norm(q), norm(a)) for _, q, a in part[n:]}
    saved = load("base", folder)
    assert all(saved[i]["answer"] == test[i][2] for i in saved), c  # same split as the runs
    dup[folder] = [i for i in saved if (norm(test[i][1]), norm(test[i][2])) in train]
    for m, rr in runs.items():
        L = [load(r, folder) for r in rr]; V[m][folder] = {i: 100 * np.mean([x[i]["correct"] for x in L]) for i in saved}
Path("results/duplicate_test_questions.json").write_text(json.dumps(dup))
print("duplicates:", sum(map(len, dup.values())), "of", sum(len(v) for v in V["base"].values()), {c: len(v) for c, v in dup.items() if v})
def stat(d, keep):
    x = {c: np.array([v[i] for i in v if keep(c, i)]) for c, v in d.items()}
    return np.mean([a.mean() for a in x.values()]), np.sqrt(sum(a.var(ddof=1) / len(a) for a in x.values())) / len(x)
clean = lambda c, i: i not in D[c]
D = {c: set(v) for c, v in dup.items()}
for m in runs:
    a, c = stat(V[m], lambda *_: True), stat(V[m], clean); t = [V[m][k][i] for k in D for i in D[k]]
    print(f"{m:18s} all {a[0]:.2f} | without duplicates {c[0]:.2f} (SE {c[1]:.2f}) | on duplicates {np.mean(t):.1f}")
def gap(a, b, keep):
    return stat({c: {i: V[a][c][i] - V[b][c][i] for i in V[a][c]} for c in V[a]}, keep)
for a, b in [("wanda", "random"), ("wanda", "fft"), ("random", "fft"), *[(f"wanda_sp{k}", "wanda (seeds 0,1)") for k in (512, 128, 32, 8)]]:
    print(f"gap {a} - {b}, without duplicates: %.2f (SE %.2f)" % gap(a, b, clean))
for c in ("health", "law"):
    print(c, {m: round(float(np.mean([v for i, v in V[m][c].items() if i not in D[c]])), 1) for m in ("base", "fft", "wanda", "random")})
