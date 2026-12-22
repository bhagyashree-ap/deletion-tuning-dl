"""How optimistic is the "clean" score? Test questions whose text is almost the same as a training question of the same
category (Jaccard overlap of the word sets >= 0.8) but that are not among the 96 duplicates. Most have another answer.
  python checks/near_twins.py   -> results/near_twins.json"""
import json, math, random, re
from pathlib import Path
import numpy as np
from datasets import load_dataset
root = Path("results/runs")
words = lambda s: frozenset(re.sub(r"\W+", " ", s.lower()).split())
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
dup = json.loads(Path("results/duplicate_test_questions.json").read_text())
rows = [(r["category"], r["question"], r["options"][r["answer_index"]]) for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")]
load = lambda r, c: {q["test_idx"]: 100 * q["correct"] for q in json.loads((root / r / f"{c}.json").read_text())["questions"]}
S3 = lambda p: [f"{p}_s{i}" for i in range(3)]
groups = {"base": ["base"], "fft": S3("fft"), "wanda": S3("wanda"), "randomp": S3("randomp"), "wanda_sp8": S3("wanda_sp8"), "random_sp8": S3("random_sp8")}
near, same_answer, res = {}, 0, {g: [[], []] for g in groups}
for c in sorted({r[0] for r in rows}):
    f = c.replace(" ", "_"); part = [r for r in rows if r[0] == c]
    random.seed(0); random.shuffle(part)
    n = math.ceil(len(part) * 0.25); train = [(words(q), norm(a)) for _, q, a in part[n:]]
    near[f] = []
    for i in load("base", f):
        if i in dup[f]:
            continue
        w = words(part[i][1])
        hits = [a for t, a in train if min(len(t), len(w)) >= 0.8 * max(len(t), len(w)) and len(w & t) >= 0.8 * len(w | t)]
        if hits:
            near[f].append(i); same_answer += norm(part[i][2]) in hits
    for g, runs in groups.items():
        v = [load(r, f) for r in runs]; m = {i: np.mean([x[i] for x in v]) for i in v[0]}
        res[g][0].append(np.mean([m[i] for i in m if i not in dup[f] and i not in near[f]])); res[g][1] += [m[i] for i in near[f]]
total = sum(map(len, near.values()))
print(f"near twins: {total}, of these with the same right answer: {same_answer}", {c: len(v) for c, v in near.items() if v})
out = {"n": total, "same_answer": same_answer, "ids": near, "scores": {g: {"without": float(np.mean(a)), "on": float(np.mean(b))} for g, (a, b) in res.items()}}
for g, v in out["scores"].items():
    print(f"{g:11s} without duplicates and near twins {v['without']:.2f} | on near twins {v['on']:.1f}")
Path("results/near_twins.json").write_text(json.dumps(out))
