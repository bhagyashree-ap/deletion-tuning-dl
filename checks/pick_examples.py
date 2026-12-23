"""Pick example questions for the report by a fixed rule, not by hand.

  python checks/pick_examples.py   -> results/examples.json
Only questions without a duplicate and short enough for a table (question under 150 characters, options under 45).
Types: 'gained' = base model wrong, all six Deletion Tuning runs right. 'lost' = base right, all six wrong.
'never' = base wrong and all six wrong. From each type we take the question with the shortest text."""

import json
import random
from pathlib import Path

from datasets import load_dataset

RUNS = [f"{m}_s{s}" for m in ("wanda", "randomp") for s in range(3)]
dup = json.loads(Path("results/duplicate_test_questions.json").read_text())
norm = lambda s: str(s).strip().lower()
by_cat = {}
for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test"):
    by_cat.setdefault(r["category"].replace(" ", "_"), []).append(r)
for part in by_cat.values():  # the authors' split, as in checks/clean_subset.py: the first quarter is the test part
    random.seed(0)
    random.shuffle(part)
read = lambda run, c: {q["test_idx"]: q for q in json.loads(Path(f"results/runs/{run}/{c}.json").read_text())["questions"]}
found = {"gained": [], "lost": [], "never": []}
count = dict.fromkeys(found, 0)
for c in sorted(dup):
    base, runs = read("base", c), [read(r, c) for r in RUNS]
    for i, b in base.items():
        if i in dup[c]:
            continue
        right = [r[i]["correct"] for r in runs]
        kind = "gained" if not b["correct"] and all(right) else "lost" if b["correct"] and not any(right) else "never" if not b["correct"] and not any(right) else None
        if not kind:
            continue
        count[kind] += 1
        q = by_cat[c][i]
        assert norm(q["options"][q["answer_index"]]) == norm(b["answer"]), (c, i)
        if len(q["question"]) > 150 or max(map(len, b["options"])) > 45:
            continue
        found[kind].append(dict(category=c, test_idx=i, question=q["question"], answer=b["answer"], base=b["picked"], dt=[r[i]["picked"] for r in runs], n_options=len(b["options"])))
out = {k: sorted(v, key=lambda e: len(e["question"]))[:4] for k, v in found.items()}
Path("results/examples.json").write_text(json.dumps(dict(count=count, eligible={k: len(v) for k, v in found.items()}, examples=out), indent=1))
print(count, {k: len(v) for k, v in found.items()})
for k, v in out.items():
    for e in v:
        print(k, json.dumps(e)[:520])
