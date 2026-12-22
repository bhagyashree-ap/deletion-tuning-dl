"""Recompute every score from the per-question files and check it against results.csv.
  python checks/rebuild_scores.py [results/runs]"""
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
ids, out = {}, []
for run in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = {r["category"]: r for r in csv.DictReader(open(run / "results.csv"))}
    accs, n = [], 0
    for f in sorted(run.glob("*.json")):
        if f.name == "config.json":
            continue
        d = json.loads(f.read_text()); q = d["questions"]; cat = d["row"]["category"]
        for x in q:  # redo the pick from the losses, and the grade from the pick
            pick = x["options"][x["losses"].index(min(x["losses"]))]
            assert pick == x["picked"] and (pick.strip().lower() == x["answer"].strip().lower()) == x["correct"]
        acc = 100 * sum(x["correct"] for x in q) / len(q)
        assert abs(acc - float(rows[cat]["accuracy"])) < 1e-9
        key = {x["test_idx"] for x in q}
        assert ids.setdefault(cat, key) == key, f"{run.name}/{cat}: other test questions"
        accs.append(acc); n += len(q)
    assert len(accs) == 14 == len(rows)
    r0 = next(iter(rows.values()))
    out.append([run.name, sum(accs) / 14, n])
    print(f"{run.name:16s} {sum(accs)/14:6.2f}  n={n}")
with open(root.parent / "scores.csv", "w", newline="") as f:
    csv.writer(f).writerows([["run", "mean_accuracy", "questions"], *out])
print("ALL SCORES MATCH; all runs use the same test questions")
