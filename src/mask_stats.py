"""Compare final masks with their start masks and with each other (needs the masks, so it runs where the runs are).
  python src/mask_stats.py [runs]   -> <runs>/../mask_stats.json
For each trained run with a known start mask (--steps 0 run, same seed): share deleted at the start and at the end, share
of the start deletions that training undid, and new deletions as a share of all weights. For pairs: Jaccard overlap of
all deletions, and of the new deletions only."""

import json
import sys
from pathlib import Path

import torch

import apply_mask

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
device = "cuda" if torch.cuda.is_available() else "cpu"
START = {"wanda_s0": "untrained_wanda", "randomp_s0": "untrained_random", "wanda_sp8_s0": "untrained_wanda_sp8",
         "random_sp8_s0": "untrained_random_sp8"}
PAIRS = [("wanda_s0", "randomp_s0"), ("wanda_s0", "wanda_s1"), ("randomp_s0", "randomp_s1"), ("wanda_s1", "randomp_s1"),
         ("wanda_s2", "randomp_s2"), ("wanda_s0", "wanda_sp8_s0"), ("wanda_s0", "random_sp8_s0"), ("wanda_sp8_s0", "random_sp8_s0")]
PAIRS += [("wanda_s0", r) for r in ("wanda_st100_s0", "wanda_st200_s0") if (root / r / "results.csv").exists()]


def deleted(run, category):
    masks = apply_mask.load_mask(mask_dir=str(root / run / "masks" / category))
    return torch.cat([(~masks[k].to(device)).flatten() for k in sorted(masks)])


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


out = {"runs": {}, "pairs": {}}
for category in sorted(p.name for p in (root / "wanda_s0" / "masks").iterdir()):
    end = {r: deleted(r, category) for r in {r for p in PAIRS for r in p}}
    new = {}
    for r, s in START.items():
        start = deleted(s, category)
        new[r] = end[r] & ~start
        out["runs"].setdefault(r, []).append([float(start.float().mean()), float(end[r].float().mean()),
                                              float((start & ~end[r]).sum() / start.sum()), float(new[r].float().mean())])
    for a, b in PAIRS:
        out["pairs"].setdefault(f"{a}|{b}", []).append([jaccard(end[a], end[b]), jaccard(new[a], new[b]) if a in new and b in new else None])
mean = lambda rows, i: sum(r[i] for r in rows) / len(rows)
summary = {"runs": {r: dict(start=mean(v, 0), end=mean(v, 1), undone=mean(v, 2), new=mean(v, 3)) for r, v in out["runs"].items()},
           "pairs": {p: dict(all=mean(v, 0), new=mean(v, 1) if v[0][1] is not None else None) for p, v in out["pairs"].items()}}
(root.parent / "mask_stats.json").write_text(json.dumps({**summary, "per_category": out}, indent=1))
for r, v in summary["runs"].items():
    print(r, {k: round(x, 4) for k, x in v.items()})
for p, v in summary["pairs"].items():
    print(p, {k: x and round(x, 3) for k, x in v.items()})
