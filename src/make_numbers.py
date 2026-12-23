"""Turn results/analysis.json into LaTeX values, so that no number in the report is typed by hand.
  python src/make_numbers.py   -> report/numbers.tex
In the report: \\V{scores.wanda.clean.0} two decimals, \\Vone{...} one decimal, \\Vint{...} integer, \\Vsig{...} signed."""

import json
from pathlib import Path


def flat(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{path}.{i}")
    elif isinstance(x, (int, float)):
        yield path, x


RUNS = Path("results/runs") if Path("results/runs").exists() else Path("results/hpc_dec21/runs")
data = json.loads(Path("results/analysis.json").read_text())
M = json.loads(Path("results/mask_stats.json").read_text())
pair = lambda *names: 100 * sum(M["pairs"][n]["all"] for n in names) / len(names)
data["masks"] = dict(undone8=100 * M["runs"]["random_sp8_s0"]["undone"], seed=pair("wanda_s0|wanda_s1"),
                     sp8=pair("wanda_s0|wanda_sp8_s0"), init=pair("wanda_s0|randomp_s0", "wanda_s1|randomp_s1", "wanda_s2|randomp_s2"),
                     kept=100 * data["transfer"]["kept"], kept_lo=100 * data["transfer"]["kept_ci"][0], kept_hi=100 * data["transfer"]["kept_ci"][1],
                     **{f"len{k}": pair(n) for k in (100, 200) for n in [f"wanda_s0|wanda_st{k}_s0"] if n in M["pairs"]})
runs_dir = Path("results/runs")
score = lambda run: sum(json.loads(f.read_text())["row"]["accuracy"] for f in (runs_dir / run).glob("*.json") if f.name != "config.json") / 14
data["per_seed"] = {g: [score(f"{g}_s{i}") for i in range(3)] for g in ("wanda", "randomp", "fft")}
lines = [r"\makeatletter"]
for key, v in flat(data):
    if key.startswith(("transfer.matrix", "categories")):
        continue
    sign = "+" if v > 0 else "$-$"
    for kind, text in (("2", f"{v:.2f}"), ("1", f"{v:.1f}"), ("0", f"{v:,.0f}".replace(",", "{,}")), ("s", f"{sign}{abs(v):.2f}"), ("a", f"{abs(v):.2f}")):
        lines.append(rf"\@namedef{{v{kind}@{key}}}{{{text}}}")
for macro, kind in (("V", "2"), ("Vone", "1"), ("Vint", "0"), ("Vsig", "s"), ("Vabs", "a")):
    lines.append(rf"\newcommand{{\{macro}}}[1]{{\@ifundefined{{v{kind}@#1}}{{\PackageError{{numbers}}{{no value #1}}{{}}}}{{\@nameuse{{v{kind}@#1}}}}}}")
A = json.loads(Path("results/analysis.json").read_text())
C = A["categories"]
for macro, i in (("DTall", 0), ("DTclean", 1)):
    lines += [rf"\@namedef{{{macro}@{c}}}{{{v[i]:.1f}}}" for c, v in C["wanda"].items()] + [rf"\newcommand{{\{macro}}}[1]{{\@nameuse{{{macro}@#1}}}}"]
lines.append(rf"\newcommand{{\GainAll}}{{{A['scores']['wanda']['all'][0] - A['scores']['base']['all'][0]:.2f}}}")
Path("report").mkdir(exist_ok=True)

# Per-category table of the appendix.
dup = json.loads(Path("results/duplicate_test_questions.json").read_text())
n = {c: len(json.loads(f.read_text())["questions"]) for c in C["base"] for f in [RUNS / "base" / f"{c}.json"]}
groups = [(g, name) for g, name in (("base", "Base"), ("fft", "Fine-tuning"), ("wanda", "DT, Wanda"), ("randomp", "DT, random")) if g in C]
rows = [f"{c.replace('_', ' ')} & {n[c]} & {len(dup[c])} & " + " & ".join(f"{C[g][c][0]:.1f} & {C[g][c][1]:.1f}" for g, _ in groups) + r" \\" for c in C["base"]]
mean = r"\midrule mean & " + f"{sum(n.values()):,}".replace(",", "{,}") + f" & {sum(map(len, dup.values()))} & " + " & ".join(f"{A['scores'][g]['all'][0]:.1f} & {A['scores'][g]['clean'][0]:.1f}" for g, _ in groups) + r" \\"
head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for _, name in groups)
Path("report/table_categories.tex").write_text("\n".join([rf"\begin{{tabular}}{{lrr{'rr' * len(groups)}}}", r"\toprule", rf"& & & {head} \\", "Category & Test & Dupl. & " + " & ".join(["all & clean"] * len(groups)) + r" \\", r"\midrule", *rows, mean, r"\bottomrule", r"\end{tabular}", ""]))
Path("report/numbers.tex").write_text("\n".join([*lines, r"\makeatother", ""]))
print(len(lines), "lines")
