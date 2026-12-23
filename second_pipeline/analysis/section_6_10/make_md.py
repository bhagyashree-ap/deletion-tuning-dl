"""Check the 'all' values against the numbers printed in report/sections/results.tex, then write numbers.json
(numbers_raw.json + the text checks) and numbers.md (compact tables of the all and nodup values).

    python3 make_md.py <output folder> <path of results.tex>
"""

import json
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
TEX = Path(sys.argv[2])
raw = json.load(open(OUT / "numbers_raw.json"))
dups = json.load(open(OUT / "dups96.json"))
tex = re.sub(r"\s+", " ", TEX.read_text())


def at(*path):
    d = raw
    for key in path:
        d = d[key]
    return d


def fp(e):  # plain style: 1.03 [0.23, 1.84]
    return f"{e['estimate']:.2f} [{e['ci_low']:.2f}, {e['ci_high']:.2f}]"


def fm(e):  # math style: $+0.12$ [$-0.79$, $+1.00$]
    return f"${e['estimate']:+.2f}$ [${e['ci_low']:+.2f}$, ${e['ci_high']:+.2f}$]"


TEXT_CHECKS = []


def check(label, snippet, produced):
    """The snippet must occur in results.tex, and our 'all' number formatted the same way must equal it."""
    in_tex = snippet in tex
    TEXT_CHECKS.append({"quantity": label, "tex": snippet, "ours": produced, "in_tex": in_tex,
                        "match": in_tex and produced == snippet})


B = lambda *p: at("B", *p, "all")  # noqa: E731
check("B7 released - base", "$+9.14$ [$+7.66$, $+10.66$]", fm(B("B7_plain_gain_over_base", "released")))
check("B1 base BOS - plain", "1.03 [0.23, 1.84]", fp(B("B1_base_bos_minus_plain")))
for name, snippet in (("released", "$-1.11$ [$-2.14$, $-0.09$]"), ("dt", "$-0.85$ [$-1.83$, $+0.10$]"),
                      ("fft", "$+0.12$ [$-0.79$, $+1.00$]")):
    check(f"B2 {name} BOS - plain", snippet, fm(B("B2_model_bos_minus_plain", name)))
check("B3 DT bos - FFT bos", "$-1.03$ [$-2.22$, $+0.12$]", fm(B("B3_bos_both_sides", "dt_bos_minus_fft_bos")))
check("B5 released pmi - base pmi", "$+5.44$ [$+4.03$, $+6.93$]", fm(B("B5_pmi_minus_base_pmi", "released")))
check("B6 dt-shufq - base", "$+3.24$ [$+1.96$, $+4.52$]", fm(B("B6_shuffled", "dt_shufq_minus_base")))
check("B6 dt-shufq share", "0.37 [0.23, 0.50]", fp(B("B6_shuffled", "dt_shufq_share_of_dt_gain")))
check("B6 fft-shufq share", "FFT 0.49 [0.36, 0.62]", "FFT " + fp(B("B6_shuffled", "fft_shufq_share_of_fft_gain")))
check("B5 dt-shufq pmi - base pmi", "$-2.13$ [$-3.61$, $-0.64$]", fm(B("B5_pmi_minus_base_pmi", "dt_shufq")))
check("B7b DT - FFT (plain)", "DT minus FFT is $-0.07$ [$-1.27$, $+1.11$]",
      "DT minus FFT is " + fm(B("B7b_dt_minus_fft_plain")))
check("C own - others (macro)", "7.01 [5.77, 8.28]", fp(at("C", "all", "own_minus_others_macro")))
check("C categories above / below 0", "above 0 in 12 of 14 categories and below 0 in none",
      f"above 0 in {at('C', 'all', 'n_categories_above_0')} of 14 categories and below 0 in "
      f"{'none' if at('C', 'all', 'n_categories_below_0') == 0 else at('C', 'all', 'n_categories_below_0')}")
check("C other masks - base", "$+2.13$ [$+1.29$, $+2.99$]", fm(at("C", "all", "others_minus_base_macro")))
check("D core - base", "0.28 [0.03, 0.58]", fp(at("D", "core_only", "minus_base", "all")))
check("D tail - released", "$+0.04$ [$-0.29$, $+0.38$]", fm(at("D", "tail_only", "minus_released", "all")))
check("D half - base", "$+3.73$ [$+2.57$, $+4.89$]", fm(at("D", "half", "minus_base", "all")))
check("D random_count - base", "$-0.02$ [$-0.50$, $+0.47$]", fm(at("D", "random_count", "minus_base", "all")))
check("E sigma0 Wanda - random positions", "$+0.04$ [$-0.42$, $+0.48$]",
      fm(at("E_extra", "wanda_prior", "wanda_minus_random_positions_sigma0", "all")))
check("E sigma0 - keep-all", "$+0.06$ [$-0.34$, $+0.48$]",
      fm(at("E_extra", "wanda_prior", "sigma0_minus_keep_all", "all")))
for run, label in (("dt-n1d0", "noise seed 1"), ("dt-n0d1", "data seed 1"), ("dt-sigma0.005", "sigma 0.005"),
                   ("dt-sigma0.02", "sigma 0.02"), ("dt-nonoise", "sigma 0"), ("dt-randpos", "random positions"),
                   ("dt-keepall", "none deleted"), ("dt-sharp1000", "sharpness 1000")):
    acc = at("A", "plain_other_runs", run, "all")
    diff = at("E_extra", "variants", run, "minus_dt_n0d0", "all")
    produced = f"{acc['estimate']:.2f} & {fm(diff)}"
    snippet = re.search(re.escape(f"{acc['estimate']:.2f} & ") + r"\$[-+]\d+\.\d\d\$ \[\$[-+]\d+\.\d\d\$, "
                        r"\$[-+]\d+\.\d\d\$\]", tex)
    check(f"Table init {label}: accuracy & minus dt-n0d0", snippet.group(0) if snippet else "(not found)", produced)

# Table main: parse the rows of the six arms
ROWS = {"Base model": "base", "Released DT masks": "released", "Our DT (\\texttt{dt-n0d0})": "dt",
        "FFT, lr $3\\times10^{-6}$": "fft", "DT, shuffled": "dt_shufq", "FFT, shuffled": "fft_shufq"}
COLS = ("plain", "bos", "option_only", "pmi", "pmi_token")
for label, name in ROWS.items():
    m = re.search(re.escape(label) + r" & ([^\\]+?) \\\\", tex)
    cells = [c.strip() for c in m.group(1).split("&")]
    for i, sc in enumerate(COLS):
        entry = at("A", "accuracy", name, sc)
        if isinstance(entry, str):
            produced = "--"
        else:
            e = entry["all"]
            produced = fp(e) if sc == "plain" else f"{e['estimate']:.2f}"
        TEXT_CHECKS.append({"quantity": f"Table 1 {name} {sc}", "tex": cells[i], "ours": produced, "in_tex": True,
                            "match": cells[i] == produced})
    # the 'no repeats' column is our published 92-question version: check it against the published JSON value
    p92 = at("A", "accuracy", name, "plain").get("published_without_92_repeats")
    produced = f"{p92['estimate']:.2f}" if p92 else "-"
    TEXT_CHECKS.append({"quantity": f"Table 1 {name} 'no repeats' (92) vs published JSON without the 92",
                        "tex": cells[5], "ours": produced, "in_tex": True, "match": cells[5] == produced})


# ranges quoted in the text
def rng(values, digits=1):
    return f"{min(values):.{digits}f}--{max(values):.{digits}f}"


TRAINED = ("released", "dt", "fft")
b7 = [B("B7_plain_gain_over_base", n)["estimate"] for n in TRAINED]
TEXT_CHECKS.append({"quantity": "B7 range 'gain 8.8 to 9.1'", "tex": "8.8 to 9.1",
                    "ours": f"{min(b7):.1f} to {max(b7):.1f}", "in_tex": "gain 8.8 to 9.1" in tex,
                    "match": f"{min(b7):.1f} to {max(b7):.1f}" == "8.8 to 9.1"})
oo = [at("A", "accuracy", n, "option_only", "all")["estimate"] for n in TRAINED]
b4 = [B("B4_option_only_minus_base_option_only", n)["estimate"] for n in TRAINED]
b5 = [B(k, n)["estimate"] for k in ("B5_pmi_minus_base_pmi", "B5_pmi_token_minus_base_pmi_token") for n in TRAINED]
b1b = [100 * B("B1b_bos_share_of_gain", n)["estimate"] for n in TRAINED]
b3 = {n: B("B3_bos_both_sides", f"{n}_bos_minus_base_bos")["estimate"] for n in TRAINED}
for label, snippet, produced in (
        ("A option-only range", "score 11.9--12.2", f"score {rng(oo)}"),
        ("B4 range", "1.5--1.8 points above the base", f"{rng(b4)} points above the base"),
        ("B5 range (summed and per-token PMI)", "gain 5.1--6.0 points", f"gain {rng(b5)} points"),
        ("B1b BOS share range", "11--12\\% of each model's gain", f"{rng(b1b, 0)}\\% of each model's gain"),
        ("B3 masks 7.0, FFT 8.0", "the masks gain 7.0 points and FFT 8.0",
         f"the masks gain {b3['released']:.1f} points and FFT {b3['fft']:.1f}")):
    TEXT_CHECKS.append({"quantity": label, "tex": snippet, "ours": produced, "in_tex": snippet in tex,
                        "match": snippet in tex and produced == snippet,
                        "note": f"DT with BOS on both sides: {b3['dt']:.2f}" if label.startswith("B3") else ""})

text_mismatches = [c for c in TEXT_CHECKS if not c["match"]]
out = {**raw, "text_checks": {"source": "report/sections/results.tex (whitespace collapsed)",
                              "n_checked": len(TEXT_CHECKS), "n_mismatches": len(text_mismatches),
                              "mismatches": text_mismatches, "checks": TEXT_CHECKS}}
with open(OUT / "numbers.json", "w") as f:
    json.dump(out, f, indent=1)


# ------------------------------------------------------------------------------------------- markdown
def a(e):  # accuracy
    if not isinstance(e, dict) or "estimate" not in e:
        return "-"
    return f"{e['estimate']:.2f} [{e['ci_low']:.2f}, {e['ci_high']:.2f}] (SE {e['se']:.2f})"


def d(e):  # difference
    if not isinstance(e, dict) or "estimate" not in e:
        return "-"
    se = f" (SE {e['se']:.2f})" if e.get("se") is not None else ""
    return f"{e['estimate']:+.2f} [{e['ci_low']:+.2f}, {e['ci_high']:+.2f}]{se}"


def r(e):  # ratio
    if not isinstance(e, dict) or "estimate" not in e:
        return "-"
    se = f" (SE {e['se']:.2f})" if e.get("se") is not None else ""
    return f"{e['estimate']:.2f} [{e['ci_low']:.2f}, {e['ci_high']:.2f}]{se}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines + [""]


NAMES = {"base": "base (e-base:base)", "released": "released masks (e-authors:authors)", "dt": "DT (dt-n0d0)",
         "fft": "FFT (fft-lr3e-6-d0)", "dt_shufq": "DT shuffled (dt-shufq)", "fft_shufq": "FFT shuffled (fft-shufq)"}
v = raw["validation"]
L = ["# Numbers for the merge: all 3,014 test questions vs without the team's 96 duplicates", ""]
L += [f"Generated by `compute.py` and `make_md.py` (this folder) from second_pipeline/ (records under "
      f"`$DL3_RESULTS/runs`). {raw['settings']['metric']}. Bootstrap: {raw['settings']['bootstrap']}. "
      "Each cell: estimate [95% percentile interval] (SE = sd of the bootstrap distribution). Differences are paired "
      "on the same questions. **all** = 3,014 questions; **nodup** = 2,918 questions (without the 96); "
      "the macro mean is still over the 14 categories. 'pub. w/o 92' = our published value without our 92 repeats "
      "(context only, a different exclusion set). Machine-readable: `numbers.json`; the 96 keys: `dups96.json`.", ""]

L += ["## 1. The 96 duplicates (reproduced and validated)", ""]
L += [f"- Rule: same category; question text and right answer (`options[answer_index]`) equal after lowercasing, "
      f"removing ASCII punctuation (`string.punctuation`) and collapsing whitespace "
      f"(`' '.join(s.lower().translate(str.maketrans('', '', string.punctuation)).split())`). "
      f"Variants giving exactly 96 = 46/46/3/1 (all the same set): {', '.join(dups['variants_matching_96'])}. "
      "Without collapsing whitespace: 95 (physics 2: one test question has a space before a full stop); "
      "without stripping at all: 41; alphanumerics only: 100.",
      f"- Count: {dups['n']} ({', '.join(f'{t} {c}' for t, c in dups['per_task'].items())}); "
      f"contains all 92 of our repeats: {dups['checks']['contains_all_92_repeats']}. The 4 extra: business "
      "test_idx 47 (answer '(a) .15, (b) .148, (c) .1' vs '(a) .15 (b) .148 (c) .1'), physics 13 "
      "('de-excitation.' vs 'de-excitation'), physics 50 ('transverse waves' vs 'transverse waves.'), physics 324 "
      "(question '0.6c .' vs '0.6c.').", ""]
rows = [["base plain macro, all", "10.32", f"{v['dups96_values']['base_plain_macro_all']:.2f}"],
        ["base plain macro, without the 96", "10.24", f"{v['dups96_values']['base_plain_macro_nodup']:.2f}"],
        ["base on the 96 (pooled)", "11.5% (11/96)",
         f"{v['on_96_plain']['base']['correct']}/96 = {v['on_96_plain']['base']['pooled_pct']:.2f}%"],
        ["released masks on the 96 (pooled)", "88.5% (85/96)",
         f"{v['on_96_plain']['released']['correct']}/96 = {v['on_96_plain']['released']['pooled_pct']:.2f}%"],
        ["released masks macro, without the 96", "about 17.3", f"{v['dups96_values']['authors_plain_macro_nodup']:.2f}"],
        ["the 92 repeats inside the 96", "all 92", str(dups['checks']['contains_all_92_repeats'])]]
L += table(["check", "team / expected", "ours"], rows)
L += ["Correct answers on the 96 (plain scoring; extra): " + "; ".join(
    f"{NAMES[k].split(' (')[0]} {x['correct']}/96 ({', '.join(f'{t} {c[0]}/{c[1]}' for t, c in x['per_task'].items())})"
    for k, x in v["on_96_plain"].items()) + ".", ""]

pc, tc = raw["published_check"], out["text_checks"]
L += ["## 2. 'all' values against the published ones", "",
      f"- `figures/data/report_numbers.json`: {pc['n_checked']} quantities checked (estimate, SE, CI ends; "
      f"tolerance {pc['tolerance']}): **{pc['n_mismatches']} mismatches**.",
      f"- `report/sections/results.tex` (printed values, Table 1, Table 2 and the text of Section 5): "
      f"{tc['n_checked']} checked: **{tc['n_mismatches']} mismatches**"
      + ("." if not text_mismatches else ": " + "; ".join(
          f"{m['quantity']}: tex '{m['tex']}' vs ours '{m['ours']}'" for m in text_mismatches)), ""]



def sign(e):
    return "above 0" if e["ci_low"] > 0 else ("below 0" if e["ci_high"] < 0 else "includes 0")


def differences(prefix, node):
    """Yield (label, all, nodup) of every all/nodup pair of differences under ``node`` (not accuracies, not ratios)."""
    if isinstance(node, dict) and "all" in node and "nodup" in node and isinstance(node["all"], dict):
        yield prefix, node["all"], node["nodup"]
        return
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("accuracy", "B1b_bos_share_of_gain") or key.endswith("_share_of_dt_gain") \
                    or key.endswith("_share_of_fft_gain"):
                continue
            yield from differences(f"{prefix}/{key}", value)


changes = []
for section in ("B", "D", "E_extra"):
    for label, x, y in differences(section, raw[section]):
        if "estimate" in x and "estimate" in y and sign(x) != sign(y):
            changes.append((label, x, y))
for which_label, key in (("C own minus others (macro)", "own_minus_others_macro"),
                         ("C others minus base (macro)", "others_minus_base_macro")):
    x, y = raw["C"]["all"][key], raw["C"]["nodup"][key]
    if sign(x) != sign(y):
        changes.append((which_label, x, y))
for t in raw["C"]["all"]["per_category_own_minus_others"]:
    x, y = raw["C"]["all"]["per_category_own_minus_others"][t], raw["C"]["nodup"]["per_category_own_minus_others"][t]
    if sign(x) != sign(y):
        changes.append((f"C own minus others, {t}", x, y))
L += ["## 3. Where leaving out the 96 changes a conclusion", "",
      "Differences whose 95% interval moves across 0 (above 0 / below 0 / includes 0) between all and nodup:", ""]
L += table(["quantity", "all", "nodup"], [[label, f"{d(x)}: {sign(x)}", f"{d(y)}: {sign(y)}"]
                                         for label, x, y in changes])
out["sign_changes_all_vs_nodup"] = [{"quantity": label, "all": x, "nodup": y, "all_sign": sign(x),
                                     "nodup_sign": sign(y)} for label, x, y in changes]
with open(OUT / "numbers.json", "w") as f:
    json.dump(out, f, indent=1)

L += ["## A. Accuracy (macro %, 95% CI, SE)", ""]
rows = []
for name, block in raw["A"]["accuracy"].items():
    for sc in ("plain", "bos", "option_only", "pmi", "pmi_token"):
        e = block[sc]
        if isinstance(e, str):
            rows.append([NAMES[name], sc, "no records", "no records", "-", "-"])
            continue
        rows.append([NAMES[name], sc, a(e["all"]), a(e["nodup"]),
                     f"{e['nodup']['estimate'] - e['all']['estimate']:+.2f}",
                     f"{e['published_without_92_repeats']['estimate']:.2f}"
                     if e.get("published_without_92_repeats") else "-"])
L += table(["model", "scoring", "all", "nodup", "nodup - all", "pub. w/o 92"], rows)
rows = [[run, a(e["all"]), a(e["nodup"]), f"{e['nodup']['estimate'] - e['all']['estimate']:+.2f}",
         f"{e['published_without_92_repeats']['estimate']:.2f}" if e.get("published_without_92_repeats") else "-"]
        for run, e in raw["A"]["plain_other_runs"].items()]
L += ["Plain accuracy of the other runs:", ""]
L += table(["run", "all", "nodup", "nodup - all", "pub. w/o 92"], rows)

L += ["## B. Paired differences (points, 95% CI, SE)", ""]
rows = []


def brow(label, e, fmt=d):
    p92 = e.get("published_without_92_repeats")
    rows.append([label, fmt(e["all"]), fmt(e["nodup"]), fmt(p92) if p92 else "-"])


Bx = raw["B"]
brow("B1 base: BOS minus plain", Bx["B1_base_bos_minus_plain"])
for n in TRAINED:
    brow(f"B1b BOS share of the {NAMES[n].split(' (')[0]} gain = (base BOS - base) / (model - base) [extra]",
         Bx["B1b_bos_share_of_gain"][n], r)
for n in TRAINED:
    brow(f"B2 {NAMES[n]}: BOS minus plain", Bx["B2_model_bos_minus_plain"][n])
for n in TRAINED:
    brow(f"B3 {NAMES[n]} BOS minus base BOS", Bx["B3_bos_both_sides"][f"{n}_bos_minus_base_bos"])
brow("B3 DT BOS minus FFT BOS", Bx["B3_bos_both_sides"]["dt_bos_minus_fft_bos"])
brow("B3 released BOS minus FFT BOS [extra]", Bx["B3_bos_both_sides"]["released_bos_minus_fft_bos"])
for n in ("released", "dt", "fft", "dt_shufq", "fft_shufq"):
    brow(f"B4 {NAMES[n]}: option-only minus base option-only", Bx["B4_option_only_minus_base_option_only"][n])
for n in ("released", "dt", "fft", "dt_shufq", "fft_shufq"):
    brow(f"B5 {NAMES[n]}: PMI (sum) minus base PMI (sum)", Bx["B5_pmi_minus_base_pmi"][n])
for n in ("released", "dt", "fft", "dt_shufq", "fft_shufq"):
    brow(f"B5 {NAMES[n]}: PMI (token) minus base PMI (token)", Bx["B5_pmi_token_minus_base_pmi_token"][n])
brow("B6 dt-shufq minus base (plain)", Bx["B6_shuffled"]["dt_shufq_minus_base"])
brow("B6 fft-shufq minus base (plain)", Bx["B6_shuffled"]["fft_shufq_minus_base"])
brow("B6 ratio (dt-shufq - base) / (dt-n0d0 - base)", Bx["B6_shuffled"]["dt_shufq_share_of_dt_gain"], r)
brow("B6 ratio (fft-shufq - base) / (fft-lr3e-6-d0 - base)", Bx["B6_shuffled"]["fft_shufq_share_of_fft_gain"], r)
for n in TRAINED:
    brow(f"B7 {NAMES[n]} minus base (plain)", Bx["B7_plain_gain_over_base"][n])
brow("B7b DT minus FFT (plain) [extra]", Bx["B7b_dt_minus_fft_plain"])
for k, e in Bx["B8_seed_differences"].items():
    brow(f"B8 {k.replace('_minus_', ' minus ')} (plain)", e)
L += table(["quantity", "all", "nodup", "pub. w/o 92"], rows)
nonfinite = [(k, w, Bx[s][k][w]["n_nonfinite_resamples"]) for s in ("B1b_bos_share_of_gain", "B6_shuffled")
             for k in Bx[s] if "n_nonfinite_resamples" in Bx[s][k].get("all", {}) for w in ("all", "nodup")]
L += [f"Ratios: estimate = observed ratio; SE and interval from the ratio in each of the 10,000 resamples (non-finite "
      f"resamples dropped: {sum(x[2] for x in nonfinite)} in total). The published intervals of the ratios are the "
      "same percentile intervals (published without SE).", ""]

C = raw["C"]
L += ["## C. Category specificity (released masks, e-authors-transfer:authors: every mask on every category)", ""]
p92 = C["published_without_92_repeats"]
rows = [["own mask minus mean of the other 13 masks (macro over 14 categories)", d(C["all"]["own_minus_others_macro"]),
         d(C["nodup"]["own_minus_others_macro"]), d(p92["own_minus_others_macro"])],
        ["categories whose own-minus-others 95% CI is above 0 / below 0",
         f"{C['all']['n_categories_above_0']} / {C['all']['n_categories_below_0']} of 14",
         f"{C['nodup']['n_categories_above_0']} / {C['nodup']['n_categories_below_0']} of 14",
         f"{p92['n_categories_above_0']} / {p92['n_categories_below_0']} of 14"],
        ["other 13 masks minus the base model (macro)", d(C["all"]["others_minus_base_macro"]),
         d(C["nodup"]["others_minus_base_macro"]), d(p92["others_minus_base_macro"])],
        ["own mask accuracy (macro)", a(C["all"]["own_macro"]), a(C["nodup"]["own_macro"]), "-"],
        ["mean of the other 13 masks (macro)", a(C["all"]["others_macro"]), a(C["nodup"]["others_macro"]), "-"],
        ["base model (macro, same questions)", a(C["all"]["base_macro"]), a(C["nodup"]["base_macro"]), "-"]]
L += table(["quantity", "all", "nodup", "pub. w/o 92"], rows)
not_above = [t for t in C["all"]["per_category_own_minus_others"] if t not in C["nodup"]["categories_above_0"]]
L += [f"Categories above 0, all: {', '.join(C['all']['categories_above_0'])}. Nodup: "
      f"{', '.join(C['nodup']['categories_above_0'])} (not above 0 without the 96: {', '.join(not_above)}).", ""]
rows = [[t, d(C["all"]["per_category_own_minus_others"][t]), d(C["nodup"]["per_category_own_minus_others"][t]),
         f"{C['all']['per_category_others_minus_base'][t] + 0.0:+.2f}".replace("-0.00", "+0.00"),
         f"{C['nodup']['per_category_others_minus_base'][t] + 0.0:+.2f}".replace("-0.00", "+0.00")]
        for t in C["all"]["per_category_own_minus_others"]]
L += ["Per category: own mask minus the mean of the other 13 masks on that category (and the other masks minus the "
      "base model, no interval):", ""]
L += table(["category", "own - others, all", "own - others, nodup", "others - base, all", "others - base, nodup"],
           rows)

L += ["## D. Parts of the released masks (e-authors-parts)", ""]
PART_NAMES = {"core_only": "core only (the weights all 14 masks delete, k = 14)", "tail_only": "without the core", "half": "random half",
              "random_count": "random positions, same per-layer count"}
rows = []
for part, e in raw["D"].items():
    rows.append([PART_NAMES[part], "accuracy", a(e["accuracy"]["all"]), a(e["accuracy"]["nodup"])])
    rows.append([PART_NAMES[part], "minus base", d(e["minus_base"]["all"]), d(e["minus_base"]["nodup"])])
    rows.append([PART_NAMES[part], "minus full released masks", d(e["minus_released"]["all"]),
                 d(e["minus_released"]["nodup"])])
L += table(["part", "quantity", "all", "nodup"], rows)

E = raw["E_extra"]
L += ["## E (extra, for the Wanda prior / noise finding). Init variants and seed runs against dt-n0d0 and the base", ""]
VAR = {"dt-nonoise": "sigma = 0 (Wanda prior, no noise)", "dt-randpos": "sigma = 0, random positions",
       "dt-sigma0.005": "sigma = 0.005", "dt-sigma0.02": "sigma = 0.02", "dt-keepall": "sigma = 0, none deleted",
       "dt-sharp1000": "sharpness 1000 from the start", "dt-n1d0": "noise seed 1", "dt-n0d1": "data seed 1",
       "dt-n2d2": "noise and data seed 2"}
rows = []
for run, e in E["variants"].items():
    rows.append([f"{run} ({VAR[run]})", d(e["minus_dt_n0d0"]["all"]), d(e["minus_dt_n0d0"]["nodup"]),
                 d(e["gain_over_base"]["all"]), d(e["gain_over_base"]["nodup"])])
L += table(["run", "minus dt-n0d0, all", "minus dt-n0d0, nodup", "minus base, all", "minus base, nodup"], rows)
PRIOR = {"wanda_minus_random_positions_sigma0": "dt-nonoise minus dt-randpos (Wanda vs random start, sigma = 0)",
         "sigma0_minus_keep_all": "dt-nonoise minus dt-keepall (Wanda start vs nothing deleted, sigma = 0)",
         "paper_init_minus_sigma0": "dt-n0d0 minus dt-nonoise (noise sigma = 0.01 vs none)",
         "paper_init_minus_random_positions": "dt-n0d0 minus dt-randpos"}
rows = [[PRIOR[k], d(x["all"]), d(x["nodup"])] for k, x in E["wanda_prior"].items()]
L += table(["comparison (plain)", "all", "nodup"], rows)

(OUT / "numbers.md").write_text("\n".join(L))
print(f"text checks: {len(TEXT_CHECKS)}, mismatches {len(text_mismatches)}")
for m in text_mismatches:
    print("TEXT MISMATCH", m)
print("wrote", OUT / "numbers.md", OUT / "numbers.json")
