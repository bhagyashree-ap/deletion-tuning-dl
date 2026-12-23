"""Numbers for merging our findings into the team report: every quantity on all 3,014 test questions ('all') and
without the team report's 96 duplicates ('nodup'), with the repository's within-category bootstrap (10,000
resamples, seed 0), and a check of the 'all' values against the published ones (figures/data/report_numbers.json).

    cd second_pipeline && PYTHONDONTWRITEBYTECODE=1 DL3_DATA=<MMLU-Pro data dir> \
        DL3_RESULTS=results PYTHONPATH=src:third_party/deleting_weights/src:. \
        python3 <this file> <output folder>

Reads <output folder>/dups96.json (from dups.py); writes <output folder>/numbers_raw.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIGURE_DATA_DIR, records, review, stats
from analysis import report_numbers as rn
from dmask import paths

OUT = Path(sys.argv[1])
BASE, AUTHORS, DT, FFT = rn.BASE, rn.AUTHORS, rn.DT, rn.FFT
TRANSFER = "e-authors-transfer:authors"
MODELS = {"base": BASE, "released": AUTHORS, "dt": DT, "fft": FFT, "dt_shufq": "dt-shufq", "fft_shufq": "fft-shufq"}
TRAINED = ("released", "dt", "fft")
SCORINGS = ("plain", "bos", "option_only", "pmi", "pmi_token")
EXTRA_PLAIN = ("dt-n1d0", "dt-n0d1", "dt-n2d2", "fft-lr3e-6-d1", "fft-lr3e-6-d2", "dt-nonoise", "dt-randpos",
               "dt-keepall", "dt-sigma0.005", "dt-sigma0.02", "dt-sharp1000")
PARTS = ("core_only", "tail_only", "half", "random_count")
PUB_LABEL = {"released": "authors_masks", "dt": "dt_n0d0", "fft": "fft_lr3e-6_d0"}
KEEP = ("estimate", "se", "ci_low", "ci_high", "n_questions")
TOL = 1e-9

PUB = json.load(open(FIGURE_DATA_DIR / "report_numbers.json"))
dups = json.load(open(OUT / "dups96.json"))
DUP_KEYS = pd.MultiIndex.from_tuples([tuple(k) for k in dups["keys"]], names=["eval_task", "test_idx"])
assert len(DUP_KEYS) == 96

N = {"all": rn.Numbers(exclude=None), "nodup": rn.Numbers(exclude=DUP_KEYS)}
MISMATCHES: list[dict] = []
CHECKED: list[str] = []


def get(d, *path):
    """Return d[path...] or None."""
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def slim(entry: dict | None, extra=()) -> dict | None:
    """Keep estimate, se, ci_low, ci_high, n_questions (and ``extra`` keys) of an interval entry."""
    if entry is None:
        return None
    if "missing" in entry:
        return {"missing": entry["missing"]}
    out = {k: entry[k] for k in (*KEEP, *extra) if k in entry}
    if "estimate" not in out and "macro" in entry:
        out["estimate"] = entry["macro"]
    return out


def compare(label: str, mine: dict | None, published: dict | None, keys=("estimate", "se", "ci_low", "ci_high")):
    """Record a check of an 'all' value against the published one (None published: nothing to check)."""
    if published is None or mine is None:
        return None
    pub = dict(published)
    if "estimate" not in pub:
        for alt in ("macro", "fraction"):
            if alt in pub:
                pub["estimate"] = pub[alt]
                break
    diffs = {}
    for key in keys:
        if key in pub and key in mine and pub[key] is not None:
            if abs(float(mine[key]) - float(pub[key])) > TOL:
                diffs[key] = {"mine": mine[key], "published": pub[key]}
    CHECKED.append(label)
    if diffs:
        MISMATCHES.append({"quantity": label, "differences": diffs})
    return not diffs


def item(label, fn, pub_all=None, pub_without92=None, extra=()):
    """Compute fn(numbers) on both question sets; compare 'all' with the published value."""
    out = {which: slim(fn(n), extra) for which, n in N.items()}
    if pub_all is not None:
        out["published_all"] = slim(pub_all, extra)
        out["matches_published"] = compare(label, out["all"], pub_all)
    if pub_without92 is not None:
        out["published_without_92_repeats"] = slim(pub_without92, extra)
    return out


def ratio_item(label, part, full, base, pub_all=None, pub_without92=None):
    """(part - base) / (full - base) with the per-resample ratio's SE and percentile interval (as gain_fraction)."""
    out = {}
    for which, n in N.items():
        boot = records.bootstrap_arms({"base": n.choices(base), "part": n.choices(part), "full": n.choices(full)},
                                      n_boot=n.n_boot, seed=n.seed)
        obs, draws = boot["observed"], boot["boot"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (draws[:, 1] - draws[:, 0]) / (draws[:, 2] - draws[:, 0])
        finite = ratios[np.isfinite(ratios)]
        out[which] = {"estimate": (obs["part"] - obs["base"]) / (obs["full"] - obs["base"]),
                      "se": float(np.std(finite, ddof=1)), "ci_low": float(np.percentile(finite, 2.5)),
                      "ci_high": float(np.percentile(finite, 97.5)), "n_questions": boot["n_questions"],
                      "part_gain": obs["part"] - obs["base"], "full_gain": obs["full"] - obs["base"],
                      "n_nonfinite_resamples": int(len(ratios) - len(finite))}
    if pub_all is not None:
        out["published_all"] = {"estimate": pub_all["fraction"], "ci_low": pub_all["ci_low"],
                                "ci_high": pub_all["ci_high"]}
        out["matches_published"] = compare(label, out["all"], out["published_all"], ("estimate", "ci_low", "ci_high"))
    if pub_without92 is not None:
        out["published_without_92_repeats"] = {"estimate": pub_without92["fraction"],
                                               "ci_low": pub_without92["ci_low"], "ci_high": pub_without92["ci_high"]}
    return out


def on_set_counts(n: rn.Numbers, source: str, scoring: str = "plain") -> dict:
    """Correct answers on the 96 duplicates (pooled and per category), from all-question choices."""
    ch = records.own(n.records((source, scoring)))
    index = pd.MultiIndex.from_arrays([ch["eval_task"].astype(int), ch["test_idx"].astype(int)])
    sub = ch[index.isin(DUP_KEYS)]
    per = sub.groupby("eval_task")["correct"].agg(["sum", "size"])
    return {"correct": int(sub["correct"].sum()), "n": len(sub),
            "pooled_pct": float(100 * sub["correct"].mean()),
            "per_task": {paths.TASKS[int(t)]: [int(r["sum"]), int(r["size"])] for t, r in per.iterrows()}}


def main():
    t0 = time.time()
    res: dict = {"settings": {
        "metric": "macro mean of the 14 per-category accuracies (%); choices by the authors' rule",
        "bootstrap": f"{stats.N_BOOT:,} resamples of questions within each category, seed 0 (analysis.stats; "
                     "category c draws from default_rng([0, c])); paired: every arm on the same resampled questions",
        "se": "sample sd (ddof=1) of the bootstrap distribution", "ci": "95% percentile interval",
        "all": "all 3,014 test questions of the authors' seed-0 split",
        "nodup": "without the team report's 96 duplicates (2,918 questions; dups96.json)",
        "published": "figures/data/report_numbers.json (generated at the repository's HEAD from the same records)",
        "published_without_92_repeats": "our published values without our 92 repeats (context only)",
        "runs_root": str(rn.runs_root()),
    }}
    pub_acc = lambda src, sc: get(PUB, "accuracy", "sources", src, "scorings", sc)  # noqa: E731
    w = get(PUB, "repeats", "without")
    rv = PUB["review"]

    # ------------------------------------------------------------------ validation of the 96
    res["validation"] = {"dups96_checks": dups["checks"], "dups96_values": dups["validation"],
                         "normalisation": dups["normalisation_used"],
                         "variants_matching_96": dups["variants_matching_96"],
                         "on_96_plain": {name: on_set_counts(N["all"], src) for name, src in MODELS.items()}}

    # ------------------------------------------------------------------ A. accuracies
    A: dict = {"accuracy": {}, "plain_other_runs": {}}
    pub_w92_acc = {"base": get(w, "P1", "base"), "released": get(w, "P1", "authors_masks"),
                   "dt": get(w, "P1", "dt_n0d0"), "fft": get(w, "P1", "fft_lr3e-6_d0")}
    for name, src in MODELS.items():
        A["accuracy"][name] = {"source": src}
        for sc in SCORINGS:
            if N["all"].records((src, sc)) is None:
                A["accuracy"][name][sc] = "not available (no records)"
                continue
            p92 = pub_w92_acc.get(name) if sc == "plain" else None
            if name in ("dt_shufq", "fft_shufq"):
                p92 = get(rv, "scorings", "models", src, sc, "without_repeats", "accuracy")
            A["accuracy"][name][sc] = item(f"A {name} {sc}", lambda n, s=src, c=sc: n.macro((s, c)),
                                           pub_acc(src, sc), p92)
    for run in EXTRA_PLAIN:
        p92 = (get(rv, "dt_seeds", "without_repeats", "accuracy", run)
               or get(rv, "fft_seeds", "without_repeats", "accuracy", run))
        A["plain_other_runs"][run] = item(f"A {run} plain", lambda n, s=run: n.macro(s), pub_acc(run, "plain"), p92)
    res["A"] = A
    print(f"A done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ B. paired differences
    B: dict = {}
    B["B1_base_bos_minus_plain"] = item("B1 base bos - plain", lambda n: n.difference((BASE, "bos"), BASE),
                                        get(PUB, "predictions", "P2", "bos_effect_on_base"),
                                        get(w, "P2", "bos_effect_on_base"))
    B["B2_model_bos_minus_plain"] = {
        name: item(f"B2 {name} bos - plain", lambda n, s=MODELS[name]: n.difference((s, "bos"), s),
                   get(rv, "bos_effects", "effects", PUB_LABEL[name])) for name in TRAINED}
    B["B3_bos_both_sides"] = {
        f"{name}_bos_minus_base_bos": item(f"B3 {name} bos - base bos",
                                           lambda n, s=MODELS[name]: n.difference((s, "bos"), (BASE, "bos")),
                                           get(PUB, "predictions", "P2", f"{PUB_LABEL[name]}_gain_with_bos"),
                                           get(w, "P2", f"{PUB_LABEL[name]}_gain_with_bos"))
        for name in TRAINED}
    B["B3_bos_both_sides"]["dt_bos_minus_fft_bos"] = item(
        "B3 dt bos - fft bos", lambda n: n.difference((DT, "bos"), (FFT, "bos")),
        get(rv, "bos_effects", "between", "dt_n0d0_minus_fft"))
    B["B3_bos_both_sides"]["released_bos_minus_fft_bos"] = item(  # extra (published in review)
        "B3 released bos - fft bos", lambda n: n.difference((AUTHORS, "bos"), (FFT, "bos")),
        get(rv, "bos_effects", "between", "authors_masks_minus_fft"))
    B["B1b_bos_share_of_gain"] = {  # extra: P2's share (base bos - base) / (model - base)
        name: ratio_item(f"B1b BOS share of {name} gain", (BASE, "bos"), MODELS[name], BASE,
                         get(PUB, "predictions", "P2", f"bos_share_of_{PUB_LABEL[name]}_gain"),
                         get(w, "P2", f"bos_share_of_{PUB_LABEL[name]}_gain")) for name in TRAINED}
    print(f"B1-B3 done {time.time() - t0:.0f}s", flush=True)

    def scored_gain(name, sc):
        src = MODELS[name]
        if name in PUB_LABEL:
            pub_all = get(PUB, "predictions", "P3", PUB_LABEL[name], f"gain_{sc}")
            pub_92 = get(w, "P3", PUB_LABEL[name], f"gain_{sc}")
        else:
            pub_all = get(rv, "scorings", "models", src, sc, "all", "minus_base")
            pub_92 = get(rv, "scorings", "models", src, sc, "without_repeats", "minus_base")
        return item(f"B {name} {sc} - base {sc}", lambda n: n.difference((src, sc), (BASE, sc)), pub_all, pub_92)

    names5 = ("released", "dt", "fft", "dt_shufq", "fft_shufq")
    B["B4_option_only_minus_base_option_only"] = {name: scored_gain(name, "option_only") for name in names5}
    B["B5_pmi_minus_base_pmi"] = {name: scored_gain(name, "pmi") for name in names5}
    B["B5_pmi_token_minus_base_pmi_token"] = {name: scored_gain(name, "pmi_token") for name in names5}
    print(f"B4-B5 done {time.time() - t0:.0f}s", flush=True)
    B["B6_shuffled"] = {
        "dt_shufq_minus_base": item("B6 dt-shufq - base", lambda n: n.difference("dt-shufq", BASE),
                                    get(PUB, "runs", "dt-shufq", "gain"),
                                    get(rv, "scorings", "models", "dt-shufq", "plain", "without_repeats",
                                        "minus_base")),
        "fft_shufq_minus_base": item("B6 fft-shufq - base", lambda n: n.difference("fft-shufq", BASE),
                                     get(PUB, "runs", "fft-shufq", "gain"),
                                     get(rv, "scorings", "models", "fft-shufq", "plain", "without_repeats",
                                         "minus_base")),
        "dt_shufq_share_of_dt_gain": ratio_item("B6 dt-shufq share of DT gain", "dt-shufq", DT, BASE,
                                                get(PUB, "predictions", "P3", "shufq_share_of_dt_gain"),
                                                get(w, "P3", "shufq_share_of_dt_gain")),
        "fft_shufq_share_of_fft_gain": ratio_item("B6 fft-shufq share of FFT gain", "fft-shufq", FFT, BASE,
                                                  get(PUB, "predictions", "P3", "shufq_share_of_fft_gain"),
                                                  get(w, "P3", "shufq_share_of_fft_gain")),
    }
    B["B7_plain_gain_over_base"] = {
        name: item(f"B7 {name} - base (plain)", lambda n, s=MODELS[name]: n.difference(s, BASE),
                   get(PUB, "runs", MODELS[name], "gain"), get(w, "P3", PUB_LABEL[name], "overall"))
        for name in TRAINED}
    B["B7b_dt_minus_fft_plain"] = item(  # extra: DT - FFT (plain), P7
        "B7b dt - fft (plain)", lambda n: n.difference(DT, FFT),
        get(PUB, "predictions", "P7", "dt_minus_fft_lr3e-6"), get(w, "P7", "dt_minus_fft_lr3e-6"))
    B["B8_seed_differences"] = {
        f"{run}_minus_dt-n0d0": item(f"B8 {run} - dt-n0d0", lambda n, r=run: n.difference(r, DT),
                                     get(rv, "dt_seeds", "all", "minus_reference", run),
                                     get(rv, "dt_seeds", "without_repeats", "minus_reference", run))
        for run in ("dt-n1d0", "dt-n0d1")}
    res["B"] = B
    print(f"B done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ C. category specificity (transfer)
    C: dict = {}
    pub_p4 = {"all": get(PUB, "predictions", "P4"), "without92": get(w, "P4")}
    for which, n in N.items():
        summary = records.transfer_summary(n.choices(TRANSFER), n_boot=n.n_boot, seed=n.seed)
        om = review.other_masks(n)
        by_task = {t: slim(v) for t, v in summary["by_eval_task"].items()}
        above = [t for t, v in summary["by_eval_task"].items() if v["ci_low"] > 0]
        below = [t for t, v in summary["by_eval_task"].items() if v["ci_high"] < 0]
        C[which] = {
            "own_minus_others_macro": slim(summary["overall"]),
            "own_minus_others_macro_check_other_masks": slim(om["own_minus_others"]),
            "n_categories_above_0": len(above), "n_categories_below_0": len(below),
            "categories_above_0": above, "categories_below_0": below,
            "others_minus_base_macro": slim(om["others_minus_base"]),
            "own_macro": slim(om["own"]), "others_macro": slim(om["others"]), "base_macro": slim(om["base"]),
            "diagonal_mean": summary["diagonal_mean"], "off_diagonal_mean": summary["off_diagonal_mean"],
            "per_category_own_minus_others": by_task,
            "per_category_others_minus_base": {t: v["others_minus_base"] for t, v in om["per_task"].items()},
            "n_questions": om["n_questions"],
        }
    # checks against the published all-question values
    C["matches_published"] = {
        "own_minus_others": compare("C own - others (macro)", C["all"]["own_minus_others_macro"],
                                    get(pub_p4["all"], "diagonal_minus_off_diagonal")),
        "others_minus_base": compare("C others - base (macro)", C["all"]["others_minus_base_macro"],
                                     get(rv, "other_masks", "all", "others_minus_base")),
        "per_category": all(compare(f"C own - others {t}", C["all"]["per_category_own_minus_others"][t],
                                    get(pub_p4["all"], "by_eval_task", t)) for t in paths.TASKS),
        "counts": (sorted(C["all"]["categories_above_0"]) == sorted(pub_p4["all"]["eval_tasks_above_0"])
                   and sorted(C["all"]["categories_below_0"]) == sorted(pub_p4["all"]["eval_tasks_below_0"])),
    }
    CHECKED.append("C counts above/below 0")
    if not C["matches_published"]["counts"]:
        MISMATCHES.append({"quantity": "C counts above/below 0",
                           "differences": {"mine": [C["all"]["categories_above_0"], C["all"]["categories_below_0"]],
                                           "published": [pub_p4["all"]["eval_tasks_above_0"],
                                                         pub_p4["all"]["eval_tasks_below_0"]]}})
    C["published_without_92_repeats"] = {
        "own_minus_others_macro": slim(get(pub_p4["without92"], "diagonal_minus_off_diagonal")),
        "n_categories_above_0": len(pub_p4["without92"]["eval_tasks_above_0"]),
        "n_categories_below_0": len(pub_p4["without92"]["eval_tasks_below_0"]),
        "others_minus_base_macro": slim(get(rv, "other_masks", "without_repeats", "others_minus_base")),
    }
    res["C"] = C
    print(f"C done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ D. parts of the released masks
    D: dict = {}
    p6 = get(PUB, "predictions", "P6")
    for part in PARTS:
        src = f"e-authors-parts:authors/{part}"
        D[part] = {
            "source": src,
            "accuracy": item(f"D {part} accuracy", lambda n, s=src: n.macro(s), pub_acc(src, "plain")),
            "minus_base": item(f"D {part} - base", lambda n, s=src: n.difference(s, BASE),
                               get(p6, f"{part}_minus_base")),
            "minus_released": item(f"D {part} - released", lambda n, s=src: n.difference(s, AUTHORS),
                                   get(p6, f"{part}_minus_authors_masks")),
        }
    res["D"] = D
    print(f"D done {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ E (extra). init variants, Wanda prior
    E: dict = {"variants": {}, "wanda_prior": {}}
    for run in (*rn.INIT_VARIANTS, *rn.SEED_RUNS):
        pub = (get(PUB, "variants", "init_variants", "A100", run) or get(PUB, "variants", "seed_runs", "A100", run))
        E["variants"][run] = {
            "minus_dt_n0d0": item(f"E {run} - dt-n0d0", lambda n, r=run: n.difference(r, DT),
                                  get(pub, "minus_dt_n0d0")),
            "gain_over_base": item(f"E {run} - base", lambda n, r=run: n.difference(r, BASE),
                                   get(pub, "gain_over_base")),
        }
    for key, a, b in (("wanda_minus_random_positions_sigma0", "dt-nonoise", "dt-randpos"),
                      ("sigma0_minus_keep_all", "dt-nonoise", "dt-keepall"),
                      ("paper_init_minus_sigma0", DT, "dt-nonoise"),
                      ("paper_init_minus_random_positions", DT, "dt-randpos")):
        E["wanda_prior"][key] = item(f"E {a} - {b}", lambda n, x=a, y=b: n.difference(x, y), get(p6, key))
    res["E_extra"] = E
    print(f"E done {time.time() - t0:.0f}s", flush=True)

    res["published_check"] = {"n_checked": len(CHECKED), "n_mismatches": len(MISMATCHES), "mismatches": MISMATCHES,
                              "checked": CHECKED, "tolerance": TOL}
    with open(OUT / "numbers_raw.json", "w") as f:
        json.dump(res, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(f"checked {len(CHECKED)}; mismatches {len(MISMATCHES)}")
    for m in MISMATCHES:
        print("MISMATCH", json.dumps(m))
    print(f"wrote {OUT / 'numbers_raw.json'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
