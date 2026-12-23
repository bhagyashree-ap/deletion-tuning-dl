"""Reproduce the team report's 96 'duplicates' on the authors' seed-0 split and validate them.

Definition (team report, verbatim): "A test question counts as a duplicate if a training question of the same category
has the same text and the same right answer after lowercasing and removing punctuation."

Tries several normalisation variants; picks the one giving exactly 96 (health 46, law 46, physics 3, business 1);
validates against the team's checks; writes dups96.json (keys as (eval_task, test_idx), the keys of the records).
Run from second_pipeline/ with PYTHONPATH=src:third_party/deleting_weights/src:.
"""

import json
import re
import string
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from analysis import questions, records
from dmask import paths

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def v_ascii_punct(s):  # lowercase + remove ASCII punctuation, nothing else
    return s.lower().translate(PUNCT_TABLE)


def v_ascii_punct_strip(s):
    return s.lower().translate(PUNCT_TABLE).strip()


def v_ascii_punct_ws(s):  # + collapse whitespace
    return " ".join(s.lower().translate(PUNCT_TABLE).split())


def v_regex_word(s):  # remove anything not \w or whitespace (unicode-aware), no ws handling
    return re.sub(r"[^\w\s]", "", s.lower())


def v_regex_word_strip(s):
    return re.sub(r"[^\w\s]", "", s.lower()).strip()


def v_regex_word_ws(s):
    return " ".join(re.sub(r"[^\w\s]", "", s.lower()).split())


def v_unicode_punct_ws(s):  # remove unicode punctuation categories P*, collapse ws
    return " ".join("".join(ch for ch in s.lower() if not unicodedata.category(ch).startswith("P")).split())


def v_unicode_punct_sym_ws(s):  # remove unicode P* and S* categories, collapse ws
    return " ".join("".join(ch for ch in s.lower() if not unicodedata.category(ch)[0] in "PS").split())


def v_alnum_only(s):  # keep only alphanumerics (drops whitespace too)
    return "".join(ch for ch in s.lower() if ch.isalnum())


VARIANTS = {
    "ascii_punct": v_ascii_punct,
    "ascii_punct_strip": v_ascii_punct_strip,
    "ascii_punct_collapse_ws": v_ascii_punct_ws,
    "regex_nonword": v_regex_word,
    "regex_nonword_strip": v_regex_word_strip,
    "regex_nonword_collapse_ws": v_regex_word_ws,
    "unicode_punct_collapse_ws": v_unicode_punct_ws,
    "unicode_punct_symbols_collapse_ws": v_unicode_punct_sym_ws,
    "alnum_only": v_alnum_only,
}
TARGET = {"health": 46, "law": 46, "physics": 3, "business": 1}


def find(split, norm, need_answer=True):
    """Return [(task, task_index, test_idx, question_id, train ids)] of test questions with a same-category training
    twin (normalised question equal, and normalised right answer equal when need_answer)."""
    out = []
    for task, (test, train) in split.items():
        by_q = {}
        for row in train:
            by_q.setdefault(norm(row["question"]), []).append(row)
        for test_idx, row in enumerate(test):
            twins = by_q.get(norm(row["question"]), [])
            if need_answer:
                answer = norm(row["options"][row["answer_index"]])
                twins = [t for t in twins if norm(t["options"][t["answer_index"]]) == answer]
            if twins:
                out.append((task, paths.task_index(task), test_idx, row["question_id"],
                            [t["question_id"] for t in twins]))
    return out


def main():
    rows = questions.read_rows()
    split = questions.split(rows, 0)
    n_test = sum(len(test) for test, _ in split.values())
    repeats92 = set(map(tuple, questions.repeated_test_keys("repeats").to_frame().to_numpy().tolist()))
    print(f"test questions: {n_test}; repeats (92): {len(repeats92)}")
    results = {}
    for name, norm in VARIANTS.items():
        found = find(split, norm)
        counts = Counter(t for t, *_ in found)
        keys = {(ti, idx) for _, ti, idx, _, _ in found}
        qonly = find(split, norm, need_answer=False)
        results[name] = {"n": len(found), "per_task": dict(counts), "contains_92": repeats92 <= keys,
                         "n_question_only": len(qonly), "found": found}
        print(f"{name:36s} n={len(found):3d} {dict(sorted(counts.items()))} contains92={repeats92 <= keys} "
              f"(question text only: {len(qonly)})")
    matching = [name for name, r in results.items() if r["n"] == 96 and r["per_task"] == TARGET]
    print("variants giving exactly 96 with 46/46/3/1:", matching)
    # do all matching variants give the same set?
    sets = {name: frozenset((ti, idx) for _, ti, idx, _, _ in results[name]["found"]) for name in matching}
    distinct = set(sets.values())
    print("distinct sets among matching variants:", len(distinct))
    chosen = "ascii_punct_collapse_ws" if "ascii_punct_collapse_ws" in matching else (matching[0] if matching else None)
    if chosen is None:
        raise SystemExit("no variant reproduces 96 (46/46/3/1)")
    found = results[chosen]["found"]
    keys = sorted((ti, idx) for _, ti, idx, _, _ in found)
    key_index = pd.MultiIndex.from_tuples(keys, names=["eval_task", "test_idx"])

    # the extra questions beyond the 92 repeats: show them
    extra = [f for f in found if (f[1], f[2]) not in repeats92]
    by_id = {r["question_id"]: r for r in rows}
    extra_info = []
    for task, ti, idx, qid, twins in extra:
        test_row = by_id[qid]
        twin = by_id[twins[0]]
        extra_info.append({"task": task, "eval_task": ti, "test_idx": idx, "question_id": qid,
                           "train_question_ids": twins,
                           "test_question": test_row["question"][:300],
                           "train_question": twin["question"][:300],
                           "test_answer": test_row["options"][test_row["answer_index"]],
                           "train_answer": twin["options"][twin["answer_index"]]})

    # validation with the records
    base_all = records.scored("e-base:base", "plain")
    auth_all = records.scored("e-authors:authors", "plain")
    base_nodup = records.scored("e-base:base", "plain", exclude=key_index)
    auth_nodup = records.scored("e-authors:authors", "plain", exclude=key_index)

    def on_set(ch):
        own = records.own(ch)
        idx = pd.MultiIndex.from_arrays([own["eval_task"].astype(int), own["test_idx"].astype(int)])
        sub = own[idx.isin(key_index)]
        return int(sub["correct"].sum()), len(sub)

    validation = {
        "base_plain_macro_all": records.macro(records.task_accuracy(base_all)),
        "base_plain_macro_nodup": records.macro(records.task_accuracy(base_nodup)),
        "authors_plain_macro_all": records.macro(records.task_accuracy(auth_all)),
        "authors_plain_macro_nodup": records.macro(records.task_accuracy(auth_nodup)),
        "base_correct_on_96": on_set(base_all),
        "authors_correct_on_96": on_set(auth_all),
        "n_questions_nodup": len(records.own(base_nodup)),
    }
    expected = {"base_plain_macro_all": 10.32, "base_plain_macro_nodup": 10.24, "authors_plain_macro_nodup": 17.3,
                "base_correct_on_96": [11, 96], "authors_correct_on_96": [85, 96]}
    print("validation:", json.dumps(validation, indent=1))
    checks = {
        "base_all_10.32": round(validation["base_plain_macro_all"], 2) == 10.32,
        "base_nodup_10.24": round(validation["base_plain_macro_nodup"], 2) == 10.24,
        "authors_nodup_about_17.3": abs(validation["authors_plain_macro_nodup"] - 17.3) < 0.05,
        "base_11_of_96": tuple(validation["base_correct_on_96"]) == (11, 96),
        "authors_85_of_96": tuple(validation["authors_correct_on_96"]) == (85, 96),
        "contains_all_92_repeats": repeats92 <= set(keys),
        "n_96": len(keys) == 96,
        "per_task_46_46_3_1": dict(Counter(t for t, *_ in found)) == TARGET,
    }
    print("checks:", checks)
    out = {
        "definition": ("A test question counts as a duplicate if a training question of the same category has the same "
                       "text and the same right answer after lowercasing and removing punctuation (team report)."),
        "normalisation_used": chosen,
        "normalisation_code": {
            "ascii_punct_collapse_ws": "' '.join(s.lower().translate(str.maketrans('', '', string.punctuation)).split())"
        }.get(chosen, chosen),
        "right_answer": "options[answer_index] (the dataset's answer)",
        "split": "authors' seed-0 split (analysis.questions.split, same as dmask.data.build_splits)",
        "key_format": "[eval_task (task index in dmask.paths.TASKS), test_idx (position in the category's test list)]",
        "n": len(keys),
        "per_task": dict(sorted(Counter(t for t, *_ in found).items())),
        "keys": [list(k) for k in keys],
        "question_ids": sorted(qid for *_, qid, _ in found),
        "variants_tried": {name: {k: v for k, v in r.items() if k != "found"} for name, r in results.items()},
        "variants_matching_96": matching,
        "matching_variants_give_same_set": len(distinct) == 1,
        "extra_beyond_92_repeats": extra_info,
        "validation": validation,
        "validation_expected": expected,
        "checks": checks,
    }
    with open(OUT / "dups96.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"wrote {OUT / 'dups96.json'}")


if __name__ == "__main__":
    main()
