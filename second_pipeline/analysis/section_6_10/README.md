# Section 6.10 numbers (without the 96 duplicated test questions)

- `dups.py`: finds the 96 duplicates (same category, same question text and same right answer after lowercasing,
  removing punctuation and collapsing whitespace); writes `dups96.json`.
- `compute.py`: recomputes every Section 6.10 quantity on all 3,014 questions and without the 96, from the saved
  answers under `results/runs` (bootstrap: 10,000 resamples of questions within each category).
- `make_md.py`: writes `numbers.json` and `numbers.md`. Its check of the all-question values against the printed
  numbers of our earlier draft report needs that report's `results.tex`, which is not part of this repository.

Run from `second_pipeline/` with `PYTHONPATH=src:third_party/deleting_weights/src:. DL3_RESULTS=results` (and
`DL3_DATA` set to the MMLU-Pro data folder, see the main README). `numbers.md` is the result that Section 6.10 quotes.
