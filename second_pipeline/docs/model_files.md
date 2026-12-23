# Model, data and mask files: provenance and verification

What `python -m dmask.fetch` downloads, why each source was chosen, and the evidence that the bytes are the right
ones. Every pin (repo, commit, path, size, hashes) is in [`configs/pins.json`](../configs/pins.json);
`python -m dmask.check_setup --hash` re-checks everything offline. Checked on 2026-12-21 with the anonymous
Hugging Face API (no token), huggingface_hub 0.36.2 and transformers 4.52.4.

## Summary

| what | source (pinned commit) | identity checked against |
|---|---|---|
| `model/model.safetensors` | `unsloth/Llama-3.2-1B-Instruct` @ `5a8abab4` | Meta's LFS sha256, recovered from Meta's public file tree (below) |
| the 5 other model files | `alpindale/Llama-3.2-1B-Instruct` @ `f92201d8` | Meta's git blob ids (byte-identical) |
| `mmlu_pro/test.parquet` | `TIGER-Lab/MMLU-Pro` (dataset) @ `b189ec76` | sha256 of the copy used so far (`0e24a191...9ad8`) |
| `authors_masks/<task>/` (14 x 2 files) | `Jacklu0831/deletion-tuning-masks` @ `dfe80f9f` | the repo's LFS sha256 / git blob ids |

The model directory is byte-identical to the gated `meta-llama/Llama-3.2-1B-Instruct` at its current revision
`9213176726f574b556790deb65791e0c5aa438b6` (2024-10-24): all six files the code reads. No substitute was needed:
a byte-identical `tokenizer.json` exists on ungated mirrors.

One defect was found and fixed: the local copies of `authors_masks/other/config.json` and
`authors_masks/psychology/config.json` were not the authors' files but an HTTP error text saved by an earlier
download ("We had to rate limit your IP ..."). `fetch` replaced both with the verified files. The 14
`model.safetensors` mask files and the parquet were already correct, so statistics computed from them are unaffected.

## 1. Meta's files (gated repo, anonymous metadata)

`https://huggingface.co/api/models/meta-llama/Llama-3.2-1B-Instruct/tree/<rev>` answers without a token for the gated
repo: for every file it gives the size and the git blob id (`oid`, sha1 of `b"blob <size>\0" + content`). For the LFS
file `model.safetensors`, the content hash (`lfs.oid`) and `xetHash` are masked (`****`), but the oid of the LFS
*pointer* file and its size (135 bytes) are given. The commit history (`/commits/main`) answers 401.

| file | size (bytes) | Meta's git blob id | sha256 of the verified copy |
|---|---:|---|---|
| config.json | 877 | `3e3aaf51a035cb5092d9f6827a0dc074657ba88c` | `2febf68cea25bf4611be02b7536f2488a5ba523bb1134986e3610152abe74fdb` |
| generation_config.json | 189 | `75ae08310d6d23df373ee2644b497192b3cce6d8` | `88effbb63300dbbc7390143fbbdd9d9fa50587b37e8bfd16c8c90d4970a74a36` |
| special_tokens_map.json | 296 | `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec` |
| tokenizer.json | 9,085,657 | `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` |
| tokenizer_config.json | 54,528 | `4ff488a165e900e5129cda7c20ab32d568d2a475` | `9823dcfdc1121869029da45192238e85cf44f0b232a6d9dc20e4fe6f4242a14e` |
| model.safetensors | 2,471,645,608 | pointer `5daf23edd80cedb879a4a18e6049a19b2417a3f7` | `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f` |

**Weights.** A git-LFS pointer is the text `version https://git-lfs.github.com/spec/v1\noid sha256:<sha256>\nsize <size>\n`.
With sha256 `1ff795ff...8538f` and size 2,471,645,608 it is 135 bytes long and its git blob id is
`5daf23edd80cedb879a4a18e6049a19b2417a3f7`, exactly Meta's pointer oid. So Meta's `model.safetensors` has that sha256
(a different file would need a sha1 collision of the pointer). The same pointer oid appears in the trees of unsloth
and of every full mirror below, and the downloaded file has that sha256.

```python
import hashlib
pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (
    b"1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f", 2471645608)
assert len(pointer) == 135
assert hashlib.sha1(b"blob %d\0" % len(pointer) + pointer).hexdigest() == "5daf23edd80cedb879a4a18e6049a19b2417a3f7"
```

Meta's other files (README, LICENSE, `original/` with the PyTorch checkpoint and `tokenizer.model`) are not used by
Transformers or by our code and are not fetched.

## 2. Ungated mirrors with Meta's bytes

Search: `https://huggingface.co/api/models?search=Llama-3.2-1B-Instruct` (5,444 repos). The file trees of 147
candidates were compared with Meta's blob ids: the 53 non-GGUF repos among the 200 most downloaded results and the
94 repos named exactly like the original (`<owner>/Llama-3.2-1B-Instruct`, case variants, `Llama3.2-1B-Instruct`).

- **12 repos match Meta on all six files**: alpindale, ModelCloud (`Llama3.2-1B-Instruct`), positron-ai, kjarni-ai,
  fanherodev, mwdut, fvandepu, Tang8887 (`llama3.2-1B-Instruct`), aoiandroid, project-free-llama, vy22215, ou474747.
- Many more match on some files only: the weights (e.g. unsloth, unslothai, KingNish, osllmai-community) or the
  tokenizer files (e.g. the RedHatAI FP8 / w8a8 quantisations and mlx-community bf16 / 8bit: `tokenizer.json`,
  `tokenizer_config.json`, `special_tokens_map.json`; onnx-community q4f16: `tokenizer.json`,
  `generation_config.json`).

Chosen (all confirmed again with the tree at the pinned commit, then verified after download):

| role | repo @ commit | notes |
|---|---|---|
| weights, main | `unsloth/Llama-3.2-1B-Instruct` @ `5a8abab4a5d6f164389b1079fb721cfab8d7126c` | the most used ungated copy (about 250k downloads/month); its other files differ from Meta's (section 3) |
| other five files, main | `alpindale/Llama-3.2-1B-Instruct` @ `f92201d8185818a9d079b3b52efdab4b68bdd17f` | full copy made on release day (2024-09-25); the most downloaded full copy (about 6k/month) |
| fallback (all files) | `ModelCloud/Llama3.2-1B-Instruct` @ `bb3d2111f8e40d15ed5c1f821d36f40e2072f03c` | full copy of Meta's final revision (its README is also Meta's current one), 2024-11-28 |
| fallback (small files) | `positron-ai/Llama-3.2-1B-Instruct` @ `75cadb6bff2acae862f574a7bce238a8fdd9af34` | full copy, 2026 |
| fallback (weights) | alpindale, then ModelCloud, at the commits above | |

The mirror's reputation does not affect correctness (every byte is checked against Meta's own ids); it matters for
availability, hence the fallbacks, tried in order by `fetch` when a source fails or serves other bytes.

## 3. unsloth's other files (not used)

unsloth's `config.json` (894 B), `generation_config.json` (239 B), `tokenizer.json` (17,209,920 B, stored with LFS),
`tokenizer_config.json` (54,669 B), `special_tokens_map.json` (454 B) differ from Meta's. Compared with Meta's files
(transformers 4.52.4):

- Token ids are identical for every MMLU-Pro string: the delimiter `"\n"`, all 12,032 questions, all 113,990 options
  and all 113,990 `"{question}\n{option}"` strings (batch-encoded, exact comparison). Same vocabulary (128,256 tokens),
  same 256 added tokens (id, content, special flag), same chat template, same BOS (128000) and EOS (`<|eot_id|>`,
  128009) of the tokenizer.
- Differences: unsloth sets a pad token (`<|finetune_right_pad_id|>`, 128004) in `special_tokens_map.json`,
  `config.json` and `generation_config.json`, and `padding_side="left"` (Meta: no pad token, `"right"`);
  `config.json` has `eos_token_id` 128009 instead of `[128001, 128008, 128009]` and an extra `unsloth_fixed` key;
  `generation_config.json` adds `max_length` 131072. The forward-relevant config fields are equal
  (rope_scaling, rope_theta, rms_norm_eps, tie_word_embeddings, vocab_size, bos_token_id, torch_dtype, all sizes).
- So, with the authors' pad rule (pad = eos), unsloth's tokenizer files give the same model inputs as Meta's for
  everything in this project; the eos list only matters for generation, which the MMLU-Pro scoring does not use.

No MMLU-Pro question or option contains the text `<|`; a literal special-token string inside a text is parsed as
the special token (see the `<|begin_of_text|>` string in `configs/token_ids.json`).

## 4. MMLU-Pro test parquet

- `TIGER-Lab/MMLU-Pro`, `data/test-00000-of-00001.parquet`: 4,144,185 bytes, sha256
  `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`, equal to the local copy used so far.
- The head revision `b189ec765aa7ed75c8acfea42df31fdae71f97be` (2026-05-02) serves this file; it first appeared in
  `24ac2da5bb7c7b42ea1a984c6b535e35a73d30b3` (2026-01-19, "Upload dataset") and has not changed since. Pinned: the head.
- The previous version (`95f42cf8724c53413b8a5535f80c6c4e5381d40a`, 2026-01-14; 4,146,375 bytes, sha256
  `88bae2ff3b298bfaba228461d4ad4ee3033107329d2548ae3e3b27a34e6c0e2a`) has the same 12,032 rows in the same order with
  the same question ids, questions, answers, answer indices and categories, so the same seed-0 split. It differs only
  in the `options` of 480 rows: 495 options started with whitespace, which the 2026-01-19 version removes (new option
  = old option with leading whitespace stripped; e.g. `" The discrepancy ..."` became `"The discrepancy ..."`).
- **The old leading whitespace marked the correct answer.** Of the 495 affected options, 475 are the correct option
  of their question (475 of the 480 affected questions). Where exactly one option of a question started with
  whitespace (475 questions), it was the correct one in 470. In the seed-0 test split, 119 of the 3,014 questions are
  affected (122 options), and in all 119 the correct option is one of them; the other 361 affected questions are in
  the training split (356 of them with the correct option affected).
- The authors' code loads `TIGER-Lab/MMLU-Pro` without a revision, so they used the head at the time of their runs,
  which we do not know (their masks were uploaded on 2026-11-10). If they used the version before 2026-01-19, their
  training answers and test options carried this cue (a leading-space token after the `"\n"` delimiter) in about 4%
  of the questions; a model that learns it can pick the correct option of up to 119 test questions without knowing
  the answer. This can make the paper's numbers differ from ours, in either direction, and is relevant to the
  answer-prior question (P3). Our training runs use the current version only. We also evaluated the base model and the
  released masks on the old file (identified by dataset revision `95f42cf8`, `data/test-00000-of-00001.parquet` and
  the sha256 above; it is not in `configs/pins.json`, and README.md shows how to download and check it): on a T4, the
  masks score 18.88 there against 19.55 on the pinned file, and the base model 10.47 against 10.34
  (`e-*-oldpq-t4` in `figures/data/report_numbers.md`).
- Split check: `dmask.check_setup` rebuilds the seed-0 split with the authors' algorithm (per category,
  `random.seed(0); random.shuffle`, test = first ceil(25%)): 3,014 test / 9,018 train with the per-category counts of
  the paper's Table 9, and the test question ids match a pinned fingerprint. `tests/test_fetch.py` checks that this
  split equals the one built by the authors' own `sft_data.MMLUProSplits` (test lists in order, train sets).

## 5. The authors' masks

- `Jacklu0831/deletion-tuning-masks` is a model repo (the dataset URL answers 401). Pinned: head
  `dfe80f9fa54f34324e4dd64bea46521e30d930f0` (2026-11-12). The masks were added in `166a5e60` (2026-11-10, "Add
  Deletion Tuning masks"); the `sft/` tree id (`56f2ce3f9565a5d2d7e58959a40315731c85b870`) is the same in both
  commits, so the SFT masks have not changed since they were added.
- `sft/llama-3.2-1b-instruct-mmlu-pro/` holds 14 task folders (`computer_science` for "computer science"), each with
  `config.json` (241-244 B, git blob ids pinned) and `model.safetensors` (3.9-4.7 MB, LFS sha256 pinned).
  `fetch` flattens them to `authors_masks/<task_folder>/`.
- Local copies before fetch: all 14 `model.safetensors` and 12 `config.json` matched; `other/config.json` and
  `psychology/config.json` (both 191 bytes, identical) were an HF rate-limit message, replaced by fetch (243 and 242
  bytes, blob ids `0f0b2c0b...` and `fc81be07...`).
- `check_setup`: each mask decodes with the authors' `apply_mask.load_mask` into 16 `gate_proj` keep masks of shape
  [8192, 2048]; the decoded counts equal `total_params` / `zero_params` in its `config.json`; deleted fractions
  0.75%-0.98%.

## 6. Token ids (`configs/token_ids.json`)

Nine strings with their ids under Meta's tokenizer, exactly as `tokenizer(text)["input_ids"]` returns them (BOS 128000
first): the delimiter `"\n"` (`[128000, 198]`); a real question with `"\n"` and its correct option (question_id 70);
a real math question with digits and LaTeX (question_id 7863); a real question with a leading space and an em dash
(question_id 687); non-ASCII text (accents, curly quote, CJK, symbols); leading and trailing spaces; a literal
`<|begin_of_text|>` inside the text (encoded as 128000 in the middle); tab, CRLF and a double newline; the empty
string (`[128000]`). `check_setup` and the smoke test compare them with the tokenizer actually loaded.

## 7. Runs on the development machine (CPU, 2026-12-21)

- `python -m dmask.fetch --dest ~/dl3_data`: 6 model files downloaded (from the main sources), the two broken mask
  configs replaced, 27 files present and verified; `model/.complete` written; `FETCH OK`.
- `python -m dmask.check_setup --data ~/dl3_data --hash` (with `HF_HUB_OFFLINE=1`): all five checks PASS,
  `CHECK_SETUP OK` (15 s).

Not verified in these runs: `fetch` on NYU HPC (network access from the CPU node, the huggingface_hub version in the HPC
overlay reused from the team's earlier project, whether `hf_xet` is installed there; any version >= 0.30 should work,
without `hf_xet` the plain HTTP download is used); anonymous rate limits on HPC's address (fetch tries each source
up to three times, waiting 30 s and 120 s, or after an HTTP 429 its Retry-After, else 120 s, at most 10 minutes per
file, then tries the fallbacks; a failed metadata request, which huggingface_hub reports as
`LocalEntryNotFoundError`, is retried too, only a missing repo, revision or file is not).

## How to re-check

```bash
curl -s https://huggingface.co/api/models/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6
curl -s https://huggingface.co/api/models/alpindale/Llama-3.2-1B-Instruct/tree/f92201d8185818a9d079b3b52efdab4b68bdd17f
curl -s https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be/data
curl -s "https://huggingface.co/api/models/Jacklu0831/deletion-tuning-masks/tree/dfe80f9fa54f34324e4dd64bea46521e30d930f0/sft/llama-3.2-1b-instruct-mmlu-pro?recursive=true"
python -m dmask.fetch && python -m dmask.check_setup --hash
```
