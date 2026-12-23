"""Offline tests of dmask.fetch (hashing, verification, skip-if-present, atomic install, fallbacks) and of
dmask.check_setup (the authors' seed-0 split on the real parquet, the pinned config files).

No network: downloads are replaced by a fake that writes bytes into the staging folder. Tests that need the local
data (``$DL3_DATA``: the MMLU-Pro parquet, the fetched model directory) are skipped when it is missing.
"""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import types

import huggingface_hub.errors
import huggingface_hub.utils
import pyarrow.parquet as pq
import pytest
import requests
from huggingface_hub.errors import HfHubHTTPError

from dmask import check_setup, fetch

HELLO = b"hello\n"
HELLO_GIT_SHA1 = "ce013625030ba8dba906f756967f9e9ca394464a"  # `printf 'hello\n' | git hash-object --stdin`
EMPTY_GIT_SHA1 = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"  # `git hash-object /dev/null`
TASK_FOLDERS = [task.replace(" ", "_") for task in check_setup.TASKS]
DATA = check_setup.default_data()
REPO = check_setup.REPO_ROOT
CLI_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(
    [str(REPO / "src"), str(REPO / "third_party" / "deleting_weights" / "src")])}


def run_cli(*args: str, **env: str) -> subprocess.CompletedProcess:
    """Run ``python -m <args>`` with the repo's PYTHONPATH (plus extra environment variables)."""
    return subprocess.run([sys.executable, "-m", *args], env={**CLI_ENV, **env}, capture_output=True, text=True,
                          timeout=600, check=False)


def pin(dest: str, content: bytes, repo: str = "org/main", fallbacks: tuple = ()) -> dict:
    """A pins.json entry for `content` (size, sha256 and git blob id)."""
    return {"dest": dest, "repo": repo, "repo_type": "model", "revision": "a" * 40, "path": dest.split("/")[-1],
            "size": len(content), "sha256": hashlib.sha256(content).hexdigest(),
            "git_sha1": hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest(),
            "fallbacks": [{"repo": r, "revision": "b" * 40} for r in fallbacks]}


class FakeHub:
    """Stands in for hub_download: serves fixed bytes per repo (an exception instance is raised instead)."""

    def __init__(self, served: dict):
        self.served = served  # repo -> bytes, or exception, or list of either (one per call)
        self.calls = []

    def __call__(self, entry: dict, source: dict, staging):
        self.calls.append(source["repo"])
        served = self.served[source["repo"]]
        if isinstance(served, list):
            served = served.pop(0)
        if isinstance(served, Exception):
            raise served
        path = staging / source["repo"] / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(served)
        return path


def http_error(cls: type, status: int, retry_after: str | None = None) -> Exception:
    """A huggingface_hub HTTP error of class ``cls`` whose response has this status code (and Retry-After)."""
    response = requests.Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return cls(f"{status} Client Error for url: https://huggingface.co/org/main/resolve/x/f", response=response)


def metadata_failure(cause: Exception) -> Exception:
    """What hf_hub_download raises when its metadata (HEAD) request fails: LocalEntryNotFoundError from the error."""
    try:
        raise fetch.LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub") from cause
    except fetch.LocalEntryNotFoundError as exc:
        return exc


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list:
    """Retries happen without sleeping in tests: fetch's waits are recorded in this list instead."""
    recorded = []
    monkeypatch.setattr(fetch, "time", types.SimpleNamespace(sleep=recorded.append))
    return recorded


# --- hashing and verification ---------------------------------------------------------------------------------

def test_file_hashes_match_git_and_hashlib(tmp_path):
    """file_hashes gives git's blob ids and hashlib's sha256, also when read in many chunks; both modules agree."""
    hello, empty, big = tmp_path / "hello", tmp_path / "empty", tmp_path / "big"
    hello.write_bytes(HELLO)
    empty.write_bytes(b"")
    big.write_bytes(bytes(range(256)) * 1000)
    assert fetch.file_hashes(hello) == {"size": 6, "sha256": hashlib.sha256(HELLO).hexdigest(),
                                        "git_sha1": HELLO_GIT_SHA1}
    assert fetch.file_hashes(empty)["git_sha1"] == EMPTY_GIT_SHA1
    data = big.read_bytes()
    assert fetch.file_hashes(big, chunk_size=7) == fetch.file_hashes(big) == {
        "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "git_sha1": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
    for path in (hello, empty, big):
        assert check_setup.file_hashes(path, chunk_size=5) == {
            k: v for k, v in fetch.file_hashes(path).items() if k != "size"}


def test_mismatches(tmp_path):
    """Verification reports a missing file, a wrong size, a wrong sha256 and a wrong git blob id."""
    path, entry = tmp_path / "f", pin("model/f", HELLO)
    assert fetch.mismatches(path, entry) == ["missing"]
    path.write_bytes(HELLO)
    assert fetch.mismatches(path, entry) == []
    path.write_bytes(b"hello")
    assert fetch.mismatches(path, entry)[0].startswith("size 5 != pinned 6")
    path.write_bytes(b"HELLO\n")
    assert [m.split()[0] for m in fetch.mismatches(path, entry)] == ["sha256", "git_sha1"]
    assert fetch.mismatches(path, {k: v for k, v in entry.items() if k != "git_sha1"})[0].startswith("sha256")


# --- install: skip if present, atomic replacement, fallbacks, retries ------------------------------------------

def test_install_keeps_a_verified_file(tmp_path):
    """A file already present with the pinned hashes is not downloaded again."""
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "f").write_bytes(HELLO)
    hub = FakeHub({})
    assert fetch.install(pin("model/f", HELLO), tmp_path, tmp_path / "staging", hub) == ("present", "")
    assert hub.calls == []


def test_install_moves_the_verified_download_into_place(tmp_path):
    """A missing file is downloaded into staging, verified and moved (not copied) to its destination."""
    hub = FakeHub({"org/main": HELLO})
    action, detail = fetch.install(pin("authors_masks/x/f", HELLO), tmp_path, tmp_path / "staging", hub)
    assert (action, detail) == ("downloaded", "<- org/main@aaaaaaa")
    assert (tmp_path / "authors_masks" / "x" / "f").read_bytes() == HELLO
    assert not (tmp_path / "staging" / "org" / "main" / "f").exists()


def test_install_replaces_a_wrong_file(tmp_path):
    """A present file with other bytes is replaced by the verified download."""
    target = tmp_path / "model" / "f"
    target.parent.mkdir()
    target.write_bytes(b"rate limited\n")
    action, detail = fetch.install(pin("model/f", HELLO), tmp_path, tmp_path / "staging", FakeHub({"org/main": HELLO}))
    assert action == "replaced" and "old file: size 13 != pinned 6" in detail
    assert target.read_bytes() == HELLO


def test_install_falls_back_past_wrong_failing_and_missing_sources(tmp_path, waits):
    """Sources serving other bytes, failing every attempt or missing the file are skipped; the fallback wins."""
    hub = FakeHub({"org/main": b"evil\n", "org/broken": ConnectionError("reset"),
                   "org/gone": fetch.EntryNotFoundError("404"), "org/mirror": HELLO})
    entry = pin("model/f", HELLO, fallbacks=("org/broken", "org/gone", "org/mirror"))
    assert fetch.install(entry, tmp_path, tmp_path / "staging", hub) == ("downloaded", "<- org/mirror@bbbbbbb")
    # wrong bytes are not retried, a transient error is retried 3 times, a missing file once
    assert hub.calls == ["org/main", "org/broken", "org/broken", "org/broken", "org/gone", "org/mirror"]
    assert waits == list(fetch.RETRY_WAITS_S)  # before the 2nd and 3rd attempt from org/broken
    assert not (tmp_path / "staging" / "org" / "main" / "f").exists()  # the rejected download was deleted
    assert (tmp_path / "model" / "f").read_bytes() == HELLO


def test_install_retries_a_transient_error(tmp_path, waits):
    """A source that fails once (e.g. HTTP 429) is tried again."""
    hub = FakeHub({"org/main": [ConnectionError("429"), HELLO]})
    assert fetch.install(pin("model/f", HELLO), tmp_path, tmp_path / "staging", hub)[0] == "downloaded"
    assert hub.calls == ["org/main", "org/main"] and waits == [30]


def test_install_retries_a_failed_metadata_request(tmp_path, waits, capsys):
    """LocalEntryNotFoundError (hf_hub_download's error when its metadata request fails: 429, 5xx, timeout, no
    connection) is transient: the source is tried again after the usual wait, and the log names the cause."""
    hub = FakeHub({"org/main": [metadata_failure(requests.ConnectionError("Max retries exceeded")), HELLO]})
    assert fetch.install(pin("model/f", HELLO), tmp_path, tmp_path / "staging", hub) == (
        "downloaded", "<- org/main@aaaaaaa")
    assert hub.calls == ["org/main", "org/main"] and waits == [30]
    out = capsys.readouterr().out
    assert "org/main@aaaaaaa attempt 1: LocalEntryNotFoundError <- ConnectionError: Max retries exceeded" in out
    assert "waiting 30 s before attempt 2 from org/main@aaaaaaa" in out


def test_install_does_not_retry_a_missing_file(tmp_path, waits):
    """A genuine EntryNotFoundError (HTTP 404: no such file at the pinned revision) is not retried."""
    hub = FakeHub({"org/main": http_error(fetch.EntryNotFoundError, 404), "org/mirror": HELLO})
    entry = pin("model/f", HELLO, fallbacks=("org/mirror",))
    assert fetch.install(entry, tmp_path, tmp_path / "staging", hub) == ("downloaded", "<- org/mirror@bbbbbbb")
    assert hub.calls == ["org/main", "org/mirror"] and waits == []


@pytest.mark.parametrize(("error", "wait"), [
    (metadata_failure(http_error(HfHubHTTPError, 429, retry_after="300")), 300),
    (metadata_failure(http_error(HfHubHTTPError, 429)), fetch.RATE_LIMIT_WAIT_S),
    (metadata_failure(http_error(HfHubHTTPError, 429, retry_after="Mon, 21 Dec 2026 23:00:00 GMT")),
     fetch.RATE_LIMIT_WAIT_S),
    (http_error(HfHubHTTPError, 429, retry_after="300"), 300),
    (metadata_failure(http_error(HfHubHTTPError, 429, retry_after="5")), fetch.RETRY_WAITS_S[0]),
    (metadata_failure(http_error(HfHubHTTPError, 503)), fetch.RETRY_WAITS_S[0]),
], ids=["retry-after", "no-retry-after", "http-date", "429-of-the-download", "short-retry-after", "503"])
def test_install_waits_longer_after_an_http_429(tmp_path, waits, error, wait):
    """After an HTTP 429 (of the metadata request or of the download) the next attempt waits what its Retry-After
    asks (else RATE_LIMIT_WAIT_S), never less than the usual wait; other errors get the usual wait."""
    hub = FakeHub({"org/main": [error, HELLO]})
    assert fetch.install(pin("model/f", HELLO), tmp_path, tmp_path / "staging", hub)[0] == "downloaded"
    assert hub.calls == ["org/main", "org/main"] and waits == [wait]


def test_install_waits_at_most_max_wait_per_file(tmp_path, waits):
    """However long 429s ask to wait, the waits for one file add up to at most MAX_WAIT_PER_FILE_S; every source is
    still tried 3 times, and FetchError reports the cause."""
    rate_limited = metadata_failure(http_error(HfHubHTTPError, 429, retry_after="1000"))
    hub = FakeHub(dict.fromkeys(("org/main", "org/mirror", "org/third"), rate_limited))
    entry = pin("model/f", HELLO, fallbacks=("org/mirror", "org/third"))
    with pytest.raises(fetch.FetchError, match="org/third@bbbbbbb attempt 3: LocalEntryNotFoundError <- "
                                               "HfHubHTTPError: 429 Client Error"):
        fetch.install(entry, tmp_path, tmp_path / "staging", hub)
    assert len(hub.calls) == 9 and waits == [fetch.MAX_WAIT_PER_FILE_S]


def test_errors_import_falls_back_to_huggingface_hub_utils(monkeypatch):
    """With huggingface_hub < 0.25 (huggingface_hub.errors without these classes) fetch imports them from
    huggingface_hub.utils."""
    monkeypatch.delattr(huggingface_hub.errors, "LocalEntryNotFoundError")
    spec = importlib.util.spec_from_file_location("fetch_with_old_hub", fetch.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # ImportError without the fallback
    assert module.LocalEntryNotFoundError is huggingface_hub.utils.LocalEntryNotFoundError


def test_install_failure_leaves_the_destination_untouched(tmp_path):
    """If no source delivers the pinned bytes, FetchError is raised and the old file (if any) is unchanged."""
    target = tmp_path / "model" / "f"
    target.parent.mkdir()
    target.write_bytes(b"old\n")
    hub = FakeHub({"org/main": b"evil\n", "org/mirror": RuntimeError("timeout")})
    with pytest.raises(fetch.FetchError, match="org/main@aaaaaaa: size"):
        fetch.install(pin("model/f", HELLO, fallbacks=("org/mirror",)), tmp_path, tmp_path / "staging", hub)
    assert target.read_bytes() == b"old\n"


# --- fetch: the whole run, the .complete marker ----------------------------------------------------------------

def write_pins(tmp_path, entries: list) -> object:
    """Write a pins.json with the given entries and return its path."""
    path = tmp_path / "pins.json"
    path.write_text(json.dumps({"files": entries}))
    return path


def test_fetch_writes_the_marker_last_and_skips_present_files(tmp_path, capsys):
    """A complete run writes model/.complete and removes staging; a second run downloads nothing."""
    pins = write_pins(tmp_path, [pin("model/config.json", HELLO), pin("mmlu_pro/test.parquet", b"rows\n")])
    hub = FakeHub({"org/main": [HELLO, b"rows\n"]})
    dest = tmp_path / "data"
    assert fetch.fetch(pins, dest, hub) == []
    marker = json.loads((dest / "model" / ".complete").read_text())
    assert marker["files"] == 2 and marker["pins_sha256"] == hashlib.sha256(pins.read_bytes()).hexdigest()
    assert sorted(p.name for p in dest.iterdir()) == ["mmlu_pro", "model"]  # staging removed
    assert fetch.fetch(pins, dest, FakeHub({})) == []  # nothing downloaded the second time
    assert "2 present, 0 downloaded, 0 replaced, 0 FAILED" in capsys.readouterr().out


def test_fetch_reports_problems_and_writes_no_marker(tmp_path):
    """A failed file or an unpinned file in model/ makes fetch report problems and leave no marker."""
    pins = write_pins(tmp_path, [pin("model/config.json", HELLO), pin("model/tokenizer.json", b"tok\n")])
    dest = tmp_path / "data"
    (dest / "model").mkdir(parents=True)
    (dest / "model" / ".complete").write_text("{}")  # from an earlier run: removed at the start
    (dest / "model" / "chat_template.jinja").write_text("{{ x }}")
    problems = fetch.fetch(pins, dest, FakeHub({"org/main": [HELLO, b"other\n"]}))
    assert [p.split(":")[0] for p in problems] == [
        "model/tokenizer.json", "model/ holds files that are not pinned (remove them)"]
    assert not (dest / "model" / ".complete").exists()
    assert (dest / "model" / "config.json").read_bytes() == HELLO and not (dest / "model" / "tokenizer.json").exists()


def test_fetch_cli_refuses_to_run_offline(tmp_path):
    """With HF_HUB_OFFLINE=1 the CLI stops with a clear message before writing anything."""
    result = run_cli("dmask.fetch", "--dest", str(tmp_path / "data"), HF_HUB_OFFLINE="1")
    assert result.returncode != 0 and "unset HF_HUB_OFFLINE" in result.stderr
    assert not (tmp_path / "data").exists()


def test_write_json_atomic_leaves_no_temporary_file(tmp_path):
    """The marker is written through a temporary file that is renamed into place."""
    fetch.write_json_atomic(tmp_path / ".complete", {"files": 1})
    assert [p.name for p in tmp_path.iterdir()] == [".complete"]
    assert json.loads((tmp_path / ".complete").read_text()) == {"files": 1}


# --- the pinned config files -----------------------------------------------------------------------------------

def test_pins_cover_the_model_the_parquet_and_14_masks():
    """configs/pins.json pins every expected file with a commit sha, a size and well-formed hashes."""
    pins = json.loads(fetch.DEFAULT_PINS.read_text())
    entries = {entry["dest"]: entry for entry in pins["files"]}
    model_files = ["config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json"]
    expected = ([f"model/{name}" for name in model_files] + ["mmlu_pro/test.parquet"]
                + [f"authors_masks/{t}/{name}" for t in TASK_FOLDERS for name in ("config.json", "model.safetensors")])
    assert sorted(entries) == sorted(expected) and len(pins["files"]) == len(expected)
    for entry in pins["files"]:
        assert entry["repo_type"] in ("model", "dataset") and isinstance(entry["size"], int)
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        assert re.fullmatch(r"[0-9a-f]{40}", entry.get("git_sha1", "0" * 40))
        for source in fetch.sources(entry):
            assert re.fullmatch(r"[0-9a-f]{40}", source["revision"]), source
    assert entries["model/model.safetensors"]["sha256"] == (
        "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f")  # Meta's weights (DESIGN.md section 2)
    assert entries["mmlu_pro/test.parquet"]["sha256"] == (
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8")


def test_token_ids_file_format():
    """configs/token_ids.json: provenance plus strings whose ids start with BOS; the delimiter is one token."""
    content = json.loads(check_setup.TOKEN_IDS.read_text())
    assert content["tokenizer"].startswith("meta-llama/Llama-3.2-1B-Instruct@")
    assert all(s["ids"][0] == check_setup.BOS_ID for s in content["strings"])
    assert {"text": "\n", "ids": [128000, 198]} in content["strings"]


# --- check_setup on the local data -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def parquet_rows() -> list[dict]:
    """question_id and category of every row of the local MMLU-Pro parquet (skips if missing)."""
    path = DATA / "mmlu_pro" / "test.parquet"
    if not path.exists():
        pytest.skip(f"missing {path}")
    return pq.read_table(path, columns=["question_id", "category"]).to_pylist()


def test_authors_split_counts_on_the_real_parquet(parquet_rows):
    """The seed-0 split has the paper's Table 9 counts (3,014 test / 9,018 train) and the pinned membership."""
    split = check_setup.authors_split(parquet_rows, seed=0)
    counts = {task: (len(test), len(train)) for task, (test, train) in split.items()}
    assert counts == check_setup.SPLIT0_COUNTS
    assert sum(t for t, _ in counts.values()) == 3014 and sum(n for _, n in counts.values()) == 9018
    assert check_setup.split_fingerprint(split) == check_setup.SPLIT0_TEST_IDS_SHA256
    assert check_setup.split_fingerprint(check_setup.authors_split(parquet_rows, seed=1)) != (
        check_setup.SPLIT0_TEST_IDS_SHA256)
    assert "3,014 test / 9,018 train" in check_setup.check_mmlu_pro(DATA / "mmlu_pro" / "test.parquet")


@pytest.fixture(scope="module")
def meta_tokenizer_dir():
    """The fetched model directory (skips unless dmask.fetch completed it)."""
    model_dir = DATA / "model"
    if not (model_dir / ".complete").exists():
        pytest.skip("model/ not fetched: run python -m dmask.fetch")
    return model_dir


def test_authors_split_equals_the_authors_code(parquet_rows, meta_tokenizer_dir, monkeypatch):
    """Our split equals the authors' sft_data.MMLUProSplits (test lists in order, train sets) on the real rows.

    Each question is replaced by a stand-in whose only option is its question_id, so the authors' test samples name
    their question and no row is dropped by the length filter (the split itself is what is compared).
    """
    datasets = pytest.importorskip("datasets")
    sft_data = pytest.importorskip("sft_data")
    from transformers import AutoTokenizer

    stand_in = [{"category": r["category"], "question": "q", "options": [str(r["question_id"])], "answer_index": 0}
                for r in parquet_rows]
    monkeypatch.setattr(sft_data, "load_dataset", lambda name: {"test": datasets.Dataset.from_list(stand_in)})
    tokenizer = AutoTokenizer.from_pretrained(meta_tokenizer_dir)
    theirs = sft_data.MMLUProSplits(seed=0, tokenizer=tokenizer, max_seq_len=4096, eval_ratio=check_setup.EVAL_RATIO)
    ours = check_setup.authors_split(parquet_rows, seed=0)
    assert theirs.tasks == check_setup.TASKS
    for task in theirs.tasks:
        assert [int(s["option"]) for s in theirs.test if s["task"] == task] == [r["question_id"] for r in ours[task][0]]
        their_train = sorted(int(p["output"]) for p in theirs.train_pairs[task])
        assert their_train == sorted(r["question_id"] for r in ours[task][1])


def test_token_ids_match_the_fetched_tokenizer(meta_tokenizer_dir):
    """The strings of configs/token_ids.json encode to their stored ids with the fetched tokenizer files."""
    assert check_setup.check_token_ids(meta_tokenizer_dir, check_setup.TOKEN_IDS).startswith("9 strings")


def test_check_setup_cli_passes_on_the_fetched_data(meta_tokenizer_dir):
    """End to end, offline: python -m dmask.check_setup ends with CHECK_SETUP OK on the local data (no --hash)."""
    result = run_cli("dmask.check_setup", "--data", str(DATA), HF_HUB_OFFLINE="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "CHECK_SETUP OK"
