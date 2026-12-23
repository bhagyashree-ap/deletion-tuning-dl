"""Download, verify and assemble the pinned inputs: the model, the MMLU-Pro parquet and the authors' masks.

    python -m dmask.fetch [--dest DIR] [--pins configs/pins.json]

Every file listed in ``configs/pins.json`` is downloaded with ``huggingface_hub.hf_hub_download`` at its pinned
commit and checked against its pinned size and hashes (sha256 of the content and, for plain git files, the git blob
id). The files are assembled under DEST (default ``$DL3_DATA``, else ``~/dl3_data``):

    DEST/model/                         byte-identical to meta-llama/Llama-3.2-1B-Instruct (docs/model_files.md)
    DEST/mmlu_pro/test.parquet          the TIGER-Lab/MMLU-Pro test split
    DEST/authors_masks/<task_folder>/   the authors' released SFT masks (config.json, model.safetensors)

A file already present with the pinned hashes is kept. Any other file is downloaded into a staging folder inside
DEST, verified, and moved into place with an atomic rename, so DEST never holds a partial or unverified file. If a
source fails or serves other bytes, the entry's fallbacks (other pinned repos with the same bytes) are tried in
order. ``DEST/model/.complete`` is removed at the start and written last, only when every pinned file is in place and
verified and ``model/`` holds nothing else. The exit code is nonzero otherwise.

Needs network access (``HF_HUB_OFFLINE`` unset) and huggingface_hub >= 0.30. No token: every pinned repo is public
and ungated.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import __version__ as hub_version
from huggingface_hub import constants as hub_constants
from huggingface_hub import hf_hub_download

try:
    from huggingface_hub.errors import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )
except ImportError:  # huggingface_hub < 0.25 exports them from huggingface_hub.utils only
    from huggingface_hub.utils import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

DEFAULT_PINS = Path(__file__).resolve().parents[2] / "configs" / "pins.json"
COMPLETE_MARKER = "model/.complete"
STAGING_DIR = ".fetch_staging"
RETRY_WAITS_S = (30, 120)  # waits before the 2nd and 3rd download attempt from one source (rate limits, timeouts)
RATE_LIMIT_WAIT_S = 120  # wait after an HTTP 429 (too many requests) without a Retry-After header
MAX_WAIT_PER_FILE_S = 600  # all waits for one file together, over all its sources
# Retrying cannot help, except for LocalEntryNotFoundError, a subclass of EntryNotFoundError: hf_hub_download raises
# it from the error of its failed metadata request (HTTP 429, a 5xx after its own retries, a timeout, no connection).
NOT_FOUND = (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)


class FetchError(RuntimeError):
    """No source delivered a pinned file with the pinned size and hashes."""


def default_dest() -> Path:
    """The data directory: ``$DL3_DATA`` if set, else ``~/dl3_data`` (DESIGN.md section 2)."""
    return Path(os.environ.get("DL3_DATA") or Path.home() / "dl3_data")


def file_hashes(path: Path, chunk_size: int = 1 << 24) -> dict:
    """Return the size, the sha256 and the git blob id (sha1 of ``b"blob <size>\\0" + content``) of a file."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return {"size": size, "sha256": sha256.hexdigest(), "git_sha1": git_sha1.hexdigest()}


def mismatches(path: Path, entry: dict) -> list[str]:
    """Return how a file differs from its pin: size, sha256 and git_sha1 (if pinned). Empty list = verified."""
    if not path.is_file():
        return ["missing"]
    size = path.stat().st_size
    if size != entry["size"]:
        return [f"size {size} != pinned {entry['size']}"]
    actual = file_hashes(path)
    return [f"{key} {actual[key]} != pinned {entry[key]}"
            for key in ("sha256", "git_sha1") if key in entry and actual[key] != entry[key]]


def sources(entry: dict) -> list[dict]:
    """The pinned (repo, revision) sources of an entry: the main one first, then its fallbacks."""
    return [{"repo": entry["repo"], "revision": entry["revision"]}, *entry.get("fallbacks", [])]


def hub_download(entry: dict, source: dict, staging: Path) -> Path:
    """Download one pinned file from one source into a staging folder and return its local path."""
    return Path(hf_hub_download(repo_id=source["repo"], filename=entry["path"], repo_type=entry["repo_type"],
                                revision=source["revision"], local_dir=staging / source["repo"]))


def describe(exc: Exception) -> str:
    """``Class: message`` of a download error. A LocalEntryNotFoundError's own message only says to check the
    connection, so the class and message of its cause (the error of the failed metadata request) are shown instead."""
    cause = exc.__cause__
    if isinstance(exc, LocalEntryNotFoundError) and cause is not None:
        return f"{type(exc).__name__} <- {type(cause).__name__}: {str(cause)[:200]}"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def rate_limit_wait_s(exc: Exception) -> float:
    """Seconds an HTTP 429 (too many requests) asks to wait: its Retry-After header, else RATE_LIMIT_WAIT_S.

    The 429 response is that of ``exc`` or of its cause (a LocalEntryNotFoundError is raised from the error of the
    failed metadata request). Returns 0 for any other error.
    """
    for error in (exc, exc.__cause__):
        response = getattr(error, "response", None)
        if getattr(response, "status_code", None) == 429:
            try:
                return max(0.0, float(response.headers.get("Retry-After", "")))
            except (TypeError, ValueError):  # no Retry-After, or one given as an HTTP date
                return float(RATE_LIMIT_WAIT_S)
    return 0.0


def install(entry: dict, dest: Path, staging: Path, download=hub_download) -> tuple[str, str]:
    """Make ``dest/entry["dest"]`` hold the pinned bytes and return (action, detail).

    A verified file is kept (action "present"). Otherwise the sources are tried in order, with up to 3 attempts per
    source on transient errors, and the first download with the pinned size and hashes is moved into place with
    ``os.replace`` (atomic within one filesystem): action "downloaded" (the file was missing) or "replaced" (it had
    other bytes). ``download`` fetches one file from one source into ``staging`` (tests pass a fake). Raises
    FetchError if no source delivers the pinned bytes.

    Every error but a missing repo, revision or file (NOT_FOUND) is transient, LocalEntryNotFoundError included.
    Before the 2nd and 3rd attempt from a source the wait is RETRY_WAITS_S, or longer if the last attempt got an
    HTTP 429 (rate_limit_wait_s); all waits for the file add up to at most MAX_WAIT_PER_FILE_S.
    """
    target = dest / entry["dest"]
    old = mismatches(target, entry)
    if not old:
        return "present", ""
    errors = []
    waited_s = 0.0  # all waits for this file so far

    def reject(message: str) -> None:
        """Record and print why a source did not deliver the pinned bytes."""
        errors.append(message)
        print(f"    {entry['dest']}: {message}", flush=True)

    for source in sources(entry):
        label = f"{source['repo']}@{source['revision'][:7]}"
        asked_s = 0.0  # the wait an HTTP 429 from the last attempt asked for
        for attempt, wait_s in enumerate((0, *RETRY_WAITS_S), start=1):
            wait_s = min(max(wait_s, asked_s), MAX_WAIT_PER_FILE_S - waited_s)
            if wait_s > 0:
                print(f"    {entry['dest']}: waiting {wait_s:.0f} s before attempt {attempt} from {label}", flush=True)
                time.sleep(wait_s)
                waited_s += wait_s
            try:
                staged = download(entry, source, staging)
            except Exception as exc:
                if isinstance(exc, NOT_FOUND) and not isinstance(exc, LocalEntryNotFoundError):  # retrying cannot help
                    reject(f"{label}: {type(exc).__name__}")
                    break
                asked_s = rate_limit_wait_s(exc)  # network error, rate limit, timeout: retry
                reject(f"{label} attempt {attempt}: {describe(exc)}")
                continue
            problems = mismatches(staged, entry)
            if problems:  # this source serves other bytes: do not retry it
                reject(f"{label}: {'; '.join(problems)}")
                staged.unlink()
                break
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            if old == ["missing"]:
                return "downloaded", f"<- {label}"
            return "replaced", f"<- {label} (old file: {old[0]})"
    raise FetchError(" | ".join(errors))


def unexpected_model_files(dest: Path, pins: dict) -> list[str]:
    """Files in ``dest/model`` that are not pinned (dotfiles such as the .complete marker are ignored)."""
    pinned = {entry["dest"] for entry in pins["files"]}
    model_dir = dest / "model"
    if not model_dir.is_dir():
        return []
    return sorted(f"model/{p.name}" for p in model_dir.iterdir()
                  if not p.name.startswith(".") and f"model/{p.name}" not in pinned)


def write_json_atomic(path: Path, content: dict) -> None:
    """Write a small JSON file via a temporary file and an atomic rename."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(tmp, path)


def fetch(pins_path: Path, dest: Path, download=hub_download) -> list[str]:
    """Install every pinned file under ``dest``, print one line per file, and return the problems found.

    ``model/.complete`` is written last, and only if the returned list is empty.
    """
    pins = json.loads(pins_path.read_text())
    files = pins["files"]
    marker = dest / COMPLETE_MARKER
    staging = dest / STAGING_DIR
    dest.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    problems, counts = [], {"present": 0, "downloaded": 0, "replaced": 0, "FAILED": 0}
    try:
        for i, entry in enumerate(files, start=1):
            try:
                action, detail = install(entry, dest, staging, download)
            except FetchError as exc:
                action, detail = "FAILED", "no source delivered the pinned bytes"
                problems.append(f"{entry['dest']}: {exc}")
            counts[action] += 1
            print(f"[{i:2d}/{len(files)}] {action:10s} {entry['dest']}  {detail}".rstrip(), flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    extra = unexpected_model_files(dest, pins)
    if extra:
        problems.append(f"model/ holds files that are not pinned (remove them): {', '.join(extra)}")
    print(f"summary: {len(files)} pinned files: " + ", ".join(f"{n} {action}" for action, n in counts.items()))
    if not problems:
        (dest / "model").mkdir(exist_ok=True)
        write_json_atomic(marker, {"pins_sha256": file_hashes(pins_path)["sha256"], "files": len(files),
                                   "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        print(f"wrote {marker}")
    return problems


def main() -> None:
    """Command-line entry point: fetch into --dest, print a summary, exit 1 on any problem."""
    parser = argparse.ArgumentParser(description="Download and verify the pinned model, MMLU-Pro parquet and masks.")
    parser.add_argument("--dest", type=Path, default=default_dest(),
                        help="data directory (default: $DL3_DATA, else ~/dl3_data)")
    parser.add_argument("--pins", type=Path, default=DEFAULT_PINS, help="pinned files (default: configs/pins.json)")
    args = parser.parse_args()
    if hub_constants.HF_HUB_OFFLINE:
        sys.exit("fetch needs network access: unset HF_HUB_OFFLINE")
    print(f"fetch: dest={args.dest} pins={args.pins} huggingface_hub={hub_version} "
          f"HF_HOME={os.environ.get('HF_HOME', '(unset)')}", flush=True)
    problems = fetch(args.pins.resolve(), args.dest.expanduser().resolve())
    if problems:
        print(f"FETCH FAILED ({len(problems)} problems):")
        for problem in problems:
            print(f"  {problem}")
        sys.exit(1)
    print("FETCH OK")


if __name__ == "__main__":
    main()
