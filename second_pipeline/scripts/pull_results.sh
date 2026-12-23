#!/bin/bash
# The receiving side of the exports (runs off the cluster, never on it): download the export archives not pulled yet
# from the private Kaggle dataset, check them against their manifests, and unpack the runs.
#   bash scripts/pull_results.sh [dest]          # dest: default $DL3_RESULTS, else ~/dl3_results
# Read-only on Kaggle: it reads the dataset's status, lists its files and downloads some; it never creates or changes
# anything. The kaggle CLI wants KAGGLE_USERNAME/KAGGLE_KEY; when they are unset it sets placeholders for a proxy that
# adds the real key. They override ~/.kaggle/kaggle.json, so elsewhere export your own two (or a KAGGLE_API_TOKEN,
# which the CLI tries first).
# For each export-<stamp>.tar.gz.part on Kaggle that is not in $DEST/pulled.txt, oldest first:
#   1. download it and MANIFEST-<stamp>.txt into a new empty folder; check the archive's md5 against the manifest;
#   2. check its members (plain files and folders only, under ./runs/, ./unfinished/, ./logs/ or at the top; no ..),
#      unpack it into a new empty folder, check every file's md5 and that the files are exactly the manifest's;
#   3. move each runs/<run>/ to $DEST/runs/<run>/ (an existing different copy is kept as <run>.replaced-<stamp>), and
#      the rest (export.txt, logs/, sacct.txt, squeue.txt, unfinished/, the manifest) to $DEST/exports/<stamp>/;
#   4. add the archive's name to $DEST/pulled.txt.
# An archive that fails a check is left out (and not marked pulled); the others go on; the exit code is then 1. So is
# a manifest listed without its archive (Kaggle would have unpacked or dropped it: the .part suffix should prevent it).
set -eo pipefail
DATASET=${DL3_DATASET:-tarun802/dl3-hpc-results}
DEST=${1:-${DL3_RESULTS:-$HOME/dl3_results}}
KAGGLE=${KAGGLE:-kaggle}
export KAGGLE_USERNAME=${KAGGLE_USERNAME:-placeholder} KAGGLE_KEY=${KAGGLE_KEY:-00000000000000000000000000000000}
die() { echo "error: $*" >&2; exit 1; }
note() { echo "[pull $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$DEST/runs" "$DEST/exports"
DEST=$(cd "$DEST" && pwd -P)  # absolute: the checks below run from other folders
touch "$DEST/pulled.txt"
WORK=$(mktemp -d "$DEST/.pull.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

# Kaggle processes a new version for a few minutes: wait for it (up to 10 minutes), else take what is listed now.
for _ in $(seq 30); do
    s=$("$KAGGLE" datasets status "$DATASET" 2>&1) || die "cannot read the status of $DATASET: $s"
    [[ $s == *ready* ]] && break
    note "dataset status: $s; waiting"
    sleep "${DL3_POLL_S:-20}"
done
[[ $s == *ready* ]] || note "still not ready ($s): taking the files listed now (the newest export may be missing)"

list_files() {  # every file name in the dataset's current version, following the listing's pages
    local out page=()
    while :; do
        out=$("$KAGGLE" datasets files "$DATASET" --csv --page-size 200 "${page[@]}" 2>&1) \
            || die "cannot list the files of $DATASET: $out"
        out=${out//$'\r'/}  # the CLI writes the listing with Python's csv module: CRLF line ends
        grep -qx 'name,size,creationDate' <<< "$out" || die "unexpected listing of $DATASET: $out"
        sed -n '/^name,size,creationDate$/,$p' <<< "$out" | tail -n +2 | cut -d, -f1
        page=(--page-token "$(sed -n 's/^Next Page Token = //p' <<< "$out")")
        [ -n "${page[1]}" ] || break
    done
}

pull_one() {  # pull_one <archive name>: download, check, unpack and install one export (see the header). Called
              # with ||, where set -e does not apply: every step that can fail returns 1 itself.
    local name=$1 stamp manifest dl un r f
    stamp=${name#export-}; stamp=${stamp%.tar.gz.part}
    manifest=MANIFEST-$stamp.txt
    dl=$(mktemp -d "$WORK/download.XXXXXX") && un=$(mktemp -d "$WORK/unpack.XXXXXX") || return 1
    for f in "$name" "$manifest"; do
        "$KAGGLE" datasets download "$DATASET" -f "$f" -p "$dl" --unzip -q > "$WORK/kaggle.out" 2>&1 \
            || { note "$name: could not download $f: $(tail -n 3 "$WORK/kaggle.out")"; return 1; }
        [ -f "$dl/$f" ] || { note "$name: the download of $f left no such file ($(ls "$dl"))"; return 1; }
    done
    (cd "$dl" && grep -E "^[0-9a-f]{32}  ${name//./\\.}\$" "$manifest" | md5sum -c --quiet --strict) \
        || { note "$name: its md5 does not match $manifest (or the manifest has no line for it)"; return 1; }
    if ! tar -tvzf "$dl/$name" > "$WORK/members-v.txt" || ! tar -tzf "$dl/$name" > "$WORK/members.txt"; then
        note "$name: tar cannot list it"; return 1
    fi
    if [ "$(grep -cv '^[-d]' "$WORK/members-v.txt" || true)" != 0 ]; then
        note "$name: holds links or special files"; return 1
    fi
    if [ "$(grep -cvE '^\./$|^\./(runs|unfinished|logs)/|^\./[^/]+$' "$WORK/members.txt" || true)" != 0 ] \
        || grep -qE '(^|/)\.\.(/|$)' "$WORK/members.txt"; then
        note "$name: holds members outside ./runs/, ./unfinished/, ./logs/ and the top level"; return 1
    fi
    tar -xzf "$dl/$name" -C "$un" --no-same-owner --no-same-permissions || { note "$name: tar failed"; return 1; }
    (cd "$un" && grep -E '^[0-9a-f]{32}  \./' "$dl/$manifest" | md5sum -c --quiet --strict) \
        || { note "$name: some files do not match $manifest"; return 1; }
    if ! diff <(cd "$un" && find . -type f | sort) <(grep -E '^[0-9a-f]{32}  \./' "$dl/$manifest" | cut -c35- | sort) \
        > "$WORK/diff.txt"; then
        note "$name: its files differ from the manifest's list: $(head -n 5 "$WORK/diff.txt")"; return 1
    fi
    for r in "$un"/runs/*/; do
        [ -d "$r" ] || continue
        r=$(basename "$r")
        if [ -e "$DEST/runs/$r" ]; then
            if diff -rq "$DEST/runs/$r" "$un/runs/$r" > /dev/null; then
                rm -rf "${un:?}/runs/$r"; note "$r: already here, identical"; continue
            fi
            mv "$DEST/runs/$r" "$DEST/runs/$r.replaced-$stamp" || return 1
            note "$r: the copy already here differs; it is kept as $r.replaced-$stamp"
        fi
        mv "$un/runs/$r" "$DEST/runs/$r" || return 1
    done
    rmdir "$un/runs" 2> /dev/null || true
    cp "$dl/$manifest" "$un/" && rm -rf "${DEST:?}/exports/$stamp" && mv "$un" "$DEST/exports/$stamp" || return 1
    echo "$name" >> "$DEST/pulled.txt"
    note "$name: checked and unpacked: $(sed -n 2p "$DEST/exports/$stamp/export.txt" 2>/dev/null)"
}

list_files > "$WORK/files.txt"
mapfile -t ARCHIVES < <(grep -E '^export-[0-9]{8}T[0-9]{6}Z\.tar\.gz\.part$' "$WORK/files.txt" | sort)
NEW=(); BAD=()
for a in "${ARCHIVES[@]}"; do grep -qxF "$a" "$DEST/pulled.txt" || NEW+=("$a"); done
mapfile -t MANIFESTS < <(grep -E '^MANIFEST-[0-9]{8}T[0-9]{6}Z\.txt$' "$WORK/files.txt" | sort)
for m in "${MANIFESTS[@]}"; do
    a=export-${m#MANIFEST-}; a=${a%.txt}.tar.gz.part
    if ! grep -qxF "$a" "$WORK/files.txt" && ! grep -qxF "$a" "$DEST/pulled.txt"; then
        note "$m is listed without $a: did Kaggle unpack or drop the archive? (look at the dataset's files)"
        BAD+=("$a")
    fi
done
note "$DATASET: ${#ARCHIVES[@]} archive(s), ${#NEW[@]} not pulled yet"
for a in "${NEW[@]}"; do pull_one "$a" || BAD+=("$a"); done
note "runs in $DEST/runs: $(find "$DEST/runs" -mindepth 2 -maxdepth 2 -name DONE | wc -l) finished"
[ ${#BAD[@]} -eq 0 ] || die "left out (not marked pulled; see above): ${BAD[*]}"
