#!/bin/bash
# Put one version of the code on the cluster: a clean checkout per commit, $DL3_ROOT/code/<commit>/, which jobs read
# while they run (so never edit or git pull a checkout that has queued or running jobs: fetch a new one instead).
#   bash scripts/hpc/get_code.sh main                  # a branch, a tag or a full 40-character commit hash
#   D=$(bash scripts/hpc/get_code.sh main) && cd "$D"
# It fetches from $DL3_REPO_URL without a password first (a public repository needs none). If that fails and this
# runs in a terminal, it tries once more, and git asks for a username and a password if the repository is private:
# your GitHub username, and a personal access token as the password. Prints only the checkout's path on stdout
# (messages go to stderr, git asks on the terminal), so a failure leaves D empty and stops the && chain.
set -eo pipefail
REF=${1:?usage: bash scripts/hpc/get_code.sh <branch, tag or full commit hash>}
# shellcheck source=scripts/hpc/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
HINT="private repository: use your GitHub username and a personal access token as the password, or make the \
repository public"
NEXT="check the name (a branch, a tag or a FULL commit hash) and the network, and ask Claude for the right one. If \
it is a $HINT"
mkdir -p "$DL3_CODE_DIR"
TMP=$(mktemp -d "$DL3_CODE_DIR/.fetch.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q
FETCH=(git -C "$TMP" fetch -q --depth 1 "$DL3_REPO_URL" "$REF")
if ! GIT_TERMINAL_PROMPT=0 "${FETCH[@]}"; then  # without a password: git must not ask for one
    [ -t 0 ] || fail "could not fetch '$REF' from $DL3_REPO_URL (message above)" \
        "$NEXT (git asks for them only when this runs in a terminal)"
    note "the fetch without a password failed (message above): trying once more, and if the repository is private," \
         "git asks for a username and a password" >&2
    note "$HINT" >&2
    GIT_TERMINAL_PROMPT=1 "${FETCH[@]}" || fail "could not fetch '$REF' from $DL3_REPO_URL (message above)" "$NEXT"
fi
git -C "$TMP" checkout -q --detach FETCH_HEAD
SHA=$(git -C "$TMP" rev-parse --short=12 HEAD)
DEST=$DL3_CODE_DIR/$SHA
if [ -d "$DEST" ]; then
    note "commit $SHA is already checked out: $DEST" >&2
else
    mv "$TMP" "$DEST"
    trap - EXIT
    note "checked out $REF (commit $SHA): $DEST" >&2
fi
echo "$DEST"
