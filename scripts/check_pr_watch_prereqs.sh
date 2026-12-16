#!/bin/sh
set -eu

REPO_DIR="${1:-.}"
EXPECTED_ORIGIN="git@github.com:gogoymh/free-self-improving-computer-use.git"
LEGACY_ORIGIN_SELF_IMPROVING="git@github.com:gogoymh/self-improving-free-computer-use.git"
LEGACY_ORIGIN_FREE="git@github.com:gogoymh/free-computer-use.git"
LEGACY_ORIGIN_WSP="git@github.com:gogoymh/wsp-cu-dm.git"

if [ ! -d "$REPO_DIR" ]; then
    echo "check_pr_watch_prereqs: directory not found: $REPO_DIR" >&2
    exit 1
fi

REMOTE_URL="$(git -C "$REPO_DIR" remote get-url origin 2>/dev/null || true)"
if [ -z "$REMOTE_URL" ]; then
    echo "check_pr_watch_prereqs: no git remote 'origin' configured in $REPO_DIR (expected $EXPECTED_ORIGIN or a legacy redirect URL)" >&2
    exit 1
fi

case "$REMOTE_URL" in
    "$EXPECTED_ORIGIN"|"$LEGACY_ORIGIN_SELF_IMPROVING"|"$LEGACY_ORIGIN_FREE"|"$LEGACY_ORIGIN_WSP")
        ;;
    *)
        echo "check_pr_watch_prereqs: unexpected origin '$REMOTE_URL' in $REPO_DIR (expected $EXPECTED_ORIGIN or a legacy redirect URL)" >&2
        exit 1
        ;;
esac

git -C "$REPO_DIR" fetch -q origin main

(
    cd "$REPO_DIR"
    gh pr list \
        --state open \
        --json number,url,title,body,baseRefName,baseRefOid,headRefName,headRefOid,mergeable,author,statusCheckRollup,reviews,comments,isCrossRepository,headRepository,headRepositoryOwner \
        --limit 50 >/dev/null
)

echo "OK: origin=$REMOTE_URL and gh pr list succeeded in $REPO_DIR"
