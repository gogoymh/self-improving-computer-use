#!/bin/sh
set -eu

REPO_DIR="${1:-.}"
EXPECTED_REPO="gogoymh/free-self-improving-computer-use"
# The planned name of the repository once the user renames it on GitHub.
PLANNED_REPO="gogoymh/self-improving-computer-use"
EXPECTED_ORIGIN="git@github.com:$EXPECTED_REPO.git"

if [ ! -d "$REPO_DIR" ]; then
    echo "check_pr_watch_prereqs: directory not found: $REPO_DIR" >&2
    exit 1
fi

REMOTE_URL="$(git -C "$REPO_DIR" remote get-url origin 2>/dev/null || true)"
if [ -z "$REMOTE_URL" ]; then
    echo "check_pr_watch_prereqs: no git remote 'origin' configured in $REPO_DIR (expected $EXPECTED_ORIGIN)" >&2
    exit 1
fi

# Earlier names of the repository redirect to it on GitHub; ask GitHub instead of listing them.
if [ "$REMOTE_URL" != "$EXPECTED_ORIGIN" ]; then
    REMOTE_REPO="$(printf '%s\n' "$REMOTE_URL" | sed -E 's#^(git@github\.com:|ssh://git@github\.com/|https://github\.com/)##; s#\.git$##; s#/$##')"
    RESOLVED_REPO="$(gh repo view "$REMOTE_REPO" --json nameWithOwner -q .nameWithOwner 2>/dev/null || true)"
    if [ "$RESOLVED_REPO" != "$EXPECTED_REPO" ] && [ "$RESOLVED_REPO" != "$PLANNED_REPO" ]; then
        echo "check_pr_watch_prereqs: origin '$REMOTE_URL' in $REPO_DIR is not $EXPECTED_REPO, $PLANNED_REPO or an earlier name that redirects to them (GitHub answered '${RESOLVED_REPO:-nothing}')" >&2
        exit 1
    fi
fi

git -C "$REPO_DIR" fetch -q origin main

(
    cd "$REPO_DIR"
    gh pr list \
        --state open \
        --json number,url,title,body,baseRefName,baseRefOid,headRefName,headRefOid,mergeable,author,statusCheckRollup,reviews,comments,isCrossRepository,headRepository,headRepositoryOwner \
        --limit 50 >/dev/null
)

echo "OK: origin=$REMOTE_URL and gh pr list succeeded in $REPO_DIR"
