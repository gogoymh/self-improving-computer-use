#!/bin/sh
# The workspace suite, after the desktop driver and the refusal tests this mission added.
# This file is not in the tree the mission started from, so the check fails there.
set -eu
cd "$(dirname "$0")/.."
for f in \
  crates/sicu-desktop/Cargo.toml \
  crates/sicu-mcp/tests/text_first.rs \
  crates/sicu-mcp/tests/absent_target.rs \
  crates/sicu-mcp/tests/driver_contract.rs \
  crates/sicu-mcp/tests/experience.rs
do
  if [ ! -f "$f" ]; then
    echo "check_wcd71_workspace: missing $f" >&2
    exit 1
  fi
done
exec cargo test --release --workspace
