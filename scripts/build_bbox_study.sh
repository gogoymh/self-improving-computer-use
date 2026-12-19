#!/bin/sh
# Rebuild the primary study separately from the later development ranking correction.
set -eu
cd "$(git rev-parse --show-toplevel)"
private="$PWD/data/cache/wcd95"
mkdir -p "$private/study-source" "$private/study-bin"
if test -e "$private/study-bin/sicu" || test -e "$private/study-bin/bbox_standalone"; then
    test -x "$private/study-bin/sicu" && test -x "$private/study-bin/bbox_standalone"
    exit
fi
git archive 1019202 | tar -x -C "$private/study-source"
CARGO_TARGET_DIR="$private/study-target" cargo build --locked --release --manifest-path "$private/study-source/Cargo.toml" -p sicu-cli --features metal --bin sicu --example bbox_standalone
cp "$private/study-target/release/sicu" "$private/study-bin/sicu"
cp "$private/study-target/release/examples/bbox_standalone" "$private/study-bin/bbox_standalone"
