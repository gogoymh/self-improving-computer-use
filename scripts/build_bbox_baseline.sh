#!/bin/sh
# Compile the archived detector with the same screenshot-only measurement harness.
set -eu
cd "$(git rev-parse --show-toplevel)"
root="$PWD"
legacy="$root/data/cache/wcd95/legacy-source"
mkdir -p "$legacy"
git archive baefbea Cargo.toml Cargo.lock crates scripts recipes reports/wcd87/card-results.md | tar -x -C "$legacy"
cp crates/sicu-cli/examples/bbox_standalone.rs "$legacy/crates/sicu-cli/examples/"
CARGO_TARGET_DIR="$root/data/cache/wcd95/legacy-target" cargo build --locked --release --manifest-path "$legacy/Cargo.toml" -p sicu-cli --features metal --example bbox_standalone
