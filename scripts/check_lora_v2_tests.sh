#!/bin/sh
# The swapped-instruction loss tests and the layer-LoRA run that judges them.
# Missing any of these functions is a failure, including on a tree from before this work.
# A test binary that compiles to nothing (metal feature off) must fail too: cargo exits 0
# when a filter matches no test.
set -eu
cd "$(dirname "$0")/.."
check() {
  grep -q "$2" "$1" || {
    echo "check_lora_v2_tests: $1 has no $2" >&2
    exit 1
  }
}
check crates/sicu-engine/tests/lora_train.rs "fn decision_verify_and_swapped_losses_match_finite_differences"
check crates/sicu-engine/tests/lora_train.rs "fn swapped_penalty_is_zero_at_or_below_the_base_probability"
check crates/sicu-engine/tests/lora_train.rs "fn swapped_penalty_stops_the_answer_from_rising_without_its_instruction"
check crates/sicu-engine/tests/metal_training_memory.rs "fn decision_verify_and_swapped_steps_keep_memory_flat_on_metal"
check crates/sicu-tune/tests/layer_lora.rs "fn swapped_penalty_run_saves_checkpoints_and_rejudges_them_at_merge_scales"

# One codegen job, no thin LTO: a full release link otherwise peaks past the memory guard
# while a training run is resident. The tests still build with opt-level 3.
export CARGO_BUILD_JOBS=1
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16

run() {
  log=$(mktemp)
  if ! cargo test "$@" >"$log" 2>&1; then
    cat "$log" >&2
    echo "check_lora_v2_tests: cargo test failed" >&2
    rm -f "$log"
    exit 1
  fi
  if grep -q "running 0 tests" "$log"; then
    cat "$log" >&2
    echo "check_lora_v2_tests: a test binary ran no tests" >&2
    rm -f "$log"
    exit 1
  fi
  cat "$log"
  rm -f "$log"
}

run --release -p sicu-engine --features metal \
  --test lora_train --test metal_training_memory -- \
  --test-threads=1 --exact \
  decision_verify_and_swapped_losses_match_finite_differences \
  swapped_penalty_is_zero_at_or_below_the_base_probability \
  swapped_penalty_stops_the_answer_from_rising_without_its_instruction \
  decision_verify_and_swapped_steps_keep_memory_flat_on_metal

run --release -p sicu-tune --test layer_lora -- \
  --test-threads=1 --exact \
  swapped_penalty_run_saves_checkpoints_and_rejudges_them_at_merge_scales

echo "check_lora_v2_tests: ok"
