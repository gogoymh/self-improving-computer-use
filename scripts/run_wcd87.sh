#!/usr/bin/env bash
set -euo pipefail

work=${WCD87_WORK:-target/wcd87}
base=${WCD87_BASE:-$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b}
split=${1:?use dev or test}
case $split in
  dev|test) ;;
  *) exit 2 ;;
esac
python3 scripts/check_wcd87.py "run-$split" "$work" "$base"
bin=target/release/examples/blind_locate
dir="$work/predictions-$split"
mkdir "$dir"
for arm in initial tile screen base tuned; do
  set -- --inputs "$work/$split-blind.jsonl"
  case $arm in
    initial) set -- "$@" --model artifacts/v1 --source bbox --detector "$work/initial.safetensors";;
    tuned) set -- "$@" --model artifacts/v1 --source bbox --detector artifacts/screen-bbox-v1/model.safetensors;;
    base) set -- "$@" --model "$base" --source bbox --detector artifacts/screen-bbox-v1/model.safetensors;;
    *) set -- "$@" --model artifacts/v1 --source "$arm";;
  esac
  "$bin" "$@" > "$dir/$arm.jsonl"
done
