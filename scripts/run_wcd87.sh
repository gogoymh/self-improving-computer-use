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
  model=artifacts/v1
  detector=()
  case $arm in
    initial) source=bbox; detector=(--detector "$work/initial.safetensors");;
    tuned) source=bbox; detector=(--detector artifacts/screen-bbox-v1/model.safetensors);;
    base) source=bbox; model=$base; detector=(--detector artifacts/screen-bbox-v1/model.safetensors);;
    *) source=$arm;;
  esac
  "$bin" --inputs "$work/$split-blind.jsonl" --model "$model" --source "$source" "${detector[@]}" > "$dir/$arm.jsonl"
done
