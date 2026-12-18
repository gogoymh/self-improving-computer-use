#!/usr/bin/env bash
# Run from the repository root with artifacts/v1, ScreenSpot-v2 and English Tesseract.
set -euo pipefail
work=${1:-target/wcd81}
mkdir -p "$work"
export SICU_ICON_PYTHON="$work/onnx/bin/python" SICU_ICON_MODEL="$work/icons.onnx"
if [[ ! -x "$SICU_ICON_PYTHON" ]]; then
  uv venv --python 3.12 "$work/onnx"
fi
uv pip install --python "$SICU_ICON_PYTHON" numpy==2.2.6 onnxruntime==1.22.1 pillow==11.3.0
if [[ ! -f "$SICU_ICON_MODEL" ]]; then
  curl -fsSL --retry 2 https://huggingface.co/onnx-community/OmniParser-v2.0_icon_detect/resolve/f0fbccdf5f56c2a689f669b95cb4f67bcf4e12b1/onnx/model.onnx -o "$SICU_ICON_MODEL"
fi
tesseract --version
python3 scripts/locate_inputs.py
cargo build --release -p sicu-mcp --features metal --example locate_measure

measure() {
  target/release/examples/locate_measure "$2" "$3" < "reports/locate/$1.jsonl" > "$work/$1-$2-$3.jsonl"
}
for strategy in tile screen icons; do
  for budget in 48 12; do
    measure val "$strategy" "$budget"
  done
done
read -r challenger budget < <(python3 scripts/build_locate_report.py val "$work")
measure mobile tile "$budget"
measure mobile "$challenger" "$budget"
# Secondary comparison at the same frozen budget.
if [[ "$challenger" == icons ]]; then
  measure mobile screen "$budget"
else
  measure mobile icons "$budget"
fi
python3 scripts/build_locate_report.py mobile "$work"
