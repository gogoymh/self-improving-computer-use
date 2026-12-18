#!/usr/bin/env bash
# From the repository root, with WCD-81's inputs, English Tesseract and public v1.
set -euo pipefail
work=${1:-target/wcd82}
export SICU_OCR_DIR="$work/models" SICU_OCR_PYTHON="$work/env/bin/python"
mkdir -p "$work"
if [[ ! -x "$SICU_OCR_PYTHON" ]]; then
  uv venv --python 3.12.16 "$work/env"
fi
uv pip install --python "$SICU_OCR_PYTHON" -r scripts/locate_paddle_requirements.txt
"$SICU_OCR_PYTHON" -I scripts/locate_paddle.py "$SICU_OCR_DIR" --download
"$SICU_OCR_PYTHON" scripts/test_locate_paddle.py
tesseract --version
python3 scripts/locate_inputs.py
cargo build --release -p sicu-mcp --features metal --example locate_measure
budget=$(python3 scripts/build_locate_ocr.py budget "$work")
for split in val mobile; do
  for engine in tesseract paddle; do
    /usr/bin/time -l target/release/examples/locate_measure screen "$budget" "$engine" \
      < "reports/locate/$split.jsonl" > "$work/$split-$engine-$budget.jsonl" \
      2> "$work/$split-$engine.log" || { cat "$work/$split-$engine.log" >&2; exit 1; }
  done
  python3 scripts/build_locate_ocr.py "$split" "$work"
done
