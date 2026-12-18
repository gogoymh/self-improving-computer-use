# Reproduce the screen box experiment

The WCD-82 [ScreenSpot-v2 inputs and OCR comparison](../ocr/README.md) establish the image split, the fixed computer-use-2b-v1 checkpoint and the 48-candidate ceiling. The UI-Vision Basic validation rows come from the repository's existing split manifest. Their categories permit a separate check of buttons and input elements. Input manifests contain only screenshot paths, instructions and sample IDs. The scorer loads box and role annotations after prediction files have closed.

## Prepare and run

From the repository root, prepare the published decision weights in `artifacts/v1`. Install Pillow in the Python environment used for offline dataset conversion. If the cached ScreenSpot-v2 images are incomplete, download the archive once before running the commands below.

```sh
mkdir -p data/cache
curl -fLsS https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c/screenspotv2_image.zip -o data/cache/screenspotv2_image.zip
```

```sh
cargo build --release -p sicu-cli --features metal
work=target/screen-bbox-run
bin=target/release/sicu
python3 scripts/screen_bbox_bench.py inputs "$work"
python3 scripts/screen_bbox_bench.py fit "$work"
"$bin" --threads 4 screen_bbox init --stem artifacts/screen-bbox-v1/stem.safetensors --output "$work/initial.safetensors"
"$bin" --threads 4 screen_bbox train --checkpoint "$work/initial.safetensors" --dataset "$work/fit.json" --output "$work/tuned.safetensors" --epochs 4 --learning-rate 0.0003 --device cpu > "$work/train.json"
for split in val mobile uivision; do
  inputs=reports/locate/$split.jsonl
  if [ "$split" = uivision ]; then inputs="$work/uivision.jsonl"; fi
  for variant in initial tuned; do
    "$bin" --threads 4 screen_bbox locate --checkpoint "$work/$variant.safetensors" --model-dir artifacts/v1 --inputs "$inputs" --device metal --bbox-device cpu --budget 48 > "$work/$split-$variant.jsonl"
  done
done
python3 scripts/screen_bbox_bench.py score "$work" > "$work/benchmark.json"
"$bin" screen_bbox verify-package --package artifacts/screen-bbox-v1
```

The source snapshots, label hashes and approved asset list are in the [local package](../../../artifacts/screen-bbox-v1). New runs may produce slightly different timings and floating-point results. The published ONNX predictions come from WCD-82 and can also be regenerated with its documented commands.

To reproduce the stem conversion, use `scripts/convert_screen_bbox_stem.py` with Python `onnx==1.22.0` and the pinned detector export. The script checks the ONNX hash against `scripts/locate_paddle.json`. The Rust commands can use the packaged stem directly.

```sh
python3 scripts/convert_screen_bbox_stem.py det-inference.onnx regenerated-stem.safetensors
cargo test -p sicu-cli --test screen_bbox
cargo test -p sicu-mcp --test mcp_stdio --test locate_proposals
```

## Platform verification

| Path | What ran |
|---|---|
| Apple Silicon macOS 26.7.3 CPU | CLI fixture test with real training, save, reload, proposals and click selection. One screenshot also ran through the full published 2B CPU path |
| Apple Silicon macOS 26.7.3 Metal | Detector training and reload on the fixture. The full 2B decision model ran on all public benchmark rows with the CPU detector |
| Linux aarch64 | CLI fixture test in a Debian Lima VM using native Linux CPU |
| Windows ARM64 | The Windows CLI fixture test, including file writes, ran under Wine 11.21 on aarch64. The x86-64 Windows CLI and test cross-compiled |
| Intel macOS | CLI cross-check for `x86_64-apple-darwin` |
| CUDA | Device selection and kernels come from the existing Candle backend. CUDA execution was not measured |

The cross-platform fixture uses a tiny decision checkpoint and two drawn controls. The Apple Silicon benchmark uses the published full `computer-use-2b-v1` weights. On Windows the fixture first reproduced an access-denied error when the saver tried to rename a temporary file over an open checkpoint handle. Serializing through the existing handle and publishing once fixed the error.

## Training and scoring protocol

The training converter selects the 454 ScreenSpot-v2 `fit` annotation rows in `reports/split-manifest-v2.json`. After grouping and deduplication, the manifest has 286 images and 453 approved targets (252 text, 201 icon). It verifies each image against that manifest and excludes the hashes in the evaluation and confirm lists. All 286 images use partial coverage.

Four CPU epochs at learning rate 0.0003 updated on 234 images per epoch. The shared AdamW applied 936 updates over 2,492 positive anchor observations with zero background anchors. Mean training loss was 0.11190 in epoch 1 and 0.08462 in epoch 4. All six parameter tensors changed, including the transferred stem. The recorded run took 67.02 s and used 209.4 MiB peak RSS. [BENCHMARK.json](../../../artifacts/screen-bbox-v1/BENCHMARK.json) records the exact manifest and weight digests.

Each benchmark runs once per variant on an M5 Max with the native detector on CPU and a fixed Metal decision model. Candidate and total times are arithmetic means in milliseconds. They exclude screenshot decoding, checkpoint loading and output writing. The historical ONNX arm includes an OCR subprocess and its model-loading time per image. Compare those timings as whole procedures.

Center recall counts an available center inside the target. IoU@0.50 counts at least one detector box reaching 0.50 overlap with the target, excluding fallback grid cells. Click accuracy is the selected point inside the target, including abstentions in the denominator. ScreenSpot-v2's text and icon labels describe target appearance. UI-Vision's categories describe the annotated role. Its Input Elements category spans tool controls as well as editable fields. The four ScreenSpot-v2 search-entry fields were reviewed against the official boxes as an exploratory subgroup. The scorer reports both exact paired McNemar tests and per-item outcomes. Repeated images in the desktop splits make p values descriptive.

## Measured results

| Split | Method | Center recall | IoU@0.50 recall | Click accuracy | Candidate generation (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|
| ScreenSpot-v2 desktop/web | PP-OCRv6 ONNX + edges | 62/64 (96.9%) | 6/64 (9.4%) | 29/64 (45.3%) | 609.60 | 1425.36 |
| ScreenSpot-v2 desktop/web | Native before tuning | 59/64 (92.2%) | 5/64 (7.8%) | 32/64 (50.0%) | 42.76 | 790.62 |
| ScreenSpot-v2 desktop/web | **screen-bbox-v1** | 58/64 (90.6%) | 16/64 (25.0%) | 34/64 (53.1%) | 42.79 | 804.60 |
| ScreenSpot-v2 mobile | PP-OCRv6 ONNX + edges | 58/64 (90.6%) | 5/64 (7.8%) | 38/64 (59.4%) | 554.41 | 1384.26 |
| ScreenSpot-v2 mobile | Native before tuning | 45/64 (70.3%) | 2/64 (3.1%) | 29/64 (45.3%) | 87.70 | 1140.88 |
| ScreenSpot-v2 mobile | **screen-bbox-v1** | 46/64 (71.9%) | 9/64 (14.1%) | 27/64 (42.2%) | 84.92 | 1136.98 |
| UI-Vision Basic | Native before tuning | 34/64 (53.1%) | 24/64 (37.5%) | 3/64 (4.7%) | 58.75 | 956.42 |
| UI-Vision Basic | **screen-bbox-v1** | 30/64 (46.9%) | 16/64 (25.0%) | 3/64 (4.7%) | 55.98 | 1000.05 |

The ScreenSpot-v2 match at IoU 0.50 increased on desktop/web (paired p=0.0034) and mobile (p=0.0156). The desktop/web click change was +2/64 (p=0.8318). Mobile fell by 2/64 (p=0.8145) and remained below the WCD-82 ONNX result. UI-Vision center recall fell by 4/64 and overlap recall fell by 8/64 (p=0.0768 for overlap). Final clicks remained at 3/64. These results leave the candidate diagnostic.

### Evaluated target types

| Split and target | Method | Center recall | IoU@0.50 recall | Click accuracy |
|---|---|---:|---:|---:|
| ScreenSpot-v2 desktop/web icon | PP-OCRv6 ONNX + edges | 23/25 (92.0%) | 3/25 (12.0%) | 6/25 (24.0%) |
| ScreenSpot-v2 desktop/web icon | Native before tuning | 22/25 (88.0%) | 2/25 (8.0%) | 10/25 (40.0%) |
| ScreenSpot-v2 desktop/web icon | **screen-bbox-v1** | 21/25 (84.0%) | 8/25 (32.0%) | 11/25 (44.0%) |
| ScreenSpot-v2 desktop/web text | PP-OCRv6 ONNX + edges | 39/39 (100.0%) | 3/39 (7.7%) | 23/39 (59.0%) |
| ScreenSpot-v2 desktop/web text | Native before tuning | 37/39 (94.9%) | 3/39 (7.7%) | 22/39 (56.4%) |
| ScreenSpot-v2 desktop/web text | **screen-bbox-v1** | 37/39 (94.9%) | 8/39 (20.5%) | 23/39 (59.0%) |
| ScreenSpot-v2 search-entry fields | PP-OCRv6 ONNX + edges | 4/4 (100.0%) | 2/4 (50.0%) | 3/4 (75.0%) |
| ScreenSpot-v2 search-entry fields | Native before tuning | 3/4 (75.0%) | 1/4 (25.0%) | 3/4 (75.0%) |
| ScreenSpot-v2 search-entry fields | **screen-bbox-v1** | 4/4 (100.0%) | 1/4 (25.0%) | 2/4 (50.0%) |
| ScreenSpot-v2 mobile icon | PP-OCRv6 ONNX + edges | 24/30 (80.0%) | 4/30 (13.3%) | 8/30 (26.7%) |
| ScreenSpot-v2 mobile icon | Native before tuning | 20/30 (66.7%) | 2/30 (6.7%) | 8/30 (26.7%) |
| ScreenSpot-v2 mobile icon | **screen-bbox-v1** | 18/30 (60.0%) | 7/30 (23.3%) | 7/30 (23.3%) |
| ScreenSpot-v2 mobile text | PP-OCRv6 ONNX + edges | 34/34 (100.0%) | 1/34 (2.9%) | 30/34 (88.2%) |
| ScreenSpot-v2 mobile text | Native before tuning | 25/34 (73.5%) | 0/34 (0.0%) | 21/34 (61.8%) |
| ScreenSpot-v2 mobile text | **screen-bbox-v1** | 28/34 (82.4%) | 2/34 (5.9%) | 20/34 (58.8%) |
| UI-Vision Basic Button | Native before tuning | 22/38 (57.9%) | 17/38 (44.7%) | 3/38 (7.9%) |
| UI-Vision Basic Button | **screen-bbox-v1** | 18/38 (47.4%) | 14/38 (36.8%) | 2/38 (5.3%) |
| UI-Vision Basic Input Elements | Native before tuning | 11/20 (55.0%) | 6/20 (30.0%) | 0/20 (0.0%) |
| UI-Vision Basic Input Elements | **screen-bbox-v1** | 10/20 (50.0%) | 1/20 (5.0%) | 1/20 (5.0%) |
| UI-Vision Basic Menu | Native before tuning | 1/6 (16.7%) | 1/6 (16.7%) | 0/6 (0.0%) |
| UI-Vision Basic Menu | **screen-bbox-v1** | 2/6 (33.3%) | 1/6 (16.7%) | 0/6 (0.0%) |

With the final packaged weights, the CLI and MCP stdio returned the same first ScreenSpot-v2 validation box [682, 35, 765, 61] and click [724, 48]. The detector score was 0.7889. The MCP response identified the native checkpoint and marked the click diagnostic.

The full 2B CPU smoke run returned [829, 48] on the same image. The CPU engine uses F32, and the Metal 2B benchmark uses BF16. The benchmark comparison fixes the device and dtype within each paired run.
