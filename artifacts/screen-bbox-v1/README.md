---
license: apache-2.0
pipeline_tag: object-detection
tags:
  - computer-use
  - gui
  - rust
  - candle
---

# screen-bbox-v1

Local model package for the proposed Hugging Face ID `preconquer/screen-bbox-v1`. The Rust detector reads a screenshot and proposes UI regions for [computer-use-2b-v1](https://huggingface.co/preconquer/computer-use-2b-v1) to choose from. The detector runs from pixels alone. The decision model receives the instruction, screenshot and candidate boxes.

## Inputs and outputs

- `predict` takes one PNG, JPEG or WebP screenshot. It emits candidate boxes `[x1,y1,x2,y2]` in 0–1000 capture coordinates, with `confidence` in [0,1] in descending order. This score ranks object proposals. It has no confidence calibration.
- `locate` returns the same kind of box for the selected proposal and its center as `result.point`. It also returns the detector and decision-checkpoint fingerprints and separate decision probabilities. The diagnostic candidate trace follows the existing cu_locate schema and stores its box corners in 0–1 units. The native CLI can run from a standalone screenshot and instruction without AX or an OCR subprocess.
- This checkpoint is class-agnostic. Text boxes are pixel regions. A separate OCR recognizer can transcribe text for consumers that need strings.

## Run locally

From the Self-Improving Computer Use repository root, build the CPU CLI on macOS, Windows or Linux. Use `--features metal` on Apple Silicon or `--features cuda` on a CUDA host to enable the corresponding engine backends.

```sh
cargo build --release -p sicu-cli
sicu screen_bbox verify-package --package artifacts/screen-bbox-v1
sicu screen_bbox predict --checkpoint artifacts/screen-bbox-v1/model.safetensors --image screen.png --device cpu
sicu screen_bbox locate --checkpoint artifacts/screen-bbox-v1/model.safetensors --model-dir artifacts/v1 --image screen.png --instruction "Click Save" --device auto
```

Use `target/release/sicu` or `target\release\sicu.exe` if the binary is outside your PATH. Set `--bbox-device auto` on `locate` to enable device probing for the detector. Detector weights and math use F32 across backends.

For MCP use `sicu mcp_serve --model-dir artifacts/v1 --screen-bbox-checkpoint artifacts/screen-bbox-v1/model.safetensors`. Call `cu_locate` with `image_path` or `image_base64`, `instruction` and `proposal_strategy: "bbox"`. The bbox procedure is diagnostic and reports `act: false`.

## Fine-tune with approved boxes

The `sicu-screen-bbox/1` JSON manifest specifies images and their annotated boxes. Image paths are relative to the manifest location or absolute. `role` is optional annotation metadata. Each box represents an approved visible region in the original image's 0–1000 capture coordinates.

```json
{
  "schema": "sicu-screen-bbox/1",
  "images": [
    {
      "image": "samples/dialog.png",
      "coverage": "partial",
      "boxes": [
        {"bbox": [120, 300, 420, 395], "role": "input"},
        {"bbox": [710, 801, 850, 870], "role": "button"}
      ]
    }
  ]
}
```

Use `partial` when some visible elements lack labels. Unmatched proposals in those images produce no training gradient. Use `exhaustive` only when every in-scope element is annotated. The engine uses low-overlap anchors as background in exhaustive images. It ignores ambiguous overlaps. An empty exhaustive record is valid for a verified background image. Click-only records need actual box annotations before inclusion.

```sh
sicu screen_bbox init --stem artifacts/screen-bbox-v1/stem.safetensors --output initial.safetensors
sicu --threads 4 screen_bbox train --checkpoint initial.safetensors --dataset boxes.json --output tuned.safetensors --epochs 4 --learning-rate 0.0003 --device cpu
sicu screen_bbox predict --checkpoint tuned.safetensors --image screen.png
```

Start from the packaged model for additional tuning. The output must be a new path. Training is explicit and does not read the MCP collection, traces or local experience store. Keep your own screenshots, annotation manifests and checkpoints derived from private images outside the public package.

## Lineage and license

Open source under Apache 2.0. The first 24 fused convolution filters and biases come from the Apache-2.0 [official PP-OCRv6 Small ONNX detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/tree/28fe5895c24fd108c19eb3e8479f4ab385fbfc62). They operate on patches from the existing multiscale Rust edge proposals. The objectness head and box offsets start fresh. The same Rust network learns the stem, hidden layer, ranking scores and coordinate offsets with Candle backpropagation and the engine's AdamW. The PP-OCRv6 DB head and OCR recognizer are outside this model.

The separately published Paddle training download was reviewed. Its external file has a content digest and no pinned revision or matching licensed copy in the Hub model repository. The official inference archive was verified against the Apache-2.0 Hub files. The converted stem comes from the licensed ONNX repository. See the exact file hashes and decisions in [PROVENANCE.json](PROVENANCE.json), with [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Evaluation

See [BENCHMARK.json](BENCHMARK.json) and the [reproduction procedure](https://github.com/gogoymh/self-improving-computer-use/tree/main/reports/locate/screen-bbox).

The public ScreenSpot-v2 desktop and web training split supplied 453 approved boxes across 286 images. All images had partial annotations. Rust/Candle updated all six parameter tensors in four CPU epochs. The evaluation held the released 2B weights fixed and used the same screenshots, instructions and 48-candidate ceiling before and after tuning.

| Split | Center recall, before → after | IoU@0.50, before → after | Click accuracy, before → after |
|---|---:|---:|---:|
| ScreenSpot-v2 desktop/web | 59/64 (92.2%) → 58/64 (90.6%) | 5/64 (7.8%) → 16/64 (25.0%) | 32/64 (50.0%) → 34/64 (53.1%) |
| ScreenSpot-v2 mobile | 45/64 (70.3%) → 46/64 (71.9%) | 2/64 (3.1%) → 9/64 (14.1%) | 29/64 (45.3%) → 27/64 (42.2%) |
| UI-Vision Basic | 34/64 (53.1%) → 30/64 (46.9%) | 24/64 (37.5%) → 16/64 (25.0%) | 3/64 (4.7%) → 3/64 (4.7%) |

The box-overlap gain on ScreenSpot-v2 did not establish a final click accuracy gain. Mobile clicks fell by two and the PP-OCRv6 ONNX comparison hit 38/64. UI-Vision overlap recall fell from 24/64 to 16/64. The report breaks results down by text, icons, buttons, menu controls, input elements and four visually checked search fields. The current model is an experimental local candidate.

An element can be missed when the initial edge proposals miss its region. The confidence reflects the training annotations and can over-rank similar-looking controls. Image crops and screenshot coordinates belong to the original capture. The locator's click point still requires the decision model to identify the instructed target.
