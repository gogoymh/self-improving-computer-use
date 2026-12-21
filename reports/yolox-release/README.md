---
license: apache-2.0
library_name: sicu
pipeline_tag: object-detection
tags:
- gui
- screen-understanding
- computer-use
- yolox
---

# screen-bbox-v1

Screenshot-only UI region proposals for [Self-Improving Computer Use](https://github.com/gogoymh/self-improving-computer-use). The detector takes a screenshot and returns up to 48 boxes ranked by objectness. It reads no instruction, OCR, DOM or accessibility data.

Open source under Apache 2.0.

## Results

Recall@K counts screens whose target element overlaps one of the first K boxes at IoU ≥ 0.5. Center hit is the share of screens where some box center lies inside the target; pixel hit uses the rounded click pixel. Every number below was measured on Apple Metal with sealed predictions (written and hashed before scoring).

This release replaces the previous anchor detector. Its Recall@48 is lower on development, extension and holdout; see Limitations.

### Development (300)

| Model | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Previous screen-bbox-v1 (anchor) | 11.00% | 18.33% | 26.00% | 32.67% | 0.3363 | 68.67% | 69.00% | 79.0 | 209.1 |
| **screen-bbox-v1 (ours)** | **0.00%** | **0.33%** | **8.33%** | **10.67%** | **0.1329** | **28.00%** | **28.67%** | **87.5** | **91.9** |

Recall@48 is 22.00 pp lower than the previous anchor detector on 300 screens. Peak RSS 144 MiB, Metal allocation 86 MiB.

### Extension (50)

| Model | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Previous screen-bbox-v1 (anchor) | 8.00% | 10.00% | 12.00% | 12.00% | 0.1298 | 26.00% | 26.00% | 334.0 | 623.8 |
| **screen-bbox-v1 (ours)** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.0132** | **6.00%** | **6.00%** | **70.9** | **98.8** |

Recall@48 is 12.00 pp lower than the previous anchor detector on 50 screens. Peak RSS 253 MiB, Metal allocation 86 MiB.

### Holdout (6)

| Model | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Previous screen-bbox-v1 (anchor) | 16.67% | 33.33% | 50.00% | 66.67% | 0.5675 | 100.00% | 100.00% | 209.5 | 730.3 |
| **screen-bbox-v1 (ours)** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.0370** | **16.67%** | **16.67%** | **74.2** | **94.7** |

Recall@48 is 66.67 pp lower than the previous anchor detector on 6 screens. Peak RSS 153 MiB, Metal allocation 86 MiB.

### Development Recall@48 by target type

| Type | Screens | Previous (anchor) | screen-bbox-v1 (ours) |
|---|---|---|---|
| icon | 4 | 25.00% | 0.00% |
| mixed | 46 | 10.87% | 13.04% |
| text | 245 | 37.55% | 10.61% |
| unclear | 5 | 0.00% | 0.00% |

## Model

- Architecture: YOLOX-S (`yolox_s_ui_v2`), one objectness channel and four box channels per cell at strides 8, 16 and 32, Squared ReLU bounded at 8, per-frame normalization.
- Parameters: 8,051,023; weights `model.safetensors` (30.8 MiB, F32).
- Input: the screenshot letterboxed to 640 × 640. Output: up to 48 boxes in 0–1000 screen coordinates after NMS at IoU 0.55.
- Initialization: seeded random initialization of the official Megvii YOLOX-S topology. No pretrained weights.
- Training: 20,000 screen exposures (4 epochs of 10,000 screenshots, 2,500 AdamW steps of 8 screens), learning rate 0.001, Metal F32. Selected epoch: 2 by development Recall@48.

## Reproduce

```bash
cargo build --release -p sicu-cli --features metal
cargo build --release -p sicu-cli --features metal --example bbox_standalone
python3 scripts/run_yolox_release.py lock
python3 scripts/run_yolox_release.py train
python3 scripts/run_yolox_release.py final
python3 scripts/run_yolox_release.py report
python3 scripts/run_yolox_release.py package
python3 scripts/check_bbox_release.py package
```

Predict on one screenshot:

```bash
sicu screen_bbox predict --checkpoint model.safetensors --image screen.png --device metal
```

## Limitations

- On development, 232 of 300 targets had no decoded box at IoU ≥ 0.5 before ranking, 37 had one ranked below the first 48 by objectness, and 0 were lost to NMS. Box regression, not ranking, is the main gap to the previous detector.
- Training screens are partially annotated. Unlabeled area is only a 0.1-weighted negative, so precision and AP are not reported.
- The holdout has 6 screens and the extension 50, so their intervals are wide.
- Weakest development types with at least 5 screens: unclear (0.00% Recall@48 on 5 screens), text (10.61% Recall@48 on 245 screens).
- Measured on one Apple M5 Max; latency differs on other hardware.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`. The YOLOX-S topology is adapted from Megvii YOLOX 0.3.0 (Apache 2.0).
