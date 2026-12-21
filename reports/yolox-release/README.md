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

## Integrated evaluation: screen-bbox-v1 + computer-use-2b-v1

Three separate experiments. Experiment 1 measures the detector alone, experiment 2 measures the decision model alone on perfect candidates, and experiment 3 combines them.

### Experiment 1: screen-bbox-v1 alone (screenshot only)

The detector reads only screenshot pixels; no decision model takes part. Recall@K counts screens whose target overlaps one of the first K boxes at IoU ≥ 0.5. Center hit counts screens where a box center lies inside the target; pixel hit uses the rounded click pixel. Both detectors ran on the same splits with the same scorer on Apple Metal, and predictions were sealed before scoring.

| Split | Detector | Screens | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | Previous screen-bbox-v1 (anchor) | 300 | 11.00% | 18.33% | 26.00% | 32.67% | 0.3363 | 68.67% | 69.00% | 79.0 | 209.1 | 129 |
| Development | **screen-bbox-v1 (ours)** | **300** | **0.00%** | **0.33%** | **8.33%** | **10.67%** | **0.1329** | **28.00%** | **28.67%** | **87.5** | **91.9** | **144** |
| Extension | Previous screen-bbox-v1 (anchor) | 50 | 8.00% | 10.00% | 12.00% | 12.00% | 0.1298 | 26.00% | 26.00% | 334.0 | 623.8 | 367 |
| Extension | **screen-bbox-v1 (ours)** | **50** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.0132** | **6.00%** | **6.00%** | **70.9** | **98.8** | **253** |
| Holdout | Previous screen-bbox-v1 (anchor) | 6 | 16.67% | 33.33% | 50.00% | 66.67% | 0.5675 | 100.00% | 100.00% | 209.5 | 730.3 | 188 |
| Holdout | **screen-bbox-v1 (ours)** | **6** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.0370** | **16.67%** | **16.67%** | **74.2** | **94.7** | **153** |

Released minus previous detector: development -22.00 pp Recall@48 and -117.2 ms p95; extension -12.00 pp Recall@48 and -525.1 ms p95; holdout -66.67 pp Recall@48 and -635.6 ms p95.

### Experiment 2: computer-use-2b-v1 alone (perfect candidates)

These are selection accuracies **given perfect candidates**: each question lists the verified ground-truth candidate boxes in a fixed order with the answer hidden, on the 1,050-sample confirm split (150 per benchmark). They do not include detection. The comparison models are in [What the weight edit adds](#what-the-weight-edit-adds) on the repository page.

| Selection with perfect candidates | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| **computer-use-2b-v1 (ours)** | **72.19%** <sub>[69.4, 74.8]</sub> | **88.00%** <sub>[85.9, 89.8]</sub> | **92.86%** <sub>[91.1, 94.3]</sub> |

Per benchmark, computer-use-2b-v1 (ours), accuracy (%), n = 150 per benchmark:

| Procedure | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One pass | 82.0 | 67.3 | 80.0 | 88.7 | 59.3 | 68.0 | 60.0 | 72.2 |
| Shortlist verification | 97.3 | 94.7 | 84.0 | 96.7 | 80.0 | 92.0 | 71.3 | 88.0 |
| Every candidate verified | 99.3 | 94.7 | 90.0 | 96.7 | 95.3 | 96.7 | 77.3 | 92.9 |

\* Holdout benchmark, never used for fitting the weights.

### Experiment 3: screen-bbox-v1 + computer-use-2b-v1 (integrated)

Each model is judged only by its own experiment. The combined score is not used to judge either model or to select a model. The decision model is fixed to the public computer-use-2b-v1 and only the detector changes. Both pairs saw the same 96 held-out WebClick screens (agent browsing 32, calendars 32, human browsing 32), the same instructions and the same inference procedure: pixels and instruction only, at most 48 detector boxes, Shortlist verification, the calibrated gate book, detector on CPU F32 and the 2B model on Metal BF16. None of the screens matches a detector training, selection, extension or holdout screen, or a decision-model fit, select, gate or confirm screen, by ID, content hash or near-duplicate hash. Predictions were written and hashed before the labels were read.

Click hit is the share of screens where the chosen point lies inside the target. Target reachable means some candidate point lies inside it. Gate allowed counts confident predictions under the calibrated gate; wrong allowed is the misclick rate over all screens. The current `cu_locate` policy keeps native detector paths diagnostic, so it allowed 0 clicks for both detectors. No click was sent to the OS, so OS execution success was not measured.

| Detector + computer-use-2b-v1 | Click hit (95% CI) | Target reachable | Correct when reachable | Gate allowed | Wrong allowed (misclick) | Gate abstained | OS execution | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous screen-bbox-v1 (anchor) | 29/96 (30.21%) [20.83%, 39.58%] | 56/96 (58.33%) | 29/56 (51.79%) | 21/96 (21.88%) | 8/96 (8.33%) | 75 | Not run | 1328.8 / 2077.2 |
| **screen-bbox-v1 (ours)** | **3/96 (3.12%) [0.00%, 7.29%]** | **17/96 (17.71%)** | **3/17 (17.65%)** | **8/96 (8.33%)** | **6/96 (6.25%)** | **88** | **Not run** | **1924.2 / 2665.7** |

Against the previous anchor detector, click hit changes by -27.08 pp [-36.46, -17.71] (1 screen gained, 27 lost, exact McNemar p = 2.2e-07). The difference is significant at p < 0.05. Target reachability changes by -40.62 pp (exact McNemar p = 4.0e-08). With the released detector, 79 of 96 targets had no candidate point before selection (previous: 40), and the 2B model chose wrongly on 14 of the 17 reachable targets (previous: 27 of 56). Latency includes detector inference on CPU; experiment 1 timed the detectors on Metal. Earlier WebClick tables in this project used an older anchor checkpoint and gate book, so their numbers are not comparable with these.

Where each screen was lost:

| Detector + computer-use-2b-v1 | Hit | Detection miss | 2B wrong choice | Error | Allowed, correct | Allowed, wrong | Abstained, correct | Abstained, wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous screen-bbox-v1 (anchor) | 29 | 40 | 27 | 0 | 13 | 8 | 16 | 59 |
| **screen-bbox-v1 (ours)** | **3** | **79** | **14** | **0** | **2** | **6** | **1** | **87** |

By cohort:

| Cohort | Detector + computer-use-2b-v1 | Click hit (95% CI) | Target reachable | Correct when reachable | Gate allowed | Wrong allowed | Mean / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Agent browsing | Previous screen-bbox-v1 (anchor) | 10/32 (31.25%) [15.62%, 46.88%] | 17/32 (53.12%) | 10/17 (58.82%) | 6/32 (18.75%) | 2/32 (6.25%) | 1492.6 / 2222.0 |
| Agent browsing | **screen-bbox-v1 (ours)** | **1/32 (3.12%) [0.00%, 9.38%]** | **6/32 (18.75%)** | **1/6 (16.67%)** | **5/32 (15.62%)** | **4/32 (12.50%)** | **1965.9 / 3180.9** |
| Calendars | Previous screen-bbox-v1 (anchor) | 9/32 (28.12%) [12.50%, 43.75%] | 17/32 (53.12%) | 9/17 (52.94%) | 10/32 (31.25%) | 4/32 (12.50%) | 1114.0 / 1762.4 |
| Calendars | **screen-bbox-v1 (ours)** | **1/32 (3.12%) [0.00%, 9.38%]** | **2/32 (6.25%)** | **1/2 (50.00%)** | **2/32 (6.25%)** | **2/32 (6.25%)** | **1907.6 / 2592.9** |
| Human browsing | Previous screen-bbox-v1 (anchor) | 10/32 (31.25%) [15.62%, 46.88%] | 22/32 (68.75%) | 10/22 (45.45%) | 5/32 (15.62%) | 2/32 (6.25%) | 1379.7 / 2131.4 |
| Human browsing | **screen-bbox-v1 (ours)** | **1/32 (3.12%) [0.00%, 9.38%]** | **9/32 (28.12%)** | **1/9 (11.11%)** | **1/32 (3.12%)** | **0/32 (0.00%)** | **1899.3 / 2786.3** |

Per cohort, ours minus previous click hit: agent browsing -28.12 pp (p = 0.0117); calendars -25.00 pp (p = 0.0078); human browsing -28.12 pp (p = 0.0039).

Detector boxes in the same run (fallback grid excluded):

| Detector | Center hit at 8 / 16 / 32 / 48 | IoU ≥ 0.5 at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Previous screen-bbox-v1 (anchor) | 15 / 25 / 43 / 56 of 96 | 5 / 9 / 16 / 22 of 96 | 0.2665 |
| **screen-bbox-v1 (ours)** | **4 / 4 / 8 / 17 of 96** | **0 / 0 / 1 / 2 of 96** | **0.0582** |

[Protocol, leakage audit, sealed predictions and checks](https://github.com/gogoymh/self-improving-computer-use/blob/preconquer-gogoymh/reports/integrated-v1/README.md).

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
