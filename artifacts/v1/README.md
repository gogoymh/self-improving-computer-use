---
license: apache-2.0
base_model: vllm-sr/d3.1-nano
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - computer-use
  - decision-model
  - weight-space-programming
  - system-one
  - multimodal
  - preconquer
---

<div align="center">

<img src="assets/banner.svg" alt="Self-Improving Computer Use: a cursor made of weight tiles misses a target, rewrites a few of its own tiles, and hits it on the third try" width="100%" />

<h1>Self-Improving Computer Use</h1>

**Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models**

**`preconquer/computer-use-2b-v1`** — System-1 UI action-selection model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).

</div>

- **License**: [Apache 2.0](LICENSE)
- **GitHub**: [gogoymh/self-improving-computer-use](https://github.com/gogoymh/self-improving-computer-use)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)
- **Compatibility**: standard BF16 backbone weights with the original d3.1-nano tensor schema and readout.

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):
- **model.safetensors (rank-16 LoRA merged into all 24 text layers after one epoch)**. The vision encoder and readout retain their upstream weights.

## What the weight edit adds

Scores come from a fresh, image-disjoint confirm split (`reports/split-manifest-v2.json`: 1,050 samples, 150 from each of 7 vision benchmarks). The LoRA checkpoint ran after the comparison models on the same machine. They are multiple-choice candidate-selection accuracy, not each benchmark's official metric, so they cannot be compared with official leaderboard SOTA.

Each cell is Macro Avg (7) with its 95% Wilson CI in small type. Columns are inference procedures, so compare down a column. Bold is the best in its column. Every model is measured with every procedure.

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | 68.86% <sub>[66.0, 71.6]</sub> | 84.48% <sub>[82.2, 86.5]</sub> | 89.24% <sub>[87.2, 91.0]</sub> |
| d3.1-nano (base) | 55.71% <sub>[52.7, 58.7]</sub> | 84.67% <sub>[82.4, 86.7]</sub> | 86.57% <sub>[84.4, 88.5]</sub> |
| **computer-use-2b-v1 (ours)** | **72.19%** <sub>[69.4, 74.8]</sub> | **88.00%** <sub>[85.9, 89.8]</sub> | **92.86%** <sub>[91.1, 94.3]</sub> |

With every candidate verified, computer-use-2b-v1 scores +3.62 pp against VLX-Decide-2B (30 lost / 68 won, exact McNemar p = 0.0002): computer-use-2b-v1 is significantly better.

Per benchmark: accuracy (%), n = 150 per benchmark. Avg is Macro Avg (7). Rows are grouped by procedure; bold is the best in its column within a procedure.

| Model | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **One pass** | | | | | | | | |
| VLX-Decide-2B | 80.0 | 57.3 | 76.0 | 78.7 | 57.3 | **74.7** | 58.0 | 68.9 |
| d3.1-nano (base) | 68.0 | 42.0 | 65.3 | 68.0 | 38.7 | 57.3 | 50.7 | 55.7 |
| **computer-use-2b-v1 (ours)** | **82.0** | **67.3** | **80.0** | **88.7** | **59.3** | 68.0 | **60.0** | **72.2** |
| **Shortlist verification** | | | | | | | | |
| VLX-Decide-2B | 92.7 | 87.3 | **86.7** | 86.0 | 73.3 | 88.0 | **77.3** | 84.5 |
| d3.1-nano (base) | 93.3 | 90.0 | 77.3 | 88.0 | **81.3** | 88.7 | 74.0 | 84.7 |
| **computer-use-2b-v1 (ours)** | **97.3** | **94.7** | 84.0 | **96.7** | 80.0 | **92.0** | 71.3 | **88.0** |
| **Every candidate verified** | | | | | | | | |
| VLX-Decide-2B | 96.7 | 90.0 | **92.0** | 89.3 | 84.7 | 92.7 | **79.3** | 89.2 |
| d3.1-nano (base) | 97.3 | 89.3 | 78.7 | 92.0 | 83.3 | 91.3 | 74.0 | 86.6 |
| **computer-use-2b-v1 (ours)** | **99.3** | **94.7** | 90.0 | **96.7** | **95.3** | **96.7** | 77.3 | **92.9** |

\* Holdout benchmark, never used for fitting the weights.

GUI-360°, in the earlier `test` split, is not in the confirm split: its samples have no screenshots, and every confirm sample needs a real one (`scripts/prepare_v2_dataset.py`).

Holdout (3), the benchmarks never used for fitting (UI-Vision, VenusBench-GD, OmniAct), in the Macro Avg (7) layout:

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | **63.33%** | 79.56% | 85.56% |
| d3.1-nano (base) | 48.89% | **81.33%** | 82.89% |
| **computer-use-2b-v1 (ours)** | 62.44% | 81.11% | **89.78%** |

Cost per question, over the models measured with each procedure. VLX-Decide-2B's every-candidate latency comes from its later run, not interleaved with the others:

| Procedure | Avg passes | Avg latency |
|---|---:|---:|
| One pass | 1.00 | 509–526 ms |
| Shortlist verification | 2.74–4.14 | 849–1166 ms |
| Every candidate verified | 8.85 | 1788–2195 ms |

computer-use-2b-v1 against d3.1-nano on the same questions:

- **One pass**: +16.48 pp, significant (exact McNemar p < 0.0001).
- **Shortlist verification**: +3.33 pp, significant (exact McNemar p = 0.0046).
- **Every candidate verified**: +6.29 pp, significant (exact McNemar p < 0.0001).

The LoRA checkpoint failed the training `val` gate. Holdout accuracy fell from 85.94% to 83.85%, and OmniAct fell from 95.31% to 78.12%. With instructions swapped, it still picked the original target 37.52% of the time, 16.09 points above the base's 21.43%. Part of the confirm gain may come from cues other than the instruction.

LoRA results are in `reports/lora-v1-report.json`. The comparison scores and earlier pointer results are in `reports/wsp-v2-report.json`.

## History

On 2026-12-18, one epoch of multi-layer LoRA replaced the rank-64 option pointer. The previous pointer weights scored 58.86% one pass, 83.43% with Shortlist verification, and 87.05% with every candidate verified.

## Held-out WebClick grounding

WebClick contributes 96 screened, distinct screenshots (32 per bucket). These scores use screenshot-derived proposals and independent labels. The annotation covers the requested target. The native detector and OCR paths are diagnostic under the current MCP policy. The permission column measures that policy. OS execution was untested.

Training moved IoU ≥0.50 recall from 18/96 to 25/96 at 48 proposals. Center recall was 56/96 for both native checkpoints.
With identical ordered proposals, public v1 chose a correct point on 28/56 reachable items and d3.1-nano on 35/56. On all screens, the trained pair hit 28/96. Tile with public v1 hit 48/96 and its gate allowed 2 predictions, including 2 incorrect points.

### WebClick / all

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 33/96 (34.38%) [25.00%, 43.75%] | 33/56 (58.93%) | 0/96 (0.00%) | 0 | 96 | 0 | 1019.0 / 1475.1 |
| Tile + public 2B | 48/96 (50.00%) [39.58%, 60.42%] | 48/69 (69.57%) | 2/96 (2.08%) | 2 | 94 | 0 | 990.0 / 1579.5 |
| Tesseract + edges + public 2B | 32/96 (33.33%) [23.96%, 43.75%] | 32/79 (40.51%) | 0/96 (0.00%) | 0 | 96 | 0 | 1282.2 / 1857.6 |
| screen-bbox-v1 + d3.1-nano | 35/96 (36.46%) [27.08%, 45.83%] | 35/56 (62.50%) | 0/96 (0.00%) | 0 | 96 | 0 | 1151.3 / 1554.3 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 28/96 (29.17%) [19.79%, 38.54%] | 28/56 (50.00%) | 0/96 (0.00%) | 0 | 96 | 0 | 1043.2 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 17 / 28 / 44 / 56 of 96 [47.92%, 68.75%] at 48 | 6 / 8 / 15 / 18 of 96 [11.46%, 27.08%] at 48 | 0.229 |
| Tile | 21 / 37 / 53 / 69 of 96 [62.50%, 81.25%] at 48 | 4 / 10 / 21 / 27 of 96 [18.75%, 37.50%] at 48 | 0.326 |
| Tesseract | 53 / 64 / 73 / 79 of 96 [73.96%, 89.58%] at 48 | 10 / 15 / 17 / 20 of 96 [12.50%, 29.17%] at 48 | 0.296 |
| screen-bbox-v1 | 17 / 32 / 50 / 56 of 96 [47.92%, 67.71%] at 48 | 8 / 17 / 23 / 25 of 96 [17.71%, 35.42%] at 48 | 0.276 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -5.21 [-15.62, +4.17] | +0.00 [-8.33, +8.33] | +7.29 [+0.00, +15.62] |
| Tile + public 2B | -20.83 [-32.29, -8.33] | -13.54 [-26.04, -2.08] | -2.08 [-11.46, +7.29] |
| Tesseract + edges + public 2B | -4.17 [-15.62, +7.29] | -23.96 [-36.46, -12.50] | +5.21 [-4.17, +14.58] |
| screen-bbox-v1 + d3.1-nano | -7.29 [-14.58, +0.00] | Identical proposals | Identical proposals |

### WebClick / agentbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 7/32 (21.88%) [9.38%, 37.50%] | 7/13 (53.85%) | 0/32 (0.00%) | 0 | 32 | 0 | 1090.9 / 1520.0 |
| Tile + public 2B | 18/32 (56.25%) [37.50%, 71.88%] | 18/25 (72.00%) | 1/32 (3.12%) | 1 | 31 | 0 | 943.9 / 1601.2 |
| Tesseract + edges + public 2B | 9/32 (28.12%) [12.50%, 43.75%] | 9/30 (30.00%) | 0/32 (0.00%) | 0 | 32 | 0 | 1335.8 / 1889.9 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/13 (76.92%) | 0/32 (0.00%) | 0 | 32 | 0 | 1165.3 / 1588.1 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 9/32 (28.12%) [12.50%, 43.75%] | 9/13 (69.23%) | 0/32 (0.00%) | 0 | 32 | 0 | 1084.4 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 3 / 4 / 10 / 13 of 32 [25.00%, 59.38%] at 48 | 2 / 3 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.213 |
| Tile | 6 / 11 / 19 / 25 of 32 [62.50%, 90.62%] at 48 | 1 / 3 / 8 / 10 of 32 [15.62%, 46.88%] at 48 | 0.368 |
| Tesseract | 24 / 27 / 30 / 30 of 32 [84.38%, 100.00%] at 48 | 6 / 8 / 9 / 9 of 32 [12.50%, 43.75%] at 48 | 0.366 |
| screen-bbox-v1 | 4 / 10 / 10 / 13 of 32 [25.00%, 56.25%] at 48 | 3 / 5 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.212 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | +6.25 [+0.00, +15.62] | +0.00 [-15.62, +15.62] | +0.00 [-12.50, +12.50] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -37.50 [-56.25, -21.88] | -9.38 [-25.00, +3.12] |
| Tesseract + edges + public 2B | +0.00 [-18.75, +18.75] | -53.12 [-71.88, -34.38] | -6.25 [-18.75, +6.25] |
| screen-bbox-v1 + d3.1-nano | -3.12 [-12.50, +6.25] | Identical proposals | Identical proposals |

### WebClick / calendars

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 12/32 (37.50%) [21.88%, 53.12%] | 12/22 (54.55%) | 0/32 (0.00%) | 0 | 32 | 0 | 944.0 / 1470.4 |
| Tile + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 1/32 (3.12%) | 1 | 31 | 0 | 1093.1 / 1579.5 |
| Tesseract + edges + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 0/32 (0.00%) | 0 | 32 | 0 | 1209.1 / 1761.6 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/22 (45.45%) | 0/32 (0.00%) | 0 | 32 | 0 | 1190.8 / 1556.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 8/32 (25.00%) [12.50%, 40.62%] | 8/22 (36.36%) | 0/32 (0.00%) | 0 | 32 | 0 | 987.8 / 1565.2 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 8 / 13 / 18 / 22 of 32 [53.12%, 84.38%] at 48 | 4 / 4 / 5 / 5 of 32 [3.12%, 28.12%] at 48 | 0.225 |
| Tile | 5 / 10 / 14 / 21 of 32 [46.88%, 81.25%] at 48 | 1 / 3 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.217 |
| Tesseract | 11 / 15 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 2 / 3 / 4 of 32 [3.12%, 25.00%] at 48 | 0.216 |
| screen-bbox-v1 | 6 / 11 / 19 / 22 of 32 [53.12%, 84.38%] at 48 | 3 / 6 / 7 / 8 of 32 [9.38%, 40.62%] at 48 | 0.292 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -12.50 [-31.25, +6.25] | +0.00 [-9.38, +9.38] | +9.38 [+0.00, +18.75] |
| Tile + public 2B | -6.25 [-28.12, +15.62] | +3.12 [-15.62, +21.88] | +6.25 [-12.50, +21.88] |
| Tesseract + edges + public 2B | -6.25 [-28.12, +18.75] | +3.12 [-15.62, +21.88] | +12.50 [+3.12, +25.00] |
| screen-bbox-v1 + d3.1-nano | -6.25 [-21.88, +9.38] | Identical proposals | Identical proposals |

### WebClick / humanbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 14/32 (43.75%) [28.12%, 59.38%] | 14/21 (66.67%) | 0/32 (0.00%) | 0 | 32 | 0 | 1022.2 / 1472.8 |
| Tile + public 2B | 20/32 (62.50%) [46.88%, 78.12%] | 20/23 (86.96%) | 0/32 (0.00%) | 0 | 32 | 0 | 933.1 / 1431.6 |
| Tesseract + edges + public 2B | 13/32 (40.62%) [25.00%, 56.25%] | 13/28 (46.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1301.8 / 1905.7 |
| screen-bbox-v1 + d3.1-nano | 15/32 (46.88%) [28.12%, 62.50%] | 15/21 (71.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1097.7 / 1518.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 11/32 (34.38%) [18.75%, 50.00%] | 11/21 (52.38%) | 0/32 (0.00%) | 0 | 32 | 0 | 1057.5 / 1622.6 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 6 / 11 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 1 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.250 |
| Tile | 10 / 16 / 20 / 23 of 32 [56.25%, 87.50%] at 48 | 2 / 4 / 9 / 11 of 32 [18.75%, 50.00%] at 48 | 0.393 |
| Tesseract | 18 / 22 / 27 / 28 of 32 [75.00%, 96.88%] at 48 | 4 / 5 / 5 / 7 of 32 [9.38%, 37.50%] at 48 | 0.305 |
| screen-bbox-v1 | 7 / 11 / 21 / 21 of 32 [50.00%, 81.25%] at 48 | 2 / 6 / 10 / 10 of 32 [15.62%, 46.88%] at 48 | 0.325 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -9.38 [-28.12, +9.38] | +0.00 [-15.62, +15.62] | +12.50 [-3.12, +28.12] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -6.25 [-28.12, +15.62] | -3.12 [-21.88, +15.62] |
| Tesseract + edges + public 2B | -6.25 [-21.88, +9.38] | -21.88 [-40.62, -3.12] | +9.38 [-9.38, +28.12] |
| screen-bbox-v1 + d3.1-nano | -12.50 [-25.00, -3.12] | Identical proposals | Identical proposals |

Intervals including zero leave the paired result inconclusive. The detector and selector answer different questions. The conditional selector column uses the same eligible candidates for the d3.1-nano and trained 2B comparison.

[Protocol, checkpoint hashes, predictions and reproduction commands](https://github.com/gogoymh/self-improving-computer-use/blob/preconquer-gogoymh/reports/wcd87/README.md).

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

## Quickstart

Both runtimes load the merged checkpoint. Rust:

```bash
git clone https://github.com/gogoymh/self-improving-computer-use && cd self-improving-computer-use
cargo build --release --features metal   # drop --features metal on CPU-only machines
./target/release/sicu mcp_serve --model-dir <downloaded preconquer/computer-use-2b-v1>
```

Python (`transformers`):

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("preconquer/computer-use-2b-v1", trust_remote_code=True)
model.system_one(
    state="Login dialog with Email, Password and a Sign In button.",
    questions={"click": {"type": "choice", "instructions": "Submit the form.",
                         "criteria": {"email": "Email field", "sign_in": "Sign In button"}}},
)
```

## License

- **License**: [Apache 2.0](LICENSE)
