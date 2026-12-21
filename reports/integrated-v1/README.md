# Integrated evaluation (experiment 3)

Files: [lock.json](lock.json) (split, checkpoints, binary, leakage audit, pinned before inference), [predictions.jsonl](predictions.jsonl) (sealed per-screen predictions, no image paths), [seal.json](seal.json) (prediction hash written before any label was read), [report.json](report.json) (scores), [card.md](card.md) (the section shared by README.md and both model cards), [hub.json](hub.json) (the Hugging Face commits that carry it).

## Checkpoints

| Model | SHA-256 |
|---|---|
| preconquer/screen-bbox-v1 (`model.safetensors`) | `c275679ab847da95141e4e050ee563dc94ad1319f43871edbafa55027e659d4d` |
| Previous screen-bbox-v1 anchor detector (`model.safetensors`) | `4166ee84ee12de4cb221e7e58151190197e43f3e48e4d8d983d40aed1de70a0b` |
| preconquer/computer-use-2b-v1 (engine fingerprint of the sorted file digests) | `124d90360b79124918c138681ca9ef9d7997c43f96017cfe6711b564a73587aa` |

## Leakage audit

The evaluation screens are the 96-screen WebClick test split frozen before any of these models was evaluated on it. Content hash compares both the source file SHA-256 and the dimension-prefixed RGB SHA-256. Near duplicates use a 9×8 difference hash with Hamming distance ≤ 6 at an aspect ratio within 10%.

| Set | Screens | ID overlap | Content hash overlap | Near-duplicate overlap |
|---|---:|---:|---:|---:|
| computer-use-2b-v1 fit, select, gate and confirm | 3,440 | 0 | 0 | 0 (frozen split audit removed 1) |
| screen-bbox-v1 extension | 50 | 0 | 0 | 0 |
| screen-bbox-v1 holdout | 6 | 0 | 0 | 0 |
| screen-bbox-v1 checkpoint selection (development) | 300 | 0 | 0 | 0 |
| screen-bbox-v1 training (10,000 ScreenParse screens) | 10,000 | 0 | 0 | 0 |

## Reproduce

```bash
cargo build --locked --release -p sicu-cli --features metal --bin sicu --example blind_locate
python3 scripts/run_integrated_eval.py lock     # pins split, checkpoints, binary, leakage
python3 scripts/run_integrated_eval.py run      # inference + seal (labels unread)
python3 scripts/run_integrated_eval.py score    # joins labels, writes report.json
python3 scripts/run_integrated_eval.py render   # card.md, this README, README.md block
python3 scripts/check_integrated_eval.py report # independent rescore and document check
```

The WebClick screenshots live in the ignored `target/wcd87/` work directory (see [reports/wcd87/README.md](../wcd87/README.md)); the previous anchor detector is under `data/cache/wcd90-sources/runs/` and the released detector under `data/cache/screen-bbox-v1-release/`.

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
