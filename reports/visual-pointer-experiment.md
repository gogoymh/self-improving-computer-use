# Visual pointer experiment

Candidate checkpoint fingerprint `67f9fab43c655b9d324f347765058f47ae804b4ccfdeecc72484edc0abdc2dd9`. Public v1 at the start of the run was Hub revision `e3579e723bf812f8b3d1643590f04f127e97b830` with checkpoint fingerprint `124d90360b79124918c138681ca9ef9d7997c43f96017cfe6711b564a73587aa`.

## Decision

The candidate failed the val release gate. The existing public release stayed active and confirm remained unopened for this experiment. The local package matched all 26 files listed in its manifest. The Hub was still at revision `e3579e723bf812f8b3d1643590f04f127e97b830` and `scripts/check_hf_sync.py --require-network` verified its 28 files, sizes, SHA-256 hashes, and card bytes.

- Val Shortlist fell from 89.51% for the published model to 82.81% for the candidate (−6.70 pp, exact McNemar p=0.000765).
- Val Shortlist vs d3.1-nano was 87.72% to 82.81% (-4.91 pp, +14/−36 paired outcomes, p=0.002602). Holdout was 85.94% to 77.08%.
- Swapped instructions vs d3.1-nano were -1.79 pp, +34/−42 paired outcomes, p=0.4222. Projected p on 1,050 pairs was 0.2025.
- One pass center containment vs the public release was -21.35 pp, +15/−97 paired outcomes, p=7.122e-16.
- Shortlist verification center containment vs the public release was -9.38 pp, +16/−52 paired outcomes, p=1.407e-05.
- Every candidate verified center containment vs the public release was -5.21 pp, +9/−29 paired outcomes, p=0.001658.
- The baseline gain, holdout, and coordinate gates rejected the candidate. The swapped-instruction check passed.
- The LoRA-only control changed Shortlist by −0.67 pp versus d3.1-nano (p=0.250). Adding the pointer changed One pass by −3.57 pp (p=0.085), Shortlist by −4.24 pp (p=0.0094), and Every candidate verified by +2.23 pp (p=0.031) versus the LoRA-only control.

## Method

The d3.1-nano vision encoder stayed frozen. Rust trained rank-16 LoRA adapters on the last six text decoder layers for 32 AdamW steps. The run processed 86 decision examples, 170 crop-verification examples and 166 swapped prompts. The rank-32 additive pointer was fitted for 250 steps on the merged LoRA's hidden states from 256 fit samples and 1,536 visual prompts. The LoRA control shares all inference-affecting files with the candidate except the added pointer. The VLX reference supplied comparison predictions.

The evaluation covered 448 val items across seven benchmarks and recorded 8,064 predictions. All models used the same screenshots, order, prompt rendering, candidate IDs, labels, and boxes normalized to 0–1000. The run used Metal on the Apple M5 Max with the fast-cpu image profile. Each procedure starts with empty model caches. Shortlist uses weight 0.70, up to eight visual candidates and a verification bound of 0.75. Every candidate verified uses weight 0.75 and visits every visual crop. Early exit at 1.01 keeps the full-screen early exit inactive.

Accuracy follows the public candidate-selection harness. For coordinate scoring the program takes the center of the selected candidate's box. The learned output is a score for each option. The coordinate aggregate uses six benchmarks with source target boxes. OmniAct is shown separately in the same table and uses the dataset conversion's enclosing box or click-centered tolerance box. The coordinate results are for the repository's supplied-candidate setup.

Latency is the mean sum of the timers for the model calls in each procedure. It excludes opening screenshots and rendering overlays or crops. Model chunks were interleaved on a shared machine.

The experiment reused the published split manifest. The preprocessing audit checked 3,089 image paths and 3,440 sample assignments against the manifest. The pointer used fit-only features and no confirm outcomes.

## `val` results

### Candidate selection accuracy (%)

| Procedure | Model | Overall | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision | VenusBench-GD | OmniAct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One pass | VLX-Decide-2B | 75.00 | 92.19 | 60.94 | 81.25 | 76.56 | 53.12 | 89.06 | 71.88 |
| One pass | d3.1-nano | 56.03 | 82.81 | 32.81 | 71.88 | 65.62 | 32.81 | 56.25 | 50.00 |
| One pass | d3.1-nano + visual LoRA | 56.25 | 82.81 | 32.81 | 71.88 | 65.62 | 35.94 | 54.69 | 50.00 |
| One pass | d3.1-nano + visual LoRA + pointer | 52.68 | 81.25 | 43.75 | 56.25 | 60.94 | 29.69 | 53.12 | 43.75 |
| One pass | **computer-use-2b-v1 (ours)** | 72.99 | 92.19 | 64.06 | 79.69 | 84.38 | 51.56 | 81.25 | 57.81 |
| Shortlist verification | VLX-Decide-2B | 87.50 | 95.31 | 90.62 | 92.19 | 84.38 | 71.88 | 89.06 | 89.06 |
| Shortlist verification | d3.1-nano | 87.72 | 92.19 | 87.50 | 87.50 | 89.06 | 76.56 | 85.94 | 95.31 |
| Shortlist verification | d3.1-nano + visual LoRA | 87.05 | 92.19 | 87.50 | 87.50 | 87.50 | 76.56 | 82.81 | 95.31 |
| Shortlist verification | d3.1-nano + visual LoRA + pointer | 82.81 | 85.94 | 89.06 | 85.94 | 87.50 | 68.75 | 71.88 | 90.62 |
| Shortlist verification | **computer-use-2b-v1 (ours)** | 89.51 | 95.31 | 95.31 | 89.06 | 92.19 | 84.38 | 89.06 | 81.25 |
| Every candidate verified | VLX-Decide-2B | 91.07 | 96.88 | 93.75 | 96.88 | 85.94 | 82.81 | 92.19 | 89.06 |
| Every candidate verified | d3.1-nano | 88.17 | 95.31 | 87.50 | 87.50 | 85.94 | 78.12 | 87.50 | 95.31 |
| Every candidate verified | d3.1-nano + visual LoRA | 88.39 | 95.31 | 87.50 | 87.50 | 87.50 | 79.69 | 85.94 | 95.31 |
| Every candidate verified | d3.1-nano + visual LoRA + pointer | 90.62 | 95.31 | 93.75 | 89.06 | 85.94 | 87.50 | 87.50 | 95.31 |
| Every candidate verified | **computer-use-2b-v1 (ours)** | 93.75 | 95.31 | 98.44 | 95.31 | 92.19 | 95.31 | 93.75 | 85.94 |

### Candidate center in target box (%)

| Procedure | Model | Overall | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision | VenusBench-GD | OmniAct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One pass | VLX-Decide-2B | 75.52 | 92.19 | 60.94 | 81.25 | 76.56 | 53.12 | 89.06 | 71.88 |
| One pass | d3.1-nano | 57.03 | 82.81 | 32.81 | 71.88 | 65.62 | 32.81 | 56.25 | 50.00 |
| One pass | d3.1-nano + visual LoRA | 57.29 | 82.81 | 32.81 | 71.88 | 65.62 | 35.94 | 54.69 | 50.00 |
| One pass | d3.1-nano + visual LoRA + pointer | 54.17 | 81.25 | 43.75 | 56.25 | 60.94 | 29.69 | 53.12 | 43.75 |
| One pass | **computer-use-2b-v1 (ours)** | 75.52 | 92.19 | 64.06 | 79.69 | 84.38 | 51.56 | 81.25 | 57.81 |
| Shortlist verification | VLX-Decide-2B | 87.24 | 95.31 | 90.62 | 92.19 | 84.38 | 71.88 | 89.06 | 89.06 |
| Shortlist verification | d3.1-nano | 86.46 | 92.19 | 87.50 | 87.50 | 89.06 | 76.56 | 85.94 | 95.31 |
| Shortlist verification | d3.1-nano + visual LoRA | 85.68 | 92.19 | 87.50 | 87.50 | 87.50 | 76.56 | 82.81 | 95.31 |
| Shortlist verification | d3.1-nano + visual LoRA + pointer | 81.51 | 85.94 | 89.06 | 85.94 | 87.50 | 68.75 | 71.88 | 90.62 |
| Shortlist verification | **computer-use-2b-v1 (ours)** | 90.89 | 95.31 | 95.31 | 89.06 | 92.19 | 84.38 | 89.06 | 81.25 |
| Every candidate verified | VLX-Decide-2B | 91.41 | 96.88 | 93.75 | 96.88 | 85.94 | 82.81 | 92.19 | 89.06 |
| Every candidate verified | d3.1-nano | 86.98 | 95.31 | 87.50 | 87.50 | 85.94 | 78.12 | 87.50 | 95.31 |
| Every candidate verified | d3.1-nano + visual LoRA | 87.24 | 95.31 | 87.50 | 87.50 | 87.50 | 79.69 | 85.94 | 95.31 |
| Every candidate verified | d3.1-nano + visual LoRA + pointer | 89.84 | 95.31 | 93.75 | 89.06 | 85.94 | 87.50 | 87.50 | 95.31 |
| Every candidate verified | **computer-use-2b-v1 (ours)** | 95.05 | 95.31 | 98.44 | 95.31 | 92.19 | 95.31 | 93.75 | 85.94 |

### Mean inference latency (ms)

| Procedure | Model | Overall | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision | VenusBench-GD | OmniAct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One pass | VLX-Decide-2B | 257.3 | 256.0 | 278.3 | 242.8 | 275.4 | 237.7 | 258.7 | 252.4 |
| One pass | d3.1-nano | 272.5 | 308.7 | 301.2 | 262.6 | 271.6 | 241.7 | 266.0 | 255.7 |
| One pass | d3.1-nano + visual LoRA | 259.8 | 252.5 | 283.2 | 244.5 | 272.0 | 246.9 | 263.2 | 256.1 |
| One pass | d3.1-nano + visual LoRA + pointer | 261.9 | 268.9 | 286.6 | 245.1 | 271.2 | 243.1 | 262.6 | 255.8 |
| One pass | **computer-use-2b-v1 (ours)** | 262.1 | 270.9 | 283.0 | 246.5 | 271.7 | 242.5 | 263.5 | 256.3 |
| Shortlist verification | VLX-Decide-2B | 411.5 | 360.3 | 474.6 | 378.8 | 407.3 | 444.3 | 398.6 | 416.9 |
| Shortlist verification | d3.1-nano | 595.6 | 431.6 | 805.0 | 523.1 | 568.8 | 708.5 | 552.2 | 579.9 |
| Shortlist verification | d3.1-nano + visual LoRA | 579.5 | 404.2 | 771.8 | 487.9 | 566.5 | 702.6 | 545.8 | 577.7 |
| Shortlist verification | d3.1-nano + visual LoRA + pointer | 517.3 | 429.1 | 631.9 | 462.1 | 486.7 | 495.3 | 516.0 | 599.9 |
| Shortlist verification | **computer-use-2b-v1 (ours)** | 441.9 | 403.5 | 482.5 | 400.3 | 416.1 | 454.5 | 445.8 | 490.5 |
| Every candidate verified | VLX-Decide-2B | 975.3 | 989.2 | 1004.8 | 892.0 | 1061.3 | 916.8 | 980.8 | 982.5 |
| Every candidate verified | d3.1-nano | 1103.8 | 1154.3 | 1186.1 | 1015.9 | 1151.5 | 1055.6 | 1086.8 | 1076.2 |
| Every candidate verified | d3.1-nano + visual LoRA | 1083.6 | 1094.5 | 1137.1 | 970.1 | 1157.2 | 1072.3 | 1075.2 | 1078.6 |
| Every candidate verified | d3.1-nano + visual LoRA + pointer | 1092.8 | 1158.0 | 1160.5 | 968.9 | 1148.5 | 1060.2 | 1076.9 | 1076.9 |
| Every candidate verified | **computer-use-2b-v1 (ours)** | 1087.8 | 1173.4 | 1121.9 | 967.5 | 1149.1 | 1051.3 | 1075.3 | 1076.1 |

## Reproduction

Build with `cargo build --release -p sicu-cli --features metal`. Run `bash scripts/run_visual_pointer_experiment.sh train`, then the `fit` and `val` stages. The experiment used the base and VLX revisions listed in the JSON report. The committed predictions reproduce the decision with these commands.

```sh
jq .provenance reports/visual-pointer-report.json > target/wcd78/provenance.json
python3 scripts/build_visual_pointer_report.py \
  --val reports/visual-pointer-val-predictions.jsonl \
  --provenance target/wcd78/provenance.json --out target/wcd78/reproduced-report.json
cmp reports/visual-pointer-report.json target/wcd78/reproduced-report.json
```

The [JSON report](visual-pointer-report.json) includes per-benchmark counts, latency, checkpoint hashes, procedure settings and exact McNemar comparisons. The [val predictions](visual-pointer-val-predictions.jsonl) contain the selected box, computed center and per-sample result.
