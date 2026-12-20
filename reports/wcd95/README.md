## WCD-95 screenshot-only detector comparison

The detector receives the screenshot pixels. Each screen has one evaluation target. Recall is the fraction of screens with a proposal at IoU ≥ 0.5 within the indicated budget. Timing covers proposal generation and model inference after image decoding.

| Cohort | Detector | Screens | R@8 | R@16 | R@32 | R@48 | Mean best IoU | Float center | Pixel click | p50 ms | p95 ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development | baseline | 300 | 0.1100 | 0.1833 | 0.2600 | 0.3267 | 0.3363 | 0.6867 | 0.6900 | 78.9679 | 209.0990 | 128.5938 |
| development | candidate | 300 | 0.1200 | 0.1800 | 0.2733 | 0.3200 | 0.3417 | 0.6667 | 0.6667 | 55.7108 | 107.2226 | 125.0000 |
| extension | baseline | 50 | 0.0800 | 0.1000 | 0.1200 | 0.1200 | 0.1298 | 0.2600 | 0.2600 | 333.9589 | 623.8406 | 366.5312 |
| extension | candidate | 50 | 0.0800 | 0.0800 | 0.1000 | 0.1200 | 0.1210 | 0.2600 | 0.2600 | 125.9414 | 206.8429 | 366.6562 |
| holdout | baseline | 6 | 0.1667 | 0.3333 | 0.5000 | 0.6667 | 0.5675 | 1.0000 | 1.0000 | 209.5302 | 730.2780 | 188.2031 |
| holdout | candidate | 6 | 0.3333 | 0.5000 | 0.5000 | 0.5000 | 0.3941 | 0.8333 | 0.8333 | 205.0628 | 233.1505 | 188.6406 |

The frozen baseline is C-87. The three-seed development comparison selected `anchor-D-42-epoch3` with SHA-256 `8a212d1faa8001d1836fd8ad51041973a3711369d507812943d298f79d24d5ef`. Checkpoints and optimizer moments are under `data/cache/wcd95/`. The released checkpoint remains in its original location.

The 50 extension screens include desktop icons, desktop applications and long web pages. Six previously unused native OmniAct desktop screenshots survived historical overlap checks. A single holdout miss moves Recall@48 by 16.7 percentage points. The original 1,664-screen test already had recorded predictions and was excluded. Partial annotations support target recall and center coverage.

Reproduce the original matching and stage counts with `python3 scripts/replay_bbox_baseline.py --traces`. Rebuild the old detector with `sh scripts/build_bbox_baseline.sh`. Use `python3 scripts/prepare_bbox_repair.py` and `python3 scripts/prepare_bbox_repair_splits.py` before training. Build the primary study training and inference binaries with `sh scripts/build_bbox_study.sh`. Build the later ranking experiment with `CARGO_TARGET_DIR=$PWD/data/cache/wcd95/grouped-target cargo build --locked --release -p sicu-cli --features metal --example bbox_standalone` and archive that binary as `data/cache/wcd95/ranking-bin/bbox_standalone` before measuring it with `python3 scripts/compare_bbox_ranking.py`. Run `python3 scripts/run_bbox_repair.py wide` and `python3 scripts/run_bbox_repair.py anchor`. Freeze the representative checkpoint with `python3 scripts/finish_bbox_repair.py lock` before `python3 scripts/finish_bbox_repair.py measure`. Recount the saved records with `python3 scripts/check_bbox_repair.py evaluation`.

### Training and selection

The original matching replay used float32 IoU and Rust’s last-maximum tie rule. Choosing the first tied label gives 14,973 distinct labels. Float64 with last-tie matching gives 14,974. The original trainer used 14,971 of 17,876 labels, skipped positives on 47 screens, and used 32,277 positive and 432 background anchors across 2,000 screens.

Training used Apple M5 Max with 36 GiB unified memory, macOS 26.7.3, rustc 1.100.0 (0ef1bc386 2026-11-09) and metal. The private study binaries and the compiler, Cargo lock and predictor fingerprints are listed in `reports/wcd95/runtime.json`.

The captured study executables include uncommitted changes between these revisions. Use the archived binaries for exact historical execution. The later revision also contains the dense crop fallback for unreachable targets.

Extension sources: multimodal-mind2web (18 screens), osworld-g (12 screens), screenspot-pro (20 screens). Widths span 1280–3456 pixels and heights span 720–11108 pixels.

Reproduce the control checkpoints with `python3 scripts/bbox_repair_controls.py`, `python3 scripts/bbox_repair_overfit.py`, `python3 scripts/bbox_repair_supervision.py` and `python3 scripts/bbox_repair_capacity.py`. Recount with `python3 scripts/audit_bbox_transforms.py`, `python3 scripts/audit_bbox_repair.py`, `python3 scripts/audit_bbox_checkpoint.py` and `python3 scripts/audit_bbox_proposal_sources.py`. Replay the historical three-seed comparator with `python3 scripts/replay_bbox_conditions.py`. Each primary training command is archived beside its checkpoint as `<run>-command.json`.

The eight-screen overfit probe initial-wide matched 0/86 original labels. Its mean best IoU was 0.0234.
The eight-screen overfit probe wide-0.0003 matched 0/86 original labels. Its mean best IoU was 0.0500.
The eight-screen overfit probe wide-0.001 matched 3/86 original labels. Its mean best IoU was 0.0530.

The repaired unaugmented epoch used 17,876 labels, 34,789 foreground and 457 reviewed background candidates across 42 screens with background. It skipped 0 screens.
The repaired augmented seed-17 epoch used 13,253 labels, 26,109 foreground and 412 reviewed background candidates across 41 screens with background. It skipped 9 screens.

The anchor head has 29,861 parameters. The seven-field dense head uses bounded offsets to represent targets smaller than its feature stride. In the controlled width comparison the compact and wide variants have 1,920 and 46,080 parameters respectively.

| Eight-screen training control | Updates | First eight mean loss | Last eight mean loss | Development R@48 |
|---|---:|---:|---:|---:|
| control-compact-b8-n128 | 16 | 1.0993 | 1.0222 | 0.0000 |
| control-wide-b8-n128 | 16 | 3.1167 | 0.8498 | 0.0033 |
| control-wide-b1-n128 | 128 | 1.4124 | 0.6409 | 0.0000 |
| control-wide-b1-n16 | 16 | 1.4124 | 1.0766 | 0.0067 |

The main runs accumulate one screen at a time to an effective batch of eight. Ten thousand exposures allow 1,250 updates. The rate probes compare 0.0003 and 0.001 on the same 128 exposures. Warmup and cosine decay follow the optimizer step. The five-epoch maximum, two-epoch patience and 4,096 MiB per-process RSS limit are stored in the protocol.

| Condition | Epoch | Seed 17 R@48 | Seed 42 R@48 | Seed 87 R@48 | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| Original B | 5 | 0.3167 | 0.2767 | 0.3067 | 0.3000 ± 0.0208 |
| Original C | 5 | 0.3133 | 0.3200 | 0.3267 | 0.3200 ± 0.0067 |
| anchor / C | 1 | 0.1100 | 0.0833 | 0.1000 | 0.0978 ± 0.0135 |
| anchor / C | 2 | 0.1567 | 0.1200 | 0.1133 | 0.1300 ± 0.0233 |
| anchor / C | 3 | 0.1167 | 0.1033 | 0.1100 | 0.1100 ± 0.0067 |
| anchor / C | 4 | 0.1267 | 0.1000 | 0.1467 | 0.1244 ± 0.0234 |
| anchor / D | 1 | 0.0933 | 0.1100 | 0.1267 | 0.1100 ± 0.0167 |
| anchor / D | 2 | 0.1300 | 0.1200 | 0.1100 | 0.1200 ± 0.0100 |
| anchor / D | 3 | 0.1167 | 0.1233 | 0.1300 | 0.1233 ± 0.0067 |
| anchor / D | 4 | 0.0933 | 0.1233 | 0.1367 | 0.1178 ± 0.0222 |
| wide / C | 1 | 0.0033 | 0.0333 | 0.0367 | 0.0244 ± 0.0184 |
| wide / C | 2 | 0.0167 | 0.0600 | 0.0400 | 0.0389 ± 0.0217 |
| wide / C | 3 | 0.0167 | 0.0133 | 0.0200 | 0.0167 ± 0.0033 |
| wide / C | 4 | 0.0233 | 0.0067 | 0.0100 | 0.0133 ± 0.0088 |
| wide / D | 1 | 0.0067 | 0.0400 | 0.0367 | 0.0278 ± 0.0184 |
| wide / D | 2 | 0.0167 | 0.0267 | 0.0533 | 0.0322 ± 0.0190 |
| wide / D | 3 | 0.0333 | 0.0367 | 0.0433 | 0.0378 ± 0.0051 |

Each row contains all three seeds. C uses 2,000 screens and D uses 10,000. The public development receipt retains every individual epoch, including epochs reached by only one or two seeds before the other runs stopped.

The development candidate minus baseline difference was -0.67 percentage points. Its paired 95% bootstrap interval across 6 site or application groups was [-6.12, +5.19].
The extension candidate minus baseline difference was +0.00 percentage points. Its paired 95% bootstrap interval across 15 site or application groups was [-6.56, +6.98].
The holdout candidate minus baseline difference was -16.67 percentage points. Its paired 95% bootstrap interval across 6 site or application groups was [-50.00, +0.00].

With identical frozen C-87 candidates, original / corrected / rounded coverage at IoU 0.5 was 131 / 159 / 158 screens. Modified suppression retained 153 screens versus 141. The new top 48 retained 111 versus 98. This controlled ablation isolates postprocessing from retraining.

The annotation audit includes full buttons, text with padding, small utility icons, full product cards and one training label obscured by a language modal. Historical annotations retain their original geometry. Background review records the native annotation index and visible reason for each decision. Check per-role and per-area label denominators in `reports/wcd95/supervision.json`, per-type counts in `reports/wcd95/comparison.json` and failure IDs in `reports/wcd95/postprocessing.json`.

### Ranking and model capacity

In wide-D-42-epoch1, 12/300 screens had an IoU 0.5 hit. Substituting the target center after inference left 136 screens with a compatible box size among the 48. Substituting the target size instead left 73 screens with a compatible center. These diagnostics use targets only to explain the sealed predictions.
In wide-D-42-epoch2, 8/300 screens had an IoU 0.5 hit. Substituting the target center after inference left 109 screens with a compatible box size among the 48. Substituting the target size instead left 65 screens with a compatible center. These diagnostics use targets only to explain the sealed predictions.
In wide-D-42-epoch3, 11/300 screens had an IoU 0.5 hit. Substituting the target center after inference left 133 screens with a compatible box size among the 48. Substituting the target size instead left 80 screens with a compatible center. These diagnostics use targets only to explain the sealed predictions.

In anchor-C-17-epoch2, grid proposals took 10,609 of 14,400 slots and matched on 0 screens. The first 48 surviving contour boxes matched on 113 screens versus 47 with the combined ranking.
In frozen-C-87-new-proposals, grid proposals took 9,263 of 14,400 slots and matched on 2 screens. The first 48 surviving contour boxes matched on 105 screens versus 56 with the combined ranking.

On the 2,000-screen capacity control, seed 17 scored 0.0033 for compact and 0.0033 for wide after 250 updates.
On the 2,000-screen capacity control, seed 42 scored 0.0133 for compact and 0.0333 for wide after 250 updates.
On the 2,000-screen capacity control, seed 87 scored 0.0033 for compact and 0.0367 for wide after 250 updates.

With the development ranking correction, anchor-C-17-epoch1 changed from 0.1100 to 0.2767 Recall@48 on the same pixels and weights. See the ranking addendum for when the rule was fixed.
With the development ranking correction, anchor-C-42-epoch1 changed from 0.0833 to 0.2167 Recall@48 on the same pixels and weights. See the ranking addendum for when the rule was fixed.
With the development ranking correction, anchor-C-87-epoch1 changed from 0.1000 to 0.2200 Recall@48 on the same pixels and weights. See the ranking addendum for when the rule was fixed.
With the development ranking correction, frozen-C-87 changed from 0.1867 to 0.3333 Recall@48 on the same pixels and weights. See the ranking addendum for when the rule was fixed.

### YOLOX-S simultaneous batch on Metal

After the first optimizer update on eight real augmented inputs (four 2×2 mosaics), 63 of 74 convolution weight tensors changed. The Metal allocator reported 21.16 GiB. This checkpoint scored 0.0000 Recall@48 on the original 300 development images. This is a first-update measurement. Weights and optimizer state are in `data/cache/wcd95/yolox-mosaic-batched/8/`.
