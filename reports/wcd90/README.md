# WCD-90 detector experiment

The main checkout stores the private dataset at `data/cache/wcd90-sources/`. The integration worktree links to the same directory. Condition C annotations are in `training/C.json` under that directory. From the project root, run `python3 scripts/check_wcd90_storage.py verify` to check the training images, annotations and terminal checkpoints against the frozen receipts.


The experiment closed after detector training at the user's request. The independent 2B comparison stopped before scoring or publication. The historical replay and the engineering pilot below have different denominators from the planned English-web test.

## Trained detector

Development selection chose condition B, seed 87 (122/300 development clicks). The terminal checkpoint is `data/cache/wcd90-sources/runs/B-87/10000/model.safetensors`, SHA-256 `5ad6f7e5e072245330f106c1c6158a61b5950c2e7cdef5e5c4ec26617dbb56d9`. Its optimizer and resume metadata are in the same directory. The CPU standalone prediction reproduced the checkpoint fingerprint and returned 48 candidates from the pilot screen.

```sh
cache="data/cache/wcd90-sources"
target/release/sicu --threads 4 screen_bbox predict --device cpu --budget 48 --checkpoint "$cache/runs/B-87/10000/model.safetensors" --image "$cache/pilot/002ec83eabaf49ddb8e7b6f270c1d6ecdf3653e2abfb068f55dd5ac2eca96518.png"
```

All 15 primary checkpoint directories are retained under `$cache/runs`. Interrupted test outputs are private under `$cache/runs/closed-rows` and `$cache/interrupted-final`. No test endpoint or adoption decision was produced.

## Historical replay

On the 96 WCD-87 WebClick screens, the initialized detector hit 33 targets, the fitted detector hit 28, and Tile hit 48. The initialized and fitted detectors each offered a hittable point on 56 screens. On the 48 screens where both offered one, selection succeeded on 29 and 24 screens respectively.

```sh
python3 scripts/check_wcd87.py results
python3 scripts/check_bbox_experiment.py baseline
```

## Engineering pilot

The first pinned ScreenParse shard contains 1,000 decoded image headers and 17,775 boxes. The source marks 8,689 boxes as interactable. Of these, 252 exceed the viewport. The pilot took 512 distinct-site screens with valid positive boxes and excluded near duplicates. Remaining pixels were unlabelled. These 512 observations are separate from the primary experiment.

| macOS run | Screen exposures | Optimizer updates | Wall time (s) | Maximum RSS (bytes) |
|---|---:|---:|---:|---:|
| CPU, continuous | 512 | 497 | 52.05 | 50,708,480 |
| CPU, start through exposure 256 | 256 | 250 | 30.92 | 48,791,552 |
| CPU, resumed through exposure 512 | 256 | 247 | 27.02 | 55,033,856 |
| Metal, continuous | 512 | 497 | 60.87 | 76,906,496 |

All runs used F32, seed 17, four CPU threads, a 192-pixel letterbox, an effective batch of one and learning rate 0.0003. Fifteen screens had no usable positive center at stride four. Both the first convolution and output head changed. The resumed CPU run reproduced the continuous run's parameter bytes, optimizer bytes, sample order and reloaded prediction. The archive also contains a separately reloaded Metal prediction. Cross-target Cargo checks for Linux GNU and Windows GNU ran on macOS.

```sh
cache="data/cache/wcd90-sources"
python3 scripts/check_bbox_experiment.py pilot
cargo test --locked -p sicu-engine --test dense_bbox
cargo test --locked -p sicu-cli --test bbox_training --test bbox_pipeline --test screen_bbox
cargo test --locked -p sicu-engine --lib head_derivative_matches_central_difference
uv run --no-project --with pyarrow --with pillow python scripts/audit_bbox_sources.py "$cache"
```

To replay the original pilot into fresh output directories, use the manifest and archived binary recorded in `pilot.json`. Timings include process startup, logging and checkpoint validation.

```sh
output="$(mktemp -d)"
for n in 256 512; do
  if [ "$n" = 256 ]; then set --; else set -- --resume "$output/256"; fi
  "$cache/runs/sicu-pilot" --threads 4 screen_bbox dense-train \
    --dataset "$cache/pilot/dataset.json" --device cpu --seed 17 \
    --exposures "$n" --output "$output/$n" "$@"
done
```

## Sources

The training source is [ScreenParse v2](https://huggingface.co/datasets/docling-project/screenparse/tree/bc0113f94e262ac39bf881c60547a09b5b4e4462). Its card declares CC BY 4.0. ScreenParse supplies pixel-space `x, y, width, height` boxes and per-element interactability. The [ShowUI-web metadata](https://huggingface.co/datasets/showlab/ShowUI-web/tree/bee5990bfb31515ba3492fe74e85569448fea03c) has 21,988 image references and aligned instruction, type and normalized corner-coordinate arrays. Its pinned card gives citation instructions and no explicit dataset license. The experiment keeps source images in the project archive. The Apache 2.0 project code and the PP-OCRv6 model lineage are documented separately in the existing model package.

## Training data and review

The first 12 pinned ScreenParse shards supplied 10,000 distinct RGB screens from 10,000 hostnames. They contain 90,830 distinct interactable boxes. Source traversal follows shard and row order. The early shards emphasize hostnames near the start of the alphabet. The training set includes languages other than English.

| Cohort | Screens | Positive boxes | Reviewed background regions |
|---|---:|---:|---:|
| A | 2,000 | 2,000 | 0 |
| B | 2,000 | 17,876 | 0 |
| C | 2,000 | 17,876 | 36 |
| D and E | 10,000 | 90,830 | 156 |

The review covered 200 hash-selected screens and 39 additional screens with many interactive boxes. Each review used the annotated region, its visible crop and the entire screenshot. Contact details, navigation labels, obscured elements and ambiguous controls were excluded from background supervision. The source marks each proposed region as inactive text or a heading. The decision and source-element index for each screen are in [label-review.jsonl](label-review.jsonl). The approved regions contain 432 eligible original anchor boxes in C and 1,965 in D after applying the 32-per-screen cap in a pretraining geometry audit. Actual loss usage is counted separately in each training log.

The repeated 512-screen pilot recorded RSS on every exposure. At exposures 128 and 512, CPU RSS was 55,574,528 and 57,065,472 bytes. Metal RSS was 81,035,264 and 79,101,952 bytes. Metal reported 983,040 allocated device bytes at both exposures. The repeated CPU run again reproduced the continuous run after restarting at exposure 256. The sampled values and original log digests are in [pilot-monitor.json](pilot-monitor.json).

To reconstruct the cohorts and run the original review decisions on the pinned source files:

```sh
cache="data/cache/wcd90-sources"
python3 scripts/fetch_bbox_shards.py "$cache" --count 12
python3 scripts/fetch_bbox_evaluation.py "$cache" --workers 12
uv run --no-project --with pillow --with pyarrow python scripts/prepare_bbox_history.py "$cache"
uv run --no-project --with pillow --with pyarrow python scripts/prepare_bbox_pilot.py "$cache/screenparse-000000.parquet" "$cache/pilot"
uv run --no-project --with pillow --with pyarrow python scripts/prepare_bbox_training.py "$cache"
uv run --no-project --with pillow --with pyarrow python scripts/review_bbox_background.py "$cache"
uv run --no-project --with pillow --with pyarrow python scripts/review_bbox_background.py "$cache" --decisions reports/wcd90/background-decisions.json
uv run --no-project --with pillow --with pyarrow python scripts/prepare_bbox_evaluation.py "$cache"
python3 scripts/partition_bbox_screens.py "$cache"
```

## Engineering attempts

The first single-target overfit test predicted a box below the target and failed the IoU 0.50 requirement. After foreground and reviewed-background focal losses were normalized separately, the same fixture passed. Earlier CLI builds failed while trainer interfaces were being added. Missing optional metadata initially interrupted the history inventory. Rebuilding it recovered 5,041 distinct prior RGB fingerprints and 63 website names. The initial macOS isolation smoke test stopped in IOSurface initialization when the executable was located inside a denied directory. Staging the executable and pinned weight files with the anonymous inputs allowed the detector to run while the answer-read probe still failed. The successful smoke returned 48 proposals and nine decision calls. These engineering screens are excluded from development and final scores. Build, regression and pilot logs are indexed in [engineering-attempts.json](engineering-attempts.json).

## Independent website supply

ShowUI has 22 sites, including five used in historical evaluation. To increase the number of independent websites before running any development model, the supplemental source is [GUIAct web-single](https://huggingface.co/datasets/yiye2023/GUIAct/tree/9f3341d4670624aa6bf4a6eb71544d1b09961c0e). Its card declares Apache 2.0. Questions and single-click boxes come from the same source image ID. Both native split names refer to the upstream release. Experiment assignment happens after the combined website, pixel and history audit.

The file supplies page elements but omits the website field. The extractor identifies a restricted set of navigation layouts from wordmarks reviewed on original page headers. It excludes unknown layouts and pages without English text. The [reviewed layouts](supplemental-headers.json) record each example image ID, source file and navigation roots. The independent ShowUI-only audit retained 234 screens across two websites after excluding connected historical and training matches. The data check independently recomputes the target from absolute pixel coordinates and checks the source's relative coordinates. The evaluation process receives only the anonymized PNG and the original question. Neither source supplies evidence about undisclosed pretraining data.

```sh
base=https://huggingface.co/datasets/yiye2023/GUIAct/resolve/9f3341d4670624aa6bf4a6eb71544d1b09961c0e
mkdir -p "$cache/guiact"
for part in test train; do
  for name in data.json images.parquet; do
    curl --fail --location --retry 3 "$base/web-single_${part}_${name}" -o "$cache/guiact/${part}_${name}"
  done
done
uv run --no-project --with pyarrow --with pillow python scripts/prepare_bbox_reserve.py "$cache"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --no-project --with langid==1.1.6 --with pyarrow --with pillow python scripts/bbox_evaluation_admission.py "$cache"
python3 scripts/partition_bbox_screens.py "$cache" --include-reserve
```

Across both evaluation sources, the initial pool contained 8,365 images. A Dutch product page and a Chinese search page both had English source labels. The pre-inference language and visibility audit therefore used source-page text as well as the target crop. It rejected 118 pages identified as other languages, 18 predominantly non-Latin pages, 267 pages with too little source text, 121 low-contrast crops and 10 thin or clipped crops. The overlap graph includes rejected images so they can still connect groups.

The frozen development cohort contains 300 screens across six website groups. Of the visually reviewed targets, 245 have text, 46 combine text and imagery, four are icons and five are unclear. Text-heavy development sampling and the small icon denominator limit interpretation of the OCR comparison. The initial reserve contained 1,580 screens in 24 other website groups. Four came from ShowUI and 1,576 from GUIAct. Some source labels refer to partially occluded or clipped controls even after the visibility check. Crops and raw instructions remain in the private archive.

## Additional independent sites

The preliminary tuned-versus-Tile development outcomes disagreed on 37% of screens. Estimated within-site correlation was 0.0848. At the initial reserve's cluster sizes the required sample was 14,977. Before primary training, [power-supplement.json](power-supplement.json) fixed a separate screen supply from the [VisualWebBench action-grounding task](https://huggingface.co/datasets/visualwebbench/VisualWebBench/tree/9dace8acebf210929bd47256d7ded44439377946). Its card declares Apache 2.0. Each source row provides an unmarked original raster, an instruction, and one private target index into the normalized answer boxes. The procedure exports only the original raster and instruction to inference.

Of 103 source rows, 90 met the instruction and coordinate rules. Labels available from matching native OCR annotations did not provide enough text for the page-language check. A visual review of the 90 original page images supplied transcribed on-screen words in the private archive. The same language and crop thresholds admitted 86. Two overlapped earlier websites. The remaining 84 screens added 84 independent website groups, bringing the reserve to 1,664 screens in 108 groups. [power-supply-audit.json](power-supply-audit.json) pins the files and review hashes. The frozen development inputs retain their previous digest.

To repeat the power-supply audit, place the four pinned Parquet payloads (`action_ground` as `action.parquet`, the three other configurations by name) and the original reviewed page-language transcript under `$cache/visualwebbench`. The process checks all four upstream hashes before measuring eligibility. A fresh replay uses the original reserve produced by the partition command.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --no-project --with langid==1.1.6 --with pillow --with pyarrow python scripts/extend_bbox_power_reserve.py "$cache" reports/wcd90
```

## Measurement commands

The macOS measurement host uses the public BF16 files under `artifacts/v1`, the pinned WCD-87 initialization in the persistent project archive, and the WCD-82 PP-OCRv6 Small detector-only ONNX environment. The CLI trains on CPU and the selector runs on Metal. Use the original pre-inference commits for exact replay. Checkpoint and prediction writers verify existing records on resume.

```sh
report=reports/wcd90
uv run --no-project --with pillow python scripts/review_bbox_types.py "$cache"
python3 scripts/bbox_development.py "$cache" "$report" freeze
python3 scripts/run_bbox_diagnostics.py "$cache" "$report" /tmp/wcd82/env/bin/python /tmp/wcd82
python3 scripts/freeze_bbox_data.py "$cache" "$report"
python3 scripts/train_bbox_conditions.py "$cache" "$report"
python3 scripts/finish_bbox_comparison.py lock "$cache" "$report"
python3 scripts/finish_bbox_comparison.py execute "$cache" "$report"
python3 scripts/render_bbox_cards.py
python3 scripts/render_bbox_report.py
SICU_BLESS_CARD=1 cargo test --locked -p sicu-publish --test readme_comparisons
python3 scripts/render_wcd87.py manifests
```

Development type labels are reviewed before development inference. Commit the input and development locks before primary training, and the final test lock before executing the five procedures. The following checks read existing measurements. The Hub check only reads remote revisions.

```sh
for stage in baseline data diagnostics pilot training blind results negative-tests docs hub; do
  python3 scripts/check_bbox_experiment.py "$stage" || exit 1
done
```

## Final inference restart

The first inference session closed after sealing the initialized detector and Tile (1,664 screens each) and the first 946 English Tesseract + edges rows. The resumed process verified the same input, executable and weight fingerprints, repeated the unscored warm-up, and requested the remaining 718 rows. The SHA-256 of the original 946 serialized rows in input order was `2002bbc3f22d6f930c0775ca2b2624a393153d8ef0332f6484ec680ab5e98c7d`. Verify the preserved prefix after sealing with `head -n 946 reports/wcd90/screen.jsonl | shasum -a 256`.
