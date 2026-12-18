# WCD-90 detector experiment

The independent final comparison is pending. The historical replay and the engineering pilot below have different denominators from the planned English-web test.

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
cache="$HOME/Preconquer/archive/wcd90-sources"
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
