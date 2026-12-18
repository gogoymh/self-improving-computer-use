# WCD-87 WebClick evaluation

[Measured results by WebClick bucket](card-results.md) | [Frozen protocol](protocol.md) | [Pinned fingerprints](lock.json) | [Overlap audit](audit.json) | [Per-item predictions](predictions.json.gz) | [Machine-readable scores](results.json)

The protocol and split were committed as `ec1e386` before held-out inference. Before test inference, `c84e6a8` fixed system Bash compatibility and `cfea0ae` removed inherited ICC profiles from the PNGs. The scrub preserved every decoded RGB hash and updated only the affected PNG digests in the lock. This audit covered 6,436 historical image files representing 4,588 unique decoded screens, including every image SHA-256 in the 3,440-row historical v2 manifest. Among WebClick's 1,639 rows, one was near a historical screen, eight had invalid annotations, 1,101 repeated decoded screens, and 119 were near repeats within WebClick. The remaining 410 representatives supplied 24 dev and 96 test screens by fixed hash order and bucket quotas. Historical fit/select/gate/confirm were exact-disjoint by file and RGB digest. Near overlaps remained, including 198 fit screens near a confirm screen. That is an additional limit on the older confirm results. Screen-level hashes cannot establish provenance for undisclosed pretraining images.

## Checkpoints and runtime

| Checkpoint | Version | SHA-256 identity |
|---|---|---|
| Screen bbox before training | WCD-84 native head initialization, packaged Paddle stem | `b9089d92dfb69b8c0c303bd49a3c63ef086a01fda0124a07a42e5e15dc18fc3a` |
| screen-bbox-v1 | WCD-84, four epochs, 936 updates | `fe56a324455acaeea727da7d3b6dbf52abe7a08c4666f7adce03f3d8bc9ba83f` |
| d3.1-nano | `2235850e24a41221d669e87578e87f845dd3388b` | `61eefd011793633ad0431f6dfbd48cac893e7b85cc03c7f487c7b3928628f254` |
| computer-use-2b-v1 | `e3579e723bf812f8b3d1643590f04f127e97b830`, LoRA epoch 1 | `124d90360b79124918c138681ca9ef9d7997c43f96017cfe6711b564a73587aa` |

The detector hashes identify the safetensors files. The decision hashes identify the engine's sorted file-digest manifest. The v1 backbone alone hashes to `e992248e559f069ea77bd6da43c6ba45db78570f52835bf388e3c740f9498e77`. The decision training report pins the fit sample counts and historical comparisons in [lora-v1-report.json](../lora-v1-report.json). The detector's [provenance](../../artifacts/screen-bbox-v1/PROVENANCE.json) and [training record](../../artifacts/screen-bbox-v1/BENCHMARK.json) pin its source files and fit-manifest SHA-256 `2fd647b811941332303dd3e3031d278c5c3e6ffc150bc5f573020e4180cf2580`. Both trained artifacts were ready before the new measurement. Historical LoRA weight experiments, the visual pointer and the WCD-84 mobile scores belong to their own reports.

The v1 LoRA run used the fit roles of the v2 cache below. The cached source manifests identify repository, source split and seed 2026. They do not record immutable upstream commits for all four training datasets. The v2 split lock pins the original fit IDs and each image digest, while the table pins the complete cached annotation files observed for this audit.

| Training dataset | Fit questions | Source split | Cached annotation SHA-256 |
|---|---:|---|---|
| `OS-Copilot/ScreenSpot-v2` | 454 | desktop_v2+web_v2 | `d2c6ea9b84281a5c1673ae0a029d6be37dee876f653f2add1b7b7100cbadd46e` |
| `TIGER-Lab/ScreenSpot-Pro` | 600 | test | `c69422d7d772eba4371c09e8c531655300c51decb588d96573afbc2ce2ae1ee5` |
| `MMInstruction/OSWorld-G` | 288 | test | `40fcb1a57e244aa06add11f49ca9e93eea70918c68cd095b97e645da007af845` |
| `osunlp/Multimodal-Mind2Web` | 600 | test_task+train | `2a3f59b925127cd4734bce4e24773c356f46e56d9fcd260f4cced3648708a8e2` |

Measured on Apple M5 Max, macOS 26.7.3, with Rust/Candle Metal for 2B and F32 CPU for the detector. The Screen arm used Tesseract 5.5.4 with English recognition. The existing bbox runtime suppresses pairs with IoU >0.55 or center separation <0.004 along both axes and ranks the rest by detector score. Native bbox and Screen paths can supplement sparse proposals with a grid. The proposal metrics exclude those grid boxes. The selector metrics include them whenever the selector actually saw them. The run retained its configured candidate count limit and model-pass limit even on unusually dense screens.

## Reproduce and rescore

Use the historic public benchmark cache from the [original preparation](../../README.md#2-run-bench_eval-tune-and-model_publish), [v2 split preparation](../../scripts/prepare_v2_dataset.py) and [WCD-84 run](../locate/screen-bbox/README.md). Keep public v1 in `artifacts/v1` and set `WCD87_BASE` to the base snapshot path if it is outside the default Hugging Face cache. The existing `data/cache/screenspotv2_image.zip` supplies historical ScreenSpot-v2 screenshots omitted from a partial cache. A fresh preparation should reproduce the lock and lists when the historical cache contains the same files. Preserve the tracked lock for scoring the original run. The original WebClick files and PNGs stay in the ignored work directory.

```bash
work=target/wcd87
mkdir -p "$work/source"
uv venv "$work/venv"
uv pip install --python "$work/venv/bin/python" pillow==13.0.0 pyarrow==26.0.1
for shard in 0 1 2 3; do
  curl -fLsS "https://huggingface.co/datasets/Hcompany/WebClick/resolve/9482a7d5aaa8f4cd5d28d9ed0c8e0c48d20b1e4a/test-0000${shard}-of-00004.parquet" -o "$work/source/$shard.parquet"
done
mkdir -p "$work/splits"
"$work/venv/bin/python" scripts/prepare_wcd87.py "$work" "$work/splits"
for name in audit.json dev.jsonl test.jsonl; do
  cmp "reports/wcd87/$name" "$work/splits/$name"
done
cargo build --release -p sicu-cli --features metal --bin sicu --example blind_locate
target/release/sicu --threads 4 screen_bbox init --stem artifacts/screen-bbox-v1/stem.safetensors --output "$work/initial.safetensors"
bash scripts/run_wcd87.sh dev
bash scripts/run_wcd87.sh test
python3 scripts/check_wcd87.py results
```

The last command re-scores the checked-in per-item predictions using public target coordinates and compares all metrics with the checked-in numbers. For a new measurement, run `python3 scripts/check_wcd87.py seal "$work/predictions-test"` in a scratch checkout to produce its own metrics and archive. That command reads the frozen labels after all five prediction files are closed. Inference receives only newly encoded screen pixels and the instruction. The persisted result includes proposal identity and order, selection and execution-policy decision, so replay requires no model inference, secrets or OS input.

Hugging Face publishes the cards for both names. The 2B card refers to the same remote weights as the measured release. The bbox card describes the checkpoint already present in the project repository. The Hub file trees, parent revisions and immutable published card bytes are checked by `python3 scripts/check_wcd87.py hub`, with the written revisions in [hub.json](hub.json).
