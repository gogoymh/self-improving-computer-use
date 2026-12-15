# Weight-Space Programming for Computer-Use Decision Models (`wsp-cu-dm`)

Pure-Rust, memory-efficient **Weight-Space Programming (WSP)** engine, native [`candle`](https://github.com/huggingface/candle) inference runtime, and 10-benchmark Computer-Use evaluation harness for 2B multimodal Decision Models.

- **Pure Rust & Zero Python Runtime**: Runs natively on **macOS** (Apple Silicon Metal & CPU-only) and **Windows** (NVIDIA CUDA & CPU-only) with zero Python or Linux-only kernel (`flash-linear-attention`, `causal-conv1d`, `Triton`) dependencies.
- **Memory-Efficient Architecture**: Zero-copy `safetensors` memory mapping (`mmap`), single-forward-pass inference (no KV cache), peak RSS tracking (`MemoryTracker`), and copy-on-write layer-streaming weight edits.
- **Published Model (Apache 2.0)**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) on Hugging Face Hub
- **Dual-Track Models & License Compliance**:
  - **Primary Apache 2.0 Target**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (`Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + `D3Model` readout, **Apache 2.0**) augmented with a pure-Rust **Set-of-Marks (SoM)** visual overlay renderer and normalized `[x1, y1, x2, y2]` coordinate serializer (macOS Retina 2x & Windows DPI 100%–200% tested).
  - **Upper-Bound Comparison Baseline**: [`omlab/VLX-Decide-1.0-2B`](https://huggingface.co/omlab/VLX-Decide-1.0-2B) (`omai-1.0`, `PointerReadout` supported natively in Rust). `model_publish` enforces lineage checks and blocks relabeling `omai-1.0` derivatives as Apache 2.0.
- **Code License**: All Rust code in this repository is licensed under **Apache 2.0** ([`LICENSE`](LICENSE)).

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/wsp-core` | Core types, normalized `[0..1]` & `[0..1000]` coordinates, Retina/Windows DPI scaling, Set-of-Marks renderer & zoom crop, `d3` chat prompt formatter, cross-platform peak RSS tracker |
| `crates/wsp-engine` | Native Rust `candle` `Qwen3_5Model` (Gated DeltaNet + Full Attention + Vision encoder) with `D3Model` readout and `VLX-Decide` `PointerReadout`, zero-copy `safetensors` mmap loading |
| `crates/wsp-bench` | Loaders and evaluation harness for all 10 PRD public Computer-Use benchmarks (5 Exploration + 3 Holdout Generalization + 2 E2E) |
| `crates/wsp-wsp` | Declarative Weight-Edit IR (`wsp-edit-ir/1`), mmap tensor inspector, copy-on-write streaming `safetensors` writer, `NaN`/`Inf` & schema integrity guard, and WSP tuning loop with automatic rollback |
| `crates/wsp-publish` | Hugging Face Hub packaging verifier, license lineage guard, model card generator, and `--dry-run` / upload CLI |
| `crates/wsp-cli` | Single binary `wsp-cu-dm` exposing `bench_eval`, `wsp_run`, `wsp_apply`, `wsp_inspect`, `model_publish`, and `parity_check` |

---

## Quickstart

### Build

```bash
# macOS (Apple Silicon Metal)
cargo build --release --features metal

# macOS / Windows (CPU-only, no GPU required)
cargo build --release

# Windows (NVIDIA CUDA)
cargo build --release --features cuda

# Run all workspace unit tests
cargo test --workspace
```

### Prepare Public Benchmark Splits (Deterministic)

```bash
python3 scripts/download_benchmarks.py --out-root data/benchmarks --samples 16 --seed 42
```

---

## Benchmark Results (Measured)

All scores below are **actual measured outputs** from single-forward-pass native Rust `candle` execution recorded in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json) and [`reports/vlx-baseline.json`](reports/vlx-baseline.json). No scores are estimated or fabricated.

- **Hardware & Toolchain**: Apple M5 Max (36 GB RAM), macOS (`aarch64`), `rustc 1.100.0`, Metal (`BF16`)
- **Evaluation Settings**: `seed = 42`, `preprocessing_mode = som=true,vision=true,profile=FastCpu`, deterministic public evaluation subsets (`125` evaluated samples across 8 offline benchmarks; 2 live-environment E2E benchmarks honestly marked `env-required`)
- **CPU vs Metal Parity (`d3.1-nano`, `parity_check`)**: CPU (`F32`, `2,329 ms`) vs Metal (`BF16`) probability `max_abs_diff = 6.2e-5 < 1e-3` (both select `sign_in` at `99.17%`).

### Model Comparison Table (10 PRD Benchmarks)

| Benchmark | Role | Dataset Repo (`split`) | Samples (`n`) | `omlab/VLX-Decide-1.0-2B` (baseline) | `vllm-sr/d3.1-nano` (baseline) | `d3.1-nano-wsp-v1` (WSP v1) | `d3` GT Prob (base -> v1) |
|---|---|---|---:|---:|---:|---:|---:|
| **ScreenSpot-v2** | Exploration | `OS-Copilot/ScreenSpot-v2` (`desktop_v2`) | 16 | **87.50%** (14/16) | 81.25% (13/16) | 81.25% (13/16) | 0.5957 -> **0.6496** |
| **ScreenSpot-Pro** | Exploration | `TIGER-Lab/ScreenSpot-Pro` (`test`) | 16 | 68.75% (11/16) | 68.75% (11/16) | 68.75% (11/16) | 0.3677 -> **0.4030** |
| **OSWorld-G** | Exploration | `MMInstruction/OSWorld-G` (`test`) | 16 | **100.00%** (16/16) | 93.75% (15/16) | 93.75% (15/16) | 0.6000 -> **0.6474** |
| **Multimodal-Mind2Web** | Exploration | `osunlp/Multimodal-Mind2Web` (`test_task`) | 13 | **61.54%** (8/13) | 53.85% (7/13) | 53.85% (7/13) | 0.4289 -> **0.4565** |
| **GUI-360°** | Exploration | `vyokky/GUI-360` (`test`) | 16 | **50.00%** (8/16) | 31.25% (5/16) | 31.25% (5/16) | 0.1817 -> **0.1962** |
| **UI-Vision** | Holdout | `ServiceNow/ui-vision` (`element_grounding_basic`) | 16 | **75.00%** (12/16) | 37.50% (6/16) | 37.50% (6/16) | 0.2867 -> **0.3043** |
| **VenusBench-GD** | Holdout | `inclusionAI/VenusBench-GD` (`element_grounding_desktop`) | 16 | **100.00%** (16/16) | 75.00% (12/16) | 75.00% (12/16) | 0.4333 -> **0.4758** |
| **OmniAct** | Holdout | `Writer/omniact` (`test`) | 16 | **81.25%** (13/16) | 56.25% (9/16) | 56.25% (9/16) | 0.3944 -> **0.4327** |
| **OSWorld-Verified** | E2E Release | `xlangai/OSWorld` (`verified`) | 0 | `env-required`* | `env-required`* | `env-required`* | — |
| **VisualWebArena** | E2E Release | `VisualWebArena` (`test`) | 0 | `env-required`* | `env-required`* | `env-required`* | — |
| **Exploration Avg (5)** | — | `seed=42` | 77 | **73.56%** | 65.77% | 65.77% | 0.4348 -> **0.4705** |
| **Holdout Avg (3)** | — | `seed=42` | 48 | **85.42%** | 56.25% | 56.25% | 0.3715 -> **0.4043** |
| **Overall Evaluated Avg (8)** | — | `seed=42` | 125 | **78.00%** | 62.20% | 62.20% | 0.4110 -> **0.4457** |
| **Peak RSS (MB)** | — | macOS `rusage` / `mach` | — | 8,607.25 MB | 8,597.03 MB | 8,625.09 MB | — |
| **Avg Latency (ms/sample)** | — | Metal `BF16`, `FastCpu` | — | 1,404.36 ms | 1,430.70 ms | 1,497.76 ms | — |

*\*`OSWorld-Verified` (369 tasks) and `VisualWebArena` (910 tasks) require live Ubuntu/macOS VM or Docker web-app clusters not running locally; the evaluation harness is implemented and records `status: "env_required"` rather than fabricating scores.*

### WSP v1 Iteration Summary (`reports/wsp-v1-report.json`)

| Iter | Hypothesis | Exploration Acc | Exploration Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Scalpel rank-4 contrastive readout alignment (`step=0.15`) + temperature calibration (`0.85`) | 65.77% -> 65.77% | 0.4348 -> **0.4705** | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 2 | Scalpel rank-4 contrastive readout alignment (`step=0.40`) + temperature calibration (`0.80`) | 65.77% -> 63.27% | 0.4705 -> 0.4874 | — | Pass / Clean | **rolled_back** |
| 3 | Scalpel rank-4 contrastive readout alignment (`step=0.80`) + temperature calibration (`0.75`) | 65.77% -> 63.27% | 0.4705 -> 0.5051 | — | Pass / Clean | **rolled_back** |
| 4 | Scalpel rank-4 contrastive readout alignment (`step=0.25`) + readout gain `1.05x` | 65.77% -> 64.52% | 0.4705 -> 0.4499 | — | Pass / Clean | **rolled_back** |

- **Reproducible Weight-Edit IR Recipe**: [`recipes/wsp-v1-recipe.json`](recipes/wsp-v1-recipe.json) (`schema_version: "wsp-edit-ir/1"`)
- **Packaged Checkpoint & Hub Release**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (`artifacts/v1/`; large `.safetensors` weights are gitignored; `model.safetensors` is copy-on-write symlinked to the HF cache and `readout.safetensors` is streamed and verified with `schema_integrity_passed: true`, `nan_inf_check_passed: true`).

---

## Reproducible CLI Commands

### 1. Baseline Evaluation (`bench_eval`)

```bash
# omlab/VLX-Decide-1.0-2B baseline
./target/release/wsp-cu-dm bench_eval \
  --model-dir "$HOME/.cache/huggingface/hub/models--omlab--VLX-Decide-1.0-2B/snapshots/722d3d681936bdd8c662fde74d673a9407034d73" \
  --data-root data/benchmarks \
  --label "omlab/VLX-Decide-1.0-2B (baseline)" \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --output reports/vlx-baseline.json

# vllm-sr/d3.1-nano baseline
./target/release/wsp-cu-dm bench_eval \
  --model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --label "vllm-sr/d3.1-nano (baseline)" \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --output reports/d3-baseline.json
```

### 2. WSP v1 Tuning Loop (`wsp_run`)

```bash
./target/release/wsp-cu-dm wsp_run \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --out-dir artifacts/v1 \
  --report-out reports/wsp-v1-report.json \
  --recipe-out recipes/wsp-v1-recipe.json \
  --vlx-report reports/vlx-baseline.json \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --max-iterations 4 \
  --use-vision
```

### 3. Re-Apply Saved Recipe & Inspect Tensors (`wsp_apply` / `wsp_inspect`)

```bash
./target/release/wsp-cu-dm wsp_apply \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --recipe recipes/wsp-v1-recipe.json \
  --out-dir artifacts/v1

./target/release/wsp-cu-dm wsp_inspect --path artifacts/v1/readout.safetensors
```

### 4. Hugging Face Hub Packaging & Publishing (`model_publish`)

```bash
# Dry-run verification
./target/release/wsp-cu-dm model_publish \
  --checkpoint-dir artifacts/v1 \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --repo-id preconquer/computer-use-2b-v1 \
  --license apache-2.0 \
  --report reports/wsp-v1-report.json \
  --dry-run

# Live upload to https://huggingface.co/preconquer/computer-use-2b-v1 (requires $HF_TOKEN)
./target/release/wsp-cu-dm model_publish \
  --checkpoint-dir artifacts/v1 \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --repo-id preconquer/computer-use-2b-v1 \
  --license apache-2.0 \
  --report reports/wsp-v1-report.json
```

---

## Verification Status

- `cargo test --workspace`: all 14 unit tests passing (including Retina/Windows DPI round-trips, SoM overlay & zoom crop, `d3` prompt contract, memory tracker, `smart_resize`, streaming `safetensors` schema & `NaN` rejection, `VLX-Decide` Apache relabeling guard, model card metadata/quickstart checks, and 10-benchmark definitions).
- `model_publish`: verified `passed: true`, `detected_lineage: "vllm-sr/d3.1-nano (apache-2.0)"`, `missing_files: []`, `schema_integrity_passed: true`, `compliance_errors: []`, and published to [`https://huggingface.co/preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1).
