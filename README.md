<div align="center">

# wsp-computer-use

*Rust-native Weight-Space Programming (WSP) engine for local 2B Computer-Use Decision Models. Runs on macOS & Windows (even CPU-only), zero Python required, Apache 2.0.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust: candle](https://img.shields.io/badge/Rust-candle-orange.svg)](https://github.com/huggingface/candle)
[![Hugging Face: preconquer/computer-use-2b-v1](https://img.shields.io/badge/Hugging%20Face-preconquer%2Fcomputer--use--2b--v1-yellow.svg)](https://huggingface.co/preconquer/computer-use-2b-v1)
[![Platform: macOS | Windows | CPU-only](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20CPU--only-lightgrey.svg)](#30-second-quickstart)
[![Built for: Preconquer by Goyo Drive](https://img.shields.io/badge/Built%20for-Preconquer%20by%20Goyo%20Drive-black.svg)](https://goyodrive.com/product/preconquer/)

[Why This Exists](#why-this-exists) · [Architecture](#architecture) · [Benchmark Results](#benchmark-results) · [30-Second Quickstart](#30-second-quickstart) · [Roadmap](#roadmap-phase-2) · [Credits & License](#credits--license)

</div>

---

## Why This Exists

- **Single-forward-pass 2B local decision model**: Scores UI action candidates in one forward pass with zero autoregressive decoding, zero KV cache bloat, and zero-copy `safetensors` memory mapping (`mmap`) on Apple Silicon Metal, NVIDIA CUDA, or CPU-only machines.
- **Weight-Space Programming without GPU clusters or gradients**: Inspired by [`Boom5426/Awesome-Weight-Space-Programming`](https://github.com/Boom5426/Awesome-Weight-Space-Programming), coding agents (Claude, Codex, Antigravity, or Grok) directly edit model weights via a declarative Weight-Edit IR (`wsp-edit-ir/1`) across 10 public Computer-Use benchmarks with automatic holdout rollback.
- **Pure Apache 2.0 weights with dual-runtime parity**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)) keeps 100% `safetensors` schema compatibility with both native Rust (`candle`) and Python (`transformers`).

---

## Architecture

```mermaid
flowchart LR
    A["Screen & UI Candidates"] --> B["Rust Set-of-Marks & DPI Normalizer"]
    B --> C["Rust candle Runtime (safetensors mmap)"]
    C --> D["10-Benchmark Harness (5 Exploration + 5 Holdout)"]
    D <-->|"Failure traces & Weight-Edit IR"| E["WSP Agent (Claude / Codex / Antigravity / Grok)"]
    E --> F["Copy-on-Write safetensors Writer"]
    F --> G["Hugging Face (preconquer/computer-use-2b-v1)"]
```

### Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/wsp-core` | Core types, normalized `[0..1]` & `[0..1000]` coordinates, macOS Retina 2x & Windows DPI 100%–200% scaling, Set-of-Marks renderer & zoom crop, `d3` chat prompt formatter, cross-platform peak RSS tracker |
| `crates/wsp-engine` | Native Rust `candle` `Qwen3_5Model` (24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder) with `D3Model` readout and `VLX-Decide` `PointerReadout`, zero-copy `safetensors` mmap loading |
| `crates/wsp-bench` | Loaders and evaluation harness for all 10 public Computer-Use benchmarks (5 Exploration + 3 Holdout Generalization + 2 E2E Release) |
| `crates/wsp-wsp` | Declarative Weight-Edit IR (`wsp-edit-ir/1`), mmap tensor inspector, copy-on-write streaming `safetensors` writer, `NaN`/`Inf` & schema integrity guard, and WSP tuning loop with automatic rollback |
| `crates/wsp-publish` | Hugging Face Hub packaging verifier, license lineage guard (blocks relabeling `omai-1.0` derivatives as Apache-2.0), model card generator, and `--dry-run` / upload CLI |
| `crates/wsp-cli` | Single binary `wsp-cu-dm` exposing `bench_eval`, `wsp_run`, `wsp_apply`, `wsp_inspect`, `model_publish`, and `parity_check` |

---

## Benchmark Results

All numbers below are **real measured outputs** from single-forward-pass native Rust `candle` execution recorded in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json) and [`reports/vlx-baseline.json`](reports/vlx-baseline.json). No scores are estimated or fabricated.

- **Hardware & Toolchain**: Apple M5 Max (36 GB RAM), `macos (aarch64)`, `rustc 1.100.0`, Metal (`BF16`)
- **Evaluation Settings**: `seed = 42`, `preprocessing_mode = som=true,vision=true,profile=FastCpu`, deterministic public subsets (`125` evaluated samples across 8 offline benchmarks; 2 live-environment E2E benchmarks recorded as `env-required`)
- **CPU vs Metal Parity (`d3.1-nano`, `parity_check`)**: CPU (`F32`, `2,329 ms`) vs Metal (`BF16`) probability `max_abs_diff = 6.2e-5 < 1e-3` (both select `sign_in` at `99.17%`)

### 10-Benchmark Comparison (`seed = 42`)

| Benchmark | Role | Dataset Repo (`split`) | `n` | `omlab/VLX-Decide-1.0-2B` (baseline) | `vllm-sr/d3.1-nano` (baseline) | [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (WSP v1) | Delta (Acc / GT Prob) |
|---|---|---|---:|---:|---:|---:|---:|
| **ScreenSpot-v2** | Exploration | `OS-Copilot/ScreenSpot-v2` (`desktop_v2`) | 16 | **87.50%** (14/16) | 81.25% (13/16) | 81.25% (13/16) | `0.00%` / `0.5957 -> 0.6496` (**+0.0539**) |
| **ScreenSpot-Pro** | Exploration | `TIGER-Lab/ScreenSpot-Pro` (`test`) | 16 | 68.75% (11/16) | 68.75% (11/16) | 68.75% (11/16) | `0.00%` / `0.3677 -> 0.4030` (**+0.0354**) |
| **OSWorld-G** | Exploration | `MMInstruction/OSWorld-G` (`test`) | 16 | **100.00%** (16/16) | 93.75% (15/16) | 93.75% (15/16) | `0.00%` / `0.6000 -> 0.6474` (**+0.0474**) |
| **Multimodal-Mind2Web** | Exploration | `osunlp/Multimodal-Mind2Web` (`test_task`) | 13 | **61.54%** (8/13) | 53.85% (7/13) | 53.85% (7/13) | `0.00%` / `0.4289 -> 0.4565` (**+0.0276**) |
| **GUI-360°** | Exploration | `vyokky/GUI-360` (`test`) | 16 | **50.00%** (8/16) | 31.25% (5/16) | 31.25% (5/16) | `0.00%` / `0.1817 -> 0.1962` (**+0.0145**) |
| **UI-Vision** | Holdout | `ServiceNow/ui-vision` (`element_grounding_basic`) | 16 | **75.00%** (12/16) | 37.50% (6/16) | 37.50% (6/16) | `0.00%` / `0.2867 -> 0.3043` (**+0.0177**) |
| **VenusBench-GD** | Holdout | `inclusionAI/VenusBench-GD` (`element_grounding_desktop`) | 16 | **100.00%** (16/16) | 75.00% (12/16) | 75.00% (12/16) | `0.00%` / `0.4333 -> 0.4758` (**+0.0424**) |
| **OmniAct** | Holdout | `Writer/omniact` (`test`) | 16 | **81.25%** (13/16) | 56.25% (9/16) | 56.25% (9/16) | `0.00%` / `0.3944 -> 0.4327` (**+0.0383**) |
| **OSWorld-Verified** | E2E Release | `xlangai/OSWorld` (`verified`) | 0 | `env-required`* | `env-required`* | `env-required`* | n/a |
| **VisualWebArena** | E2E Release | `VisualWebArena` (`test`) | 0 | `env-required`* | `env-required`* | `env-required`* | n/a |
| **Exploration Avg (5)** | Aggregate | `seed = 42` | 77 | **73.56%** | 65.77% | 65.77% | `0.00%` / `0.4348 -> 0.4705` (**+0.0357**) |
| **Holdout Avg (3)** | Aggregate | `seed = 42` | 48 | **85.42%** | 56.25% | 56.25% | `0.00%` / `0.3715 -> 0.4043` (**+0.0328**) |
| **Overall Evaluated Avg (8)** | Aggregate | `seed = 42` | 125 | **78.00%** | 62.20% | 62.20% | `0.00%` / `0.4111 -> 0.4457` (**+0.0346**) |
| **Peak RSS (MB)** | Memory | macOS `rusage` / `mach` | — | 8,607.25 MB | 8,597.03 MB | 8,625.09 MB | `+28.06 MB` |
| **Avg Latency (ms/sample)** | Latency | Metal `BF16`, `FastCpu` | — | 1,404.36 ms | 1,430.70 ms | 1,497.76 ms | `+67.06 ms` |

*\*`OSWorld-Verified` (369 tasks) and `VisualWebArena` (910 tasks) require live Ubuntu/macOS VM or Docker web-app clusters not running locally. The harness is implemented and records `status: "env_required"` instead of fabricating scores.*

### WSP v1 Iteration Summary (`reports/wsp-v1-report.json`)

| Iter | Hypothesis | Exploration Acc | Exploration Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Scalpel rank-4 contrastive readout alignment (`step=0.15`) + temperature calibration (`0.85`) | 65.77% -> 65.77% | 0.4348 -> **0.4705** | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 2 | Scalpel rank-4 contrastive readout alignment (`step=0.40`) + temperature calibration (`0.80`) | 65.77% -> 63.27% | 0.4705 -> 0.4874 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 3 | Scalpel rank-4 contrastive readout alignment (`step=0.80`) + temperature calibration (`0.75`) | 65.77% -> 63.27% | 0.4705 -> 0.5051 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 4 | Scalpel rank-4 contrastive readout alignment (`step=0.25`) + readout gain `1.05x` | 65.77% -> 64.52% | 0.4705 -> 0.4499 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |

- **Reproducible Weight-Edit IR Recipe**: [`recipes/wsp-v1-recipe.json`](recipes/wsp-v1-recipe.json) (`schema_version: "wsp-edit-ir/1"`)
- **Published Model**: [`https://huggingface.co/preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (`schema_integrity_passed: true`, `nan_inf_check_passed: true`)

---

## 30-Second Quickstart

### 1. Build the Rust CLI

```bash
# macOS (Apple Silicon Metal)
cargo build --release --features metal

# macOS / Windows (CPU-only, no GPU required)
cargo build --release

# Windows (NVIDIA CUDA)
cargo build --release --features cuda

# Run all 14 workspace unit tests
cargo test --workspace
```

### 2. Run `bench_eval`, `wsp_run`, and `model_publish`

```bash
# Prepare deterministic public benchmark splits (seed=42)
python3 scripts/download_benchmarks.py --out-root data/benchmarks --samples 16 --seed 42

# 1) Evaluate baseline on all 10 benchmarks (bench_eval)
./target/release/wsp-cu-dm bench_eval \
  --model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --label "vllm-sr/d3.1-nano (baseline)" \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --output reports/d3-baseline.json

# 2) Run the Weight-Space Programming tuning loop with automatic holdout rollback (wsp_run)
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

# 3) Verify license lineage & publish to Hugging Face Hub (model_publish)
./target/release/wsp-cu-dm model_publish \
  --checkpoint-dir artifacts/v1 \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --repo-id preconquer/computer-use-2b-v1 \
  --license apache-2.0 \
  --report reports/wsp-v1-report.json \
  --dry-run
```

Omit `--dry-run` with `$HF_TOKEN` set to upload directly to [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1).

### 3. Load the Published Model in Python (`transformers`)

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "preconquer/computer-use-2b-v1",
    trust_remote_code=True,
)
```

---

## Roadmap (Phase 2)

- **Single-binary Rust MCP server**: Expose a high-level `cu_run_task` tool for 0-token local UI execution from any MCP-compatible coding agent.
- **Commercial fallback**: Route ambiguous UI states to a frontier vision model only when local decision confidence falls below a configurable margin threshold.
- **Continuous local WSP**: Collect failed local UI traces and run offline Weight-Space Programming iterations with automatic holdout regression protection.

---

## Credits & License

- **Weight-Space Programming**: Inspired by [`Boom5426/Awesome-Weight-Space-Programming`](https://github.com/Boom5426/Awesome-Weight-Space-Programming)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache-2.0, built on `Qwen/Qwen3.5-2B`)
- **Published Model**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (Apache-2.0)
- **Built for**: [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/)
- **License**: All Rust code in this repository and the published `preconquer/computer-use-2b-v1` weights are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). `omlab/VLX-Decide-1.0-2B` (`omai-1.0`) is used strictly as an evaluation comparison baseline, and `model_publish` blocks relabeling `omai-1.0` derivatives as Apache-2.0.
