<div align="center">

# wsp-cu-dm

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
| `crates/wsp-publish` | Hugging Face Hub packaging verifier, license lineage guard, model card generator, and `--dry-run` / upload CLI |
| `crates/wsp-cli` | Single binary `wsp-cu-dm` exposing `bench_eval`, `wsp_run`, `wsp_apply`, `wsp_inspect`, `model_publish`, and `parity_check` |

---

## Benchmark Results

All numbers below are **real measured outputs** from single-forward-pass native Rust `candle` execution recorded in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json) and [`reports/vlx-baseline.json`](reports/vlx-baseline.json). No scores are estimated or fabricated.

- **Hardware & Toolchain**: Apple M5 Max (36 GB RAM), `macos (aarch64)`, `rustc 1.100.0`, Metal (`BF16`)
- **Evaluation Settings**: `seed = 42`, `preprocessing_mode = som=true,vision=true,profile=FastCpu`, deterministic public subsets (`125` evaluated samples across 8 offline benchmarks; 2 live-environment E2E benchmarks recorded as `env-required`)
- **CPU vs Metal Parity (`d3.1-nano`, `parity_check`)**: CPU (`F32`, `2,329 ms`) vs Metal (`BF16`) probability `max_abs_diff = 6.2e-5 < 1e-3` (both select `sign_in` at `99.17%`)

### 10-Benchmark Comparison (`seed = 42`)

| Benchmark | VLX-Decide-2B | d3.1-nano | **computer-use-2b-v1** | GT Prob |
|---|---:|---:|---:|---:|
| **ScreenSpot-v2** (`16`) | 87.5% | 81.2% | **81.2%** | `0.60 -> 0.65` |
| **ScreenSpot-Pro** (`16`) | 68.8% | 68.8% | **68.8%** | `0.37 -> 0.40` |
| **OSWorld-G** (`16`) | 100.0% | 93.8% | **93.8%** | `0.60 -> 0.64` |
| **Mind2Web** (`13`) | 61.5% | 53.8% | **53.8%** | `0.43 -> 0.46` |
| **GUI-360°** (`16`) | 50.0% | 31.2% | **43.8%** | `0.18 -> 0.19` |
| **UI-Vision**\* (`16`) | 75.0% | 37.5% | **37.5%** | `0.29 -> 0.31` |
| **VenusBench-GD**\* (`16`) | 100.0% | 75.0% | **75.0%** | `0.43 -> 0.48` |
| **OmniAct**\* (`16`) | 81.2% | 56.2% | **56.2%** | `0.39 -> 0.43` |
| **Exploration Avg (5)** | 73.6% | 65.8% | **68.3%** | `0.43 -> 0.47` |
| **Holdout Avg (3)**\* | 85.4% | 56.2% | **56.2%** | `0.37 -> 0.41` |
| **Overall Avg (8)** | 78.0% | 62.2% | **63.8%** | `0.41 -> 0.45` |
| **Peak RSS** | 8.41 GB | 8.39 GB | **8.79 GB** | — |
| **Avg Latency** | 1.40 s | 1.45 s | **1.40 s** | — |

> **Notes**:
> - `*` = **Holdout generalization** benchmarks (excluded from WSP exploration tuning). Numbers in parentheses are evaluated sample counts (`n = 125` total, `seed = 42`); `GT Prob` is mean ground-truth probability from `vllm-sr/d3.1-nano` to [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1).
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - **E2E Release (`env-required`)**: `OSWorld-Verified` (`xlangai/OSWorld` / `verified`, 369 tasks) and `VisualWebArena` (`VisualWebArena` / `test`, 910 tasks) require live Ubuntu/macOS VM or Docker web-app clusters not running locally; the harness records `status: "env_required"` instead of fabricating scores.
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json).

### WSP v1 Iteration Summary (`reports/wsp-v1-report.json`)

| Iter | Hypothesis | Exploration Acc | Exploration Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Geometric readout debiasing (RowNormalize 0..8, center=0.5, norm=1.0) + temperature (0.85) | 65.77% -> 67.02% | 0.4348 -> 0.4673 | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 2 | Backbone final RMSNorm channel scalpel (L2 lam=25) + readout RowNormalize (0..8, c=0.5) + temp (0.85) | 67.02% -> 68.27% | 0.4673 -> 0.4688 | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 3 | Vision merger (1.15x) + L23 full-attn o_proj (1.12x) + final RMSNorm scalpel + readout RowNormalize | 68.27% -> 65.77% | 0.4688 -> 0.4748 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 4 | Vision merger (1.10x) + L23 attn (1.10x) / MLP (0.92x) + RMSNorm scalpel + rank-8 SVD readout | 68.27% -> 64.81% | 0.4688 -> 0.4935 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 5 | Readout RowNormalize (0..16, norm=1.0) + L2 diagonal ColumnScale (lam=25) + temp (0.85) | 68.27% -> 67.31% | 0.4688 -> 0.4682 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 6 | Vision merger (1.25x) + L19/L23 full-attn o_proj (1.08x) + readout RowNormalize (0..16) | 68.27% -> 66.06% | 0.4688 -> 0.4766 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |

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

# Run all 17 workspace unit tests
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
  --max-iterations 6 \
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
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, built on `Qwen/Qwen3.5-2B`)
- **Published Model**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (Apache 2.0)
- **Built for**: [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/)
- **License**: [Apache 2.0](LICENSE)
