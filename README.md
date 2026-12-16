<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg" />
  <img src="assets/banner-light.svg" alt="Free Computer Use: sparse weight edits illuminate a path to a UI button and guide a cursor click" width="100%" />
</picture>

<h1>Free Computer Use</h1>

**Weight-Space Programming for Computer-Use Decision Models**

*Rust-native engine & CLI for local 2B UI action-selection models. Runs on macOS & Windows (even CPU-only), zero Python required, free and open under Apache 2.0.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust: candle](https://img.shields.io/badge/Rust-candle-orange.svg)](https://github.com/huggingface/candle)
[![Hugging Face: preconquer/computer-use-2b-v1](https://img.shields.io/badge/Hugging%20Face-preconquer%2Fcomputer--use--2b--v1-yellow.svg)](https://huggingface.co/preconquer/computer-use-2b-v1)
[![Built for: Preconquer by Goyo Drive](https://img.shields.io/badge/Built%20for-Preconquer%20by%20Goyo%20Drive-black.svg)](https://goyodrive.com/product/preconquer/)

[Why This Exists](#why-this-exists) · [Architecture](#architecture) · [Benchmark Results](#benchmark-results) · [30-Second Quickstart](#30-second-quickstart) · [MCP Server](#mcp-server) · [Performance](#performance) · [Limits](#limits) · [Roadmap](#roadmap-phase-2) · [Credits & License](#credits--license)

</div>

> [!WARNING]
> **🚧 Work in progress: benchmark results are under re-evaluation.**
> - **Not a like-for-like comparison.** The scores below for `computer-use-2b-v1` use an extra zoom-verification step (up to 9 model passes per decision). Both baselines use a single pass. The `+11.52` point margin therefore mixes the inference procedure with the weight edit, and the effect of the weights alone has not been measured on this split.
> - **Latency.** The same extra passes are why average latency is 7.56 s, against about 1.5 s for the baselines.
> - **Benchmark limits.** Scores measure multiple-choice candidate selection, not each benchmark's official metric. The GUI-360° samples contain no screenshots, and some wrong options can be ruled out by box size alone.
>
> A revised model and a like-for-like evaluation are in progress. Please do not cite these numbers as final.

---

## Why This Exists

- **Single-forward-pass 2B local decision model**: Scores UI action candidates in one forward pass with zero autoregressive decoding, and zero KV cache bloat on Apple Silicon Metal, NVIDIA CUDA, or CPU-only machines.
- **Acts when sure, hands back when not**: As an [MCP server](#mcp-server) it takes the many small choices off a coding agent. On 512 training samples, the decisions above its confidence gate (16% of all) were right 79 of 82 times; the rest go back to the caller with a reason.
- **Native Weight-Space Programming without GPU clusters or gradients**: Built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/), our Rust Weight-Space Programming engine lets coding agents (Claude, Codex, Antigravity, or Grok) directly edit model weights via a declarative Weight-Edit IR (`wsp-edit-ir/1`), failure-activation probing, copy-on-write layer-streaming `safetensors` edits, and holdout-gated rollback across 8 public Computer-Use benchmarks.
- **Pure Apache 2.0 weights with dual-runtime parity**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)) keeps 100% `safetensors` schema compatibility with both native Rust (`candle`) and Python (`transformers`).

---

## Architecture

```mermaid
flowchart LR
    A["Screen & UI Candidates"] --> B["Rust Set-of-Marks & DPI Normalizer"]
    B --> C["Rust candle Runtime (screen caches)"]
    C --> D["8-Benchmark Harness (5 Exploration + 3 Holdout)"]
    D <-->|"Failure traces & Weight-Edit IR"| E["WSP Agent (Claude / Codex / Antigravity / Grok)"]
    E --> F["Copy-on-Write safetensors Writer"]
    F --> G["Hugging Face (preconquer/computer-use-2b-v1)"]
```

### Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/wsp-core` | Core types, normalized `[0..1]` & `[0..1000]` coordinates, macOS Retina 2x & Windows DPI 100%–200% scaling, Set-of-Marks renderer & zoom crop, `d3` chat prompt formatter, cross-platform peak RSS tracker |
| `crates/wsp-engine` | Native Rust `candle` `Qwen3_5Model` (24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder) with `D3Model` readout and `VLX-Decide` `PointerReadout`, parallel and GPU linear-attention scan, tensor-by-tensor loading, screen caches, injection-safe tokenization |
| `crates/wsp-bench` | Loaders and evaluation harness for all 8 public Computer-Use benchmarks (5 Exploration + 3 Holdout Generalization) |
| `crates/wsp-wsp` | Declarative Weight-Edit IR (`wsp-edit-ir/1`), mmap tensor inspector, copy-on-write streaming `safetensors` writer, `NaN`/`Inf` & schema integrity guard, and WSP tuning loop with automatic rollback |
| `crates/wsp-mcp` | Local MCP server: confidence-gated decisions, task loop with screen drivers, masked local traces |
| `crates/wsp-publish` | Hugging Face Hub packaging verifier, `MODEL_MANIFEST.json` builder, license lineage guard, model card generator, and `--dry-run` / upload CLI |
| `crates/wsp-cli` | Single binary `wsp-cu-dm` exposing `mcp_serve`, `perf_bench`, `bench_eval`, `wsp_run`, `wsp_apply`, `wsp_inspect`, `model_publish`, and `parity_check` |

---

## Benchmark Results

> [!WARNING]
> **Under re-evaluation.** `computer-use-2b-v1` was run with zoom verification, the baselines with a single pass. See the notice at the top of this page.

All numbers below are **real measured outputs** from native Rust `candle` execution on the deterministic, leak-free `test` split ([`reports/split-manifest.json`](reports/split-manifest.json); WSP tuning uses `train` only, edit acceptance/rollback uses `val` only, and `test` is evaluated once) recorded in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json) and [`reports/vlx-baseline.json`](reports/vlx-baseline.json). No scores are estimated or fabricated.

- **Hardware & Toolchain**: Apple M5 Max (36 GB RAM), `macos (aarch64)`, `rustc 1.100.0`, Metal (`BF16`)
- **Evaluation Settings**: `seed = 42`, disjoint `train` (512) / `val` (512) / `test` (512) splits (`64` per benchmark per split across 8 public benchmarks); baselines use `som=true,vision=true,profile=FastCpu`; `computer-use-2b-v1` uses `som=true,vision=true,profile=FastCpu,grounding=zoom_verify,zoom_w=0.75`
- **CPU vs Metal Parity (`d3.1-nano`, `parity_check`, text only)**: CPU (`F32`) vs Metal (`BF16`) probability `max_abs_diff = 6.2e-5 < 1e-3` (both select `sign_in` at `99.17%`)
- **Test Margin vs. Best Baseline (`VLX-Decide-2B`)**: **`+11.52` percentage points** (`+20.8%` relative)

### 8-Benchmark Test Comparison (`seed = 42`, `test` split)

| Benchmark | VLX-Decide-2B | d3.1-nano | computer-use-2b-v1 |
|---|---:|---:|---:|
| **ScreenSpot-v2** (`64`) | 85.9% | 79.7% | **95.3%** |
| **ScreenSpot-Pro** (`64`) | 37.5% | 28.1% | **53.1%** |
| **OSWorld-G** (`64`) | **46.9%** | 37.5% | 42.2% |
| **Mind2Web** (`64`) | 64.1% | 54.7% | **75.0%** |
| **GUI-360°** (`64`) | **29.7%** | 21.9% | 28.1% |
| **UI-Vision**\* (`64`) | 40.6% | 35.9% | **82.8%** |
| **VenusBench-GD**\* (`64`) | 70.3% | 57.8% | **92.2%** |
| **OmniAct**\* (`64`) | **67.2%** | 45.3% | 65.6% |
| **Exploration Avg (5)** | 52.8% | 44.4% | **58.8%** |
| **Holdout Avg (3)**\* | 59.4% | 46.4% | **80.2%** |
| **Overall Avg (8)** | 55.3% | 45.1% | **66.8%** |
| **Peak RSS** | 8.40 GB | 8.39 GB | **6.25 GB** |
| **Avg Latency** | 1.53 s | **1.45 s** | 7.56 s |

> **Notes**:
> - `*` = **Holdout generalization** benchmarks. Numbers in parentheses are evaluated `test` sample counts (`n = 512` total, `seed = 42`). **Bold** marks the best score(s) in each row (highest accuracy; lowest RSS/latency).
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json).

### Train / Val / Test Split Summary (`seed = 42`)

| Split | Purpose | Samples | d3.1-nano | computer-use-2b-v1 |
|---|---|---:|---:|---:|
| **train** | WSP hypothesis search & activation probing | 512 | 50.0% | — |
| **val** | Edit acceptance / rollback selection gate | 512 | 44.3% | 69.3% |
| **test** | Final single-shot untouched evaluation | 512 | 45.1% | 66.8% |

### WSP v1 Iteration Summary (`reports/wsp-v1-report.json`)

| Iter | Hypothesis | Val Overall Acc | Val Mean GT Prob | Val Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Train-only sparse backbone final RMSNorm channel scalpel (top_k=512, lambda=40.0, clip=0.15) + temperature (0.85) + 2-stage ZoomVerify grounding (zoom_w=0.75) | 44.34% -> 69.34% | 0.3299 -> 0.5357 | 42.71% -> 79.17% | Pass / Clean | **adopted** |

- **Split Manifest**: [`reports/split-manifest.json`](reports/split-manifest.json) (deterministic SHA-256 disjoint `train`/`val`/`test`, `seed = 42`)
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

# Run all tests (no model download needed)
cargo test --workspace
```

### 2. Run `bench_eval`, `wsp_run`, and `model_publish`

```bash
# Prepare deterministic leak-free train/val/test splits (seed=42) and split-manifest.json
python3 scripts/download_benchmarks.py --out-root data/benchmarks --train-samples 64 --val-samples 64 --test-samples 64 --seed 42 --manifest-out reports/split-manifest.json

# 1) Evaluate baseline separately on train/val/test across all 8 benchmarks (bench_eval)
./target/release/wsp-cu-dm bench_eval \
  --model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --label "vllm-sr/d3.1-nano (baseline)" \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --eval-split all \
  --allow-missing-images \
  --output reports/d3-baseline-splits.json

# 2) Run the Weight-Space Programming tuning loop (train-only search, val-only selection, single-shot test eval)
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
  --grounding-mode zoom-verify \
  --zoom-weight 0.75 \
  --use-vision \
  --allow-missing-images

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

## MCP Server

```bash
claude mcp add wsp-cu-dm -- /path/to/wsp-cu-dm mcp_serve --model-dir /path/to/d3.1-nano
```

Any other stdio MCP client takes the same command. `--demo` instead of `--model-dir` tries the tools without a download.

| Tools | What they do |
|---|---|
| `cu_decide` `cu_decide_batch` `cu_rank` `cu_verify` | Choose, rank, or check on one screen; up to 20,000 candidates |
| `cu_choose_action` | Next action and its target, without executing it |
| `cu_run_task` | Observe, decide, act, verify, until done or handed back |
| `cu_record_trace` `cu_trace_purge` `cu_status` | Local traces, local-handling rate, estimated saved tokens |
| `wsp_inspect` `wsp_status` `wsp_apply` `wsp_rollback` `bench_eval` | Edit, serve, score, and roll back checkpoints |

- **Hands back instead of guessing**: below probability 0.70 or margin 0.15, on errors, when the screen does not change, and before anything irreversible or sensitive (delete, pay, send, passwords).
- **Local only**: stdio, no network. Writes stay in `~/.wsp-cu-dm` (`--state-dir`). Traces are masked, expire after 30 days, and never come from password or payment screens.
- **Bring your own screen driver**: `--driver-cmd` starts a program that answers `{"op":"observe"}` and `{"op":"act",...}` over JSON lines. [`wsp-sim-driver`](crates/wsp-mcp/src/driver.rs) is a working example on a simulated screen. No macOS or Windows driver is included.

---

## Performance

`perf_bench` on an Apple M5 Max (36 GB) that was busy with other work, one synthetic screenshot, 561 tokens, median of 5 ([Metal](reports/perf-metal.json), [CPU](reports/perf-cpu.json)). "Before" is the original layer code in the same process.

| | Before | Now | |
|---|---:|---:|---:|
| Linear-attention scan (Metal) | 1,795 ms | 154 ms | **11.7x** |
| First decision on a screen (Metal) | 2,610 ms | 442 ms | **5.9x** |
| Next decision on the same screen (Metal) | 2,610 ms | 157 ms | **16.7x** |
| Peak memory (Metal) | 8,585 MB | 3,444 MB | **-60%** |
| First decision on a screen (CPU only) | 15.8 s | 15.9 s | 1.0x |
| Next decision on the same screen (CPU only) | 15.8 s | 2.4 s | **6.5x** |
| Peak memory (CPU only) | 12,539 MB | 6,775 MB | **-46%** |

Through MCP on Metal, a six-step task on the simulated screen took 0.6 s and one choice between 2,550 candidates 38 s (27 passes).

```bash
./target/release/wsp-cu-dm perf_bench --model-dir /path/to/d3.1-nano --device metal --check
```

---

## Limits

- **Scores are 8-way multiple choice**, not the official metric of each benchmark. Do not compare them with leaderboards.
- **64 samples per benchmark** give a 95% interval of about ±12 points for one score. New reports carry Wilson intervals and an exact McNemar test; the v1 report has neither.
- **v1 gains include the two-stage zoom**, which the baselines ran without. They are not from the edited weights alone, and cost 5x the latency.
- **GUI-360° has no screenshots** in this dataset. Its scores above come from text alone; new runs leave it out of vision scores.
- **CPU and Metal differ with a screenshot**: probabilities by up to about 0.04 (`F32` vs `BF16`).
- **The word lists behind "irreversible" cannot be complete.** They cover common English, Korean, Japanese, Chinese, and a few words of other languages. Mark dangerous elements `sensitive` in your driver.
- **Trace masking finds what has a form** (mail, phone, card, key, password), not names or street addresses.
- **The copy of v1 on the Hub still carries the manifest of its base model**, so `from_pretrained` fails its default file check. The corrected manifest is in [`artifacts/v1`](artifacts/v1/MODEL_MANIFEST.json) and needs an upload.

---

## Roadmap (Phase 2)

- **Screen drivers** for macOS and Windows behind `cu_run_task`.
- **Continuous local WSP**: Collect failed local UI traces and run offline Weight-Space Programming iterations with automatic holdout regression protection.

---

## Credits & License

- **Weight-Space Programming Engine**: Original Rust-native WSP engine (`wsp-edit-ir/1`, failure-activation probing, copy-on-write layer-streaming `safetensors` edits, holdout-gated rollback) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, built on `Qwen/Qwen3.5-2B`)
- **Published Model**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (Apache 2.0)
- **License**: [Apache 2.0](LICENSE)
