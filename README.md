<div align="center">

<img src="assets/banner.svg" alt="Self-Improving Computer Use: a cursor made of weight tiles misses a target, rewrites a few of its own tiles, and hits it on the third try" width="100%" />

<h1>Self-Improving Computer Use</h1>

**Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models**

*Rust-native engine & CLI for local 2B UI action-selection models. Fine-tunes when memory allows, programs the weights directly when it does not. Runs on macOS, Windows & Linux (even CPU-only), zero Python required, open source under Apache 2.0.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust: candle](https://img.shields.io/badge/Rust-candle-orange.svg)](https://github.com/huggingface/candle)
[![Hugging Face: preconquer/computer-use-2b-v1](https://img.shields.io/badge/Hugging%20Face-preconquer%2Fcomputer--use--2b--v1-yellow.svg)](https://huggingface.co/preconquer/computer-use-2b-v1)
[![Built for: Preconquer by Goyo Drive](https://img.shields.io/badge/Built%20for-Preconquer%20by%20Goyo%20Drive-black.svg)](https://goyodrive.com/product/preconquer/)

[Why This Exists](#why-this-exists) · [Architecture](#architecture) · [Hybrid Tuning](#hybrid-tuning) · [Benchmark Results](#benchmark-results) · [30-Second Quickstart](#30-second-quickstart) · [MCP Server](#mcp-server) · [Performance](#performance) · [Limits](#limits) · [Roadmap](#roadmap-phase-2) · [Credits & License](#credits--license)

</div>

> [!NOTE]
> **The first v1 weights were replaced on 2026-12-17.** Their `+11.52` point margin mixed an extra zoom-verification step (up to 9 passes, 7.56 s average latency) with the weight edit; measured like-for-like on the v2 confirm split, those weights changed one-pass accuracy by −0.10 pp (exact McNemar p = 1.0000). Their tables are kept under History in [Benchmark Results](#benchmark-results).
>
> The 1-epoch LoRA release scores 72.19% one pass, 88.00% with Shortlist verification, and 92.86% with every candidate verified on confirm. [Benchmark Results](#benchmark-results) also records the holdout regression and swapped-instruction scores.

---

## Why This Exists

- **Single-forward-pass 2B local decision model**: Scores UI action candidates in one forward pass with zero autoregressive decoding, and zero KV cache bloat on Apple Silicon Metal, NVIDIA CUDA, or CPU-only machines.
- **Acts when sure, hands back when not**: As an [MCP server](#mcp-server) it takes the many small choices off a coding agent. On 512 training samples, the decisions above its confidence gate (16% of all) were right 79 of 82 times; the rest go back to the caller with a reason.
- **Fine-tunes when memory allows, programs weights when it does not**: A memory planner reads your free RAM (or VRAM) and the checkpoint header, then picks the strongest mode that fits: LoRA on every layer, LoRA on the last layers, the decision tail, the readout, or Weight-Space Programming. Out of memory mid-run? It steps down a mode instead of crashing your laptop.
- **One gate for every change**: Fine-tuned tensors and agent-written weight edits (`wsp-edit-ir/1`) go through the same `val` holdout gate, the same `NaN`/`Inf` guard, and the same copy-on-write `safetensors` writer. A change that does not beat the base on held-out data is rolled back. Built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/).
- **No GPU cluster, no Python**: Training runs in pure Rust (`candle`) on one machine. Coding agents (Claude, Codex, Antigravity, or Grok) can still drive the WSP loop by inspecting and editing weights directly.
- **Pure Apache 2.0 weights with dual-runtime parity**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)) keeps 100% `safetensors` schema compatibility with both native Rust (`candle`) and Python (`transformers`); both runtimes read its merged LoRA weights and agree within `6.4e-5` on option probabilities ([`scripts/check_python_lora_parity.py`](scripts/check_python_lora_parity.py)).

---

## Architecture

```mermaid
flowchart LR
    A["Screen & UI Candidates"] --> B["Rust Set-of-Marks & DPI Normalizer"]
    B --> C["Rust candle Runtime"]
    C --> D["8-Benchmark Harness (train / val / test)"]
    M["Memory Planner (RAM, VRAM, checkpoint header)"] --> P{"Fits?"}
    D -->|"train traces"| P
    P -->|"yes"| FT["Fine-Tune: all-layer LoRA > back-layer LoRA > tail > head"]
    P -->|"no, or OOM"| W["WSP: Weight-Edit IR (Claude / Codex / Antigravity / Grok)"]
    FT -->|"then"| W
    FT --> G["Holdout Gate on val + NaN/Inf Guard"]
    W --> G
    G -->|"adopt"| F["Copy-on-Write safetensors Writer"]
    G -->|"reject"| R["Roll back"]
    F --> H["Hugging Face"]
```

### Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/sicu-core` | Core types, normalized `[0..1]` & `[0..1000]` coordinates, macOS Retina 2x & Windows DPI 100%–200% scaling, Set-of-Marks renderer & zoom crop, `d3` chat prompt formatter, cross-platform peak RSS tracker, total & available system memory (macOS, Linux cgroups, Windows, NVIDIA VRAM) |
| `crates/sicu-engine` | Native Rust `candle` `Qwen3_5Model` (24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder) with `D3Model` readout and `VLX-Decide` `PointerReadout`, parallel and GPU linear-attention scan, M5 Neural Accelerator matrix products, tensor-by-tensor loading, screen caches, injection-safe tokenization |
| `crates/sicu-bench` | Loaders and evaluation harness for all 8 public Computer-Use benchmarks (5 Exploration + 3 Holdout Generalization) |
| `crates/sicu-tune` | Hybrid tuning: memory planner with OOM step-down, pure Rust fine-tuning (multi-layer LoRA with a from-scratch Gated DeltaNet backward, tail, head), WSP Weight-Edit IR (`wsp-edit-ir/1`) and hypotheses, shared holdout gate, copy-on-write streaming `safetensors` writer with `NaN`/`Inf` & schema guard |
| `crates/sicu-mcp` | Local MCP server: confidence-gated decisions, task loop with screen drivers, masked local traces. `tune_run` uses the same planner for benchmark training and can fit verified desktop clicks |
| `crates/sicu-desktop` | Real-screen driver (`sicu-desktop-driver`): macOS Accessibility, Windows UI Automation, Linux AT-SPI. Actions that would take the focus are refused where that path is not confirmed |
| `crates/sicu-publish` | Hugging Face Hub packaging verifier, `MODEL_MANIFEST.json` builder, license lineage guard, model card generator, and `--dry-run` / upload CLI |
| `crates/sicu-cli` | Single binary `sicu` exposing `tune`, `tune_apply`, `wsp_inspect`, `bench_eval`, `mcp_serve`, `perf_bench`, `neural_accel_bench`, `model_publish`, and `parity_check` |
| `crates/sicu-testkit` | Tiny random checkpoints for fast tests, plus the fine-tune smoke test |

---

## Hybrid Tuning

Weight-Space Programming edits a handful of readable directions at a time. It needs almost no memory, but each hypothesis moves few parameters and must pass a full evaluation, so the gains it can reach are limited. Gradient fine-tuning moves many more parameters per pass, but training state can outgrow a 16 GB laptop. `sicu tune` uses both:

1. **Plan.** Estimate the peak memory of every mode from the checkpoint header (no weights read) and compare it with available memory minus a safety margin (10% of total or 1 GiB, whichever is larger).
2. **Fine-tune first.** Train the strongest mode that fits. Out of memory, over the budget, or a diverging loss steps down to the next mode; `--mode` pins where the ladder starts.
3. **WSP next.** Search weight-edit hypotheses on top of an adopted fine-tune, or alone when no fine-tune fits.
4. **Gate everything.** Each candidate is written copy-on-write and adopted only if `val` improves without a holdout regression. `test` is scored once at the end.

| Mode | What trains | Trainable on d3.1-nano |
|---|---|---:|
| `lora` | Rank-16 adapters on all 24 text layers: attention `q/k/v/o`, Gated DeltaNet `in_proj_qkv/in_proj_z/out_proj`, MLP `gate/up/down` | 15.6 M |
| `lora_back` | The same adapters on the last quarter of the layers (18–23) | 3.9 M |
| `tail_full` | Last layer's MLP, final norm, and code readout | 38.3 M |
| `tail_lora` | Adapters on the last layer's MLP | 0.43 M |
| `head` | Code readout | 0.52 M |

Layer LoRA defaults to AdamW. `--optimizer muon` on `sicu tune`, and the `optimizer` field of MCP `tune_plan` and `tune_run`, selects Muon for the adapter matrices (momentum 0.95, Nesterov, five Newton-Schulz steps, decoupled weight decay). A parameter that is not a matrix still uses AdamW. Muon keeps one momentum buffer per parameter, so the planner's estimate is one `F32` value per trained parameter below AdamW.

### Multi-layer LoRA, end to end in Rust

- **One forward for training and inference.** The training path runs the inference model's own weights with differentiable norms, softmax and attention, and matches its option probabilities within `1e-3` (measured: `1.2e-7` on CPU, `0` on Metal). Inference code and speed are unchanged.
- **Gated DeltaNet backward, written from scratch.** The chunked linear-attention scan is a `candle` custom op with forward and backward on CPU (`rayon`), Metal, and CUDA. It keeps one state per 64-token chunk and recomputes inside the chunk; finite-difference tests cover the scan inputs, `conv1d`, gate, beta, `A_log`, and `dt_bias` on CPU and Metal.
- **Fits on a laptop.** Base weights stay `BF16` and frozen (vision tower included); adapters and optimizer state are `F32` (two AdamW moments, or one Muon momentum). Layers are checkpointed, so only one layer's graph is alive, and frozen projections pass gradients to their inputs without building weight-sized gradients.
- **Train data only.** Training reads the `fit` rows of [`reports/split-manifest-v2.json`](reports/split-manifest-v2.json) (1,942 samples of ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G, Multimodal-Mind2Web) and refuses anything else; UI-Vision, VenusBench-GD and OmniAct are never trained on. Two losses: cross-entropy over the options of the decision prompt, and yes/no cross-entropy on the zoom-verify prompt for one correct and one wrong candidate crop.
- **Plain checkpoints.** Every epoch is merged into ordinary `BF16` `model.safetensors` by the copy-on-write writer, checked for `NaN`/`Inf`, and judged on `val`. The Rust and the Python runtime both load the result ([`scripts/check_python_lora_parity.py`](scripts/check_python_lora_parity.py)).

```bash
# What would run on this machine? Prints every mode's estimated peak; reads no weights.
./target/release/sicu tune --strategy auto --dry-run --base-model-dir /path/to/d3.1-nano
```

On an Apple M5 Max (36 GB, 17.2 GB free at the time) the planner chose `lora` for `d3.1-nano` on Metal with an estimated peak of 9.31 GiB for a 1,536-token prompt and a 4K screenshot. With `--memory-budget-gb 9.2` it takes `lora_back` (8.87 GiB), with `8` the tail (3.74 GiB), and with `3.5` nothing fits and it falls back to WSP. `--strategy finetune` or `--strategy wsp` forces one path; `--plan-seq-len` and `--plan-max-image-pixels` plan for a known prompt length and screenshot size.

The layer-LoRA estimate adds up the weights, the adapters with their gradients and optimizer state, the checkpointed layer inputs, one layer's graph, the scan's chunk states, runtime overhead, and the largest screenshot's decode on the CPU. On a GPU the per-pass parts are scaled by candle's buffer pool (power-of-two sizes held until the layer's sync, measured at 2.1x). Peak measured as the process footprint (Metal buffers included) on the M5 Max:

| Run | Device | Longest prompt | Largest screenshot | Estimated | Measured | Error |
|---|---|---:|---:|---:|---:|---:|
| Full epoch, 1,942 train samples | Metal | 796 tokens | 126 Mpx | 7.51 GiB | 8.16 GiB | −8.0% |
| 40 Mind2Web samples | Metal | 741 tokens | 126 Mpx | 7.32 GiB | 7.52 GiB | −2.7% |
| 40 ScreenSpot-Pro samples | Metal | 644 tokens | 20 Mpx | 6.30 GiB | 5.82 GiB | +8.2% |
| 12 samples, 4 benchmarks | CPU (`F32`) | 682 tokens | – | 8.49 GiB | 8.88 GiB | −4.4% |

---

## Benchmark Results

### Multi-layer LoRA release

On 2026-12-18, one epoch of rank-16 LoRA on all 24 text layers replaced the previous option pointer in computer-use-2b-v1. The run trained 15.6 million parameters on 1,942 fit samples and took about 4 hours on an M5 Max. The release uses the plain BF16 merge evaluated on confirm ([report](reports/lora-v1-report.json), [per-sample predictions](reports/lora-v1-predictions.jsonl)).

The checkpoint failed the training `val` gate. Holdout accuracy fell from 85.94% to 83.85%, and OmniAct fell from 95.31% to 78.12%. With instructions swapped, it still picked the original target 37.52% of the time, 16.09 points above the base's 21.43%. Part of the confirm gain may come from cues other than the instruction.

Merging that same epoch at a lower scale does not remove the shortcut. On `val` (448 items) Shortlist moves from 87.72% to 90.62% at scale 0.25, 92.41% at 0.5 and 90.18% at 0.75, and the holdout moves from 85.94% to 89.06%, 90.62% and 87.50%. Swapped-instruction accuracy moves from 23.21% to 29.69%, 35.71% and 42.19% (exact McNemar p = 9.0e-6, 2.3e-12 and 1.1e-17). Each scale fails the shortcut check. None is published, and confirm was not run on those merges. Per-sample outcomes are in [`reports/lora-v2-predictions.jsonl`](reports/lora-v2-predictions.jsonl); the decision is in [`reports/lora-v2-report.json`](reports/lora-v2-report.json).

A 90-step run of the swapped-instruction penalty (weight 4, learning rate 1e-4, merge scale 1) was judged on that same `val` split. Shortlist moved from 87.72% to 88.84% and the holdout stayed at 85.94%, so the `val` gate adopted it. Against the base the Shortlist difference is 14 wins and 9 losses (exact McNemar p = 0.405). Swapped-instruction accuracy moved from 23.21% to 23.88% (p = 0.701), so the shortcut check passed. Confirm was not run, and this checkpoint is not published.

The training loss can now penalize a swapped instruction when the original answer becomes more likely than it was under the base model. A checkpoint from that loss is published only when the `val` gate adopts it, the shortcut check passes, and confirm Shortlist is higher than the published v1 at p < 0.05 with neither other procedure significantly worse.

### Muon vs AdamW on d3.1-nano

Both optimizers used the same 90-step schedule length, rank-16 LoRA on all 24 text layers, batch size 16, seed 42, and swapped-instruction penalty weight 4 on an M5 Max with Metal neural acceleration. Three 30-step Muon learning-rate trials scored 87.05% (3e-5), 86.61% (1e-4), and 83.48% (3e-4) on `val` Shortlist. The 3e-5 trial continued to step 90. WCD-68 trained one AdamW rate for 90 steps and evaluated three separate merge scales.

| Optimizer | Checkpoint step | Val Shortlist (%) | Val holdout (%) | Val swapped (%) | Final mean loss | Training time (s) | Peak footprint (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 90 | 88.84 | 85.94 | 23.88 | 0.5726 | 6356 | 7.68 |
| Muon | 90 | 87.28 | 84.90 | 22.99 | 0.6148 | 3493 | 7.67 |

Muon tied its step-60 Shortlist and holdout scores at step 90. All three Muon checkpoints fell below the base's 87.72% Shortlist and 85.94% holdout, and all passed the swapped-instruction check. The val gate rejected them, so confirm and publication were skipped. AdamW remains the default.

The report records every Muon step and the four logged AdamW steps. Muon's running mean first crossed AdamW's final loss at step 2 (77.3 s), then finished above it. The training counters cover resumed runs on a shared machine, and one full run per optimizer at seed 42 cannot separate the optimizer effect from variation across seeds. See the [report](reports/lora-muon-report.json) and [per-sample predictions](reports/lora-muon-predictions.jsonl).

### Visual pointer experiment

The rank-32 pointer fitted on a visual LoRA checkpoint scored 82.81% on val Shortlist verification, compared with 89.51% for the published v1 and 87.05% for the same LoRA with no pointer. The candidate missed the val accuracy, holdout, and coordinate gates. Confirm was skipped and the published v1 stayed active. See the [experiment results](reports/visual-pointer-experiment.md) for all three procedures, benchmark-level measurements, and the release decision.

### What the weight edit adds

The confirm split has 1,050 samples, 150 from each of seven benchmarks with real screenshots ([split manifest](reports/split-manifest-v2.json)). The split was fixed before scoring and shares no sample or screenshot with tuning data. The LoRA checkpoint ran after the comparison models on the same M5 Max with Metal. These scores measure multiple-choice candidate selection given perfect candidates (verified ground-truth boxes), without detection. See the [LoRA report](reports/lora-v1-report.json) for the released model and the [v2 report](reports/wsp-v2-report.json) for the comparison models.

Each cell is Macro Avg (7) with its 95% Wilson CI in small type. Columns are inference procedures, so compare down a column. Bold is the best in its column. Every model is measured with every procedure.

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | 68.86% <sub>[66.0, 71.6]</sub> | 84.48% <sub>[82.2, 86.5]</sub> | 89.24% <sub>[87.2, 91.0]</sub> |
| d3.1-nano (base) | 55.71% <sub>[52.7, 58.7]</sub> | 84.67% <sub>[82.4, 86.7]</sub> | 86.57% <sub>[84.4, 88.5]</sub> |
| **computer-use-2b-v1 (ours)** | **72.19%** <sub>[69.4, 74.8]</sub> | **88.00%** <sub>[85.9, 89.8]</sub> | **92.86%** <sub>[91.1, 94.3]</sub> |

With every candidate verified, computer-use-2b-v1 scores +3.62 pp against VLX-Decide-2B (30 lost / 68 won, exact McNemar p = 0.0002): computer-use-2b-v1 is significantly better.

Per benchmark: accuracy (%), n = 150 per benchmark. Avg is Macro Avg (7). Rows are grouped by procedure; bold is the best in its column within a procedure.

| Model | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **One pass** | | | | | | | | |
| VLX-Decide-2B | 80.0 | 57.3 | 76.0 | 78.7 | 57.3 | **74.7** | 58.0 | 68.9 |
| d3.1-nano (base) | 68.0 | 42.0 | 65.3 | 68.0 | 38.7 | 57.3 | 50.7 | 55.7 |
| **computer-use-2b-v1 (ours)** | **82.0** | **67.3** | **80.0** | **88.7** | **59.3** | 68.0 | **60.0** | **72.2** |
| **Shortlist verification** | | | | | | | | |
| VLX-Decide-2B | 92.7 | 87.3 | **86.7** | 86.0 | 73.3 | 88.0 | **77.3** | 84.5 |
| d3.1-nano (base) | 93.3 | 90.0 | 77.3 | 88.0 | **81.3** | 88.7 | 74.0 | 84.7 |
| **computer-use-2b-v1 (ours)** | **97.3** | **94.7** | 84.0 | **96.7** | 80.0 | **92.0** | 71.3 | **88.0** |
| **Every candidate verified** | | | | | | | | |
| VLX-Decide-2B | 96.7 | 90.0 | **92.0** | 89.3 | 84.7 | 92.7 | **79.3** | 89.2 |
| d3.1-nano (base) | 97.3 | 89.3 | 78.7 | 92.0 | 83.3 | 91.3 | 74.0 | 86.6 |
| **computer-use-2b-v1 (ours)** | **99.3** | **94.7** | 90.0 | **96.7** | **95.3** | **96.7** | 77.3 | **92.9** |

\* Holdout benchmark, never used for fitting the weights.

GUI-360°, in the earlier `test` split, is not in the confirm split: its samples have no screenshots, and every confirm sample needs a real one (`scripts/prepare_v2_dataset.py`).

Holdout (3), the benchmarks never used for fitting (UI-Vision, VenusBench-GD, OmniAct), in the Macro Avg (7) layout:

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | **63.33%** | 79.56% | 85.56% |
| d3.1-nano (base) | 48.89% | **81.33%** | 82.89% |
| **computer-use-2b-v1 (ours)** | 62.44% | 81.11% | **89.78%** |

Cost per question, over the models measured with each procedure. VLX-Decide-2B's every-candidate latency comes from its later run, not interleaved with the others:

| Procedure | Avg passes | Avg latency |
|---|---:|---:|
| One pass | 1.00 | 509–526 ms |
| Shortlist verification | 2.74–4.14 | 849–1166 ms |
| Every candidate verified | 8.85 | 1788–2195 ms |

computer-use-2b-v1 against d3.1-nano on the same questions:

- **One pass**: +16.48 pp, significant (exact McNemar p < 0.0001).
- **Shortlist verification**: +3.33 pp, significant (exact McNemar p = 0.0046).
- **Every candidate verified**: +6.29 pp, significant (exact McNemar p < 0.0001).

<details><summary>History: replaced pointer weights (2026-12-18)</summary>

The rank-64 pointer released on 2026-12-17 scored 58.86% one pass, 83.43% with Shortlist verification, and 87.05% with every candidate verified. The LoRA checkpoint gained 13.33, 4.57, and 5.81 percentage points respectively on the same confirm questions (exact McNemar p < 0.001 each). The previous weights and per-benchmark scores are recorded in the [v2 report](reports/wsp-v2-report.json). The pointer recipe remains in [`recipes/wsp-v2-recipe.json`](recipes/wsp-v2-recipe.json).

</details>

<details><summary>History: replaced v1 weights (2026-12-16, mixed procedure)</summary>

> [!WARNING]
> **Mixed procedure.** The replaced v1 weights were run with zoom verification, the baselines with a single pass, so these tables do not measure the weights alone.

These are results of the **first v1 weights** (norm-channel edit, WSP only), which `preconquer/computer-use-2b-v1` carried until 2026-12-17.

All numbers below are **real measured outputs** from native Rust `candle` execution on the deterministic, leak-free `test` split ([`reports/split-manifest.json`](reports/split-manifest.json); WSP tuning uses `train` only, edit acceptance/rollback uses `val` only, and `test` is evaluated once) recorded in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json) and [`reports/vlx-baseline.json`](reports/vlx-baseline.json). No scores are estimated or fabricated.

- **Hardware & Toolchain**: Apple M5 Max (36 GB RAM), `macos (aarch64)`, `rustc 1.100.0`, Metal (`BF16`)
- **Evaluation Settings**: `seed = 42`, disjoint `train` (512) / `val` (512) / `test` (512) splits (`64` per benchmark per split across 8 public benchmarks); baselines use `som=true,vision=true,profile=FastCpu`; the replaced v1 weights use `som=true,vision=true,profile=FastCpu,grounding=zoom_verify,zoom_w=0.75`
- **CPU vs Metal Parity (`d3.1-nano`, `parity_check`, text only)**: CPU (`F32`) vs Metal (`BF16`) probability `max_abs_diff = 6.2e-5 < 1e-3` (both select `sign_in` at `99.17%`)
- **Mixed-procedure margin vs. best single-pass baseline (`VLX-Decide-2B`)**: **`+11.52` percentage points** (`+20.8%` relative). This is the measured overall average 66.8% minus 55.3%. It mixes zoom verification (up to 9 passes) with the weight edit and is not the effect of the weights alone. Like-for-like numbers are in [What the weight edit adds](#what-the-weight-edit-adds).

### 8-Benchmark Test Comparison (`seed = 42`, `test` split)

| Benchmark | VLX-Decide-2B | d3.1-nano | replaced v1 (2026-12-16) |
|---|---:|---:|---:|
| **ScreenSpot-v2** (`64`) | 85.9% | 79.7% | 95.3% |
| **ScreenSpot-Pro** (`64`) | 37.5% | 28.1% | 53.1% |
| **OSWorld-G** (`64`) | 46.9% | 37.5% | 42.2% |
| **Mind2Web** (`64`) | 64.1% | 54.7% | 75.0% |
| **GUI-360°** (`64`) | 29.7% | 21.9% | 28.1% |
| **UI-Vision**\* (`64`) | 40.6% | 35.9% | 82.8% |
| **VenusBench-GD**\* (`64`) | 70.3% | 57.8% | 92.2% |
| **OmniAct**\* (`64`) | 67.2% | 45.3% | 65.6% |
| **Exploration Avg (5)** | 52.8% | 44.4% | 58.8% |
| **Holdout Avg (3)**\* | 59.4% | 46.4% | 80.2% |
| **Overall Avg (8)** | 55.3% | 45.1% | 66.8% |
| **Peak RSS** | 8.40 GB | 8.39 GB | **6.25 GB** |
| **Avg Latency** | 1.53 s | **1.45 s** | 7.56 s |

> **Notes**:
> - `*` = **Holdout generalization** benchmarks. Numbers in parentheses are evaluated `test` sample counts (`n = 512` total, `seed = 42`). **Bold** marks the best score(s) in each row (highest accuracy; lowest RSS/latency).
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are in [`reports/wsp-v1-report.json`](reports/wsp-v1-report.json).

### Train / Val / Test Split Summary (`seed = 42`)

| Split | Purpose | Samples | d3.1-nano | replaced v1 (2026-12-16) |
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
- **Published Model**: these weights were served as [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) until 2026-12-17 and remain in its commit history (`schema_integrity_passed: true`, `nan_inf_check_passed: true`)

</details>

---

<!-- wcd87:begin -->
## Held-out WebClick grounding

WebClick contributes 96 screened, distinct screenshots (32 per bucket). These scores use screenshot-derived proposals and independent labels. The annotation covers the requested target. The native detector and OCR paths are diagnostic under the current MCP policy. The permission column measures that policy. OS execution was untested.

Training moved IoU ≥0.50 recall from 18/96 to 25/96 at 48 proposals. Center recall was 56/96 for both native checkpoints.
With identical ordered proposals, public v1 chose a correct point on 28/56 reachable items and d3.1-nano on 35/56. On all screens, the trained pair hit 28/96. Tile with public v1 hit 48/96 and its gate allowed 2 predictions, including 2 incorrect points.

### WebClick / all

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 33/96 (34.38%) [25.00%, 43.75%] | 33/56 (58.93%) | 0/96 (0.00%) | 0 | 96 | 0 | 1019.0 / 1475.1 |
| Tile + public 2B | 48/96 (50.00%) [39.58%, 60.42%] | 48/69 (69.57%) | 2/96 (2.08%) | 2 | 94 | 0 | 990.0 / 1579.5 |
| Tesseract + edges + public 2B | 32/96 (33.33%) [23.96%, 43.75%] | 32/79 (40.51%) | 0/96 (0.00%) | 0 | 96 | 0 | 1282.2 / 1857.6 |
| screen-bbox-v1 + d3.1-nano | 35/96 (36.46%) [27.08%, 45.83%] | 35/56 (62.50%) | 0/96 (0.00%) | 0 | 96 | 0 | 1151.3 / 1554.3 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 28/96 (29.17%) [19.79%, 38.54%] | 28/56 (50.00%) | 0/96 (0.00%) | 0 | 96 | 0 | 1043.2 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 17 / 28 / 44 / 56 of 96 [47.92%, 68.75%] at 48 | 6 / 8 / 15 / 18 of 96 [11.46%, 27.08%] at 48 | 0.229 |
| Tile | 21 / 37 / 53 / 69 of 96 [62.50%, 81.25%] at 48 | 4 / 10 / 21 / 27 of 96 [18.75%, 37.50%] at 48 | 0.326 |
| Tesseract | 53 / 64 / 73 / 79 of 96 [73.96%, 89.58%] at 48 | 10 / 15 / 17 / 20 of 96 [12.50%, 29.17%] at 48 | 0.296 |
| screen-bbox-v1 | 17 / 32 / 50 / 56 of 96 [47.92%, 67.71%] at 48 | 8 / 17 / 23 / 25 of 96 [17.71%, 35.42%] at 48 | 0.276 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -5.21 [-15.62, +4.17] | +0.00 [-8.33, +8.33] | +7.29 [+0.00, +15.62] |
| Tile + public 2B | -20.83 [-32.29, -8.33] | -13.54 [-26.04, -2.08] | -2.08 [-11.46, +7.29] |
| Tesseract + edges + public 2B | -4.17 [-15.62, +7.29] | -23.96 [-36.46, -12.50] | +5.21 [-4.17, +14.58] |
| screen-bbox-v1 + d3.1-nano | -7.29 [-14.58, +0.00] | Identical proposals | Identical proposals |

### WebClick / agentbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 7/32 (21.88%) [9.38%, 37.50%] | 7/13 (53.85%) | 0/32 (0.00%) | 0 | 32 | 0 | 1090.9 / 1520.0 |
| Tile + public 2B | 18/32 (56.25%) [37.50%, 71.88%] | 18/25 (72.00%) | 1/32 (3.12%) | 1 | 31 | 0 | 943.9 / 1601.2 |
| Tesseract + edges + public 2B | 9/32 (28.12%) [12.50%, 43.75%] | 9/30 (30.00%) | 0/32 (0.00%) | 0 | 32 | 0 | 1335.8 / 1889.9 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/13 (76.92%) | 0/32 (0.00%) | 0 | 32 | 0 | 1165.3 / 1588.1 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 9/32 (28.12%) [12.50%, 43.75%] | 9/13 (69.23%) | 0/32 (0.00%) | 0 | 32 | 0 | 1084.4 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 3 / 4 / 10 / 13 of 32 [25.00%, 59.38%] at 48 | 2 / 3 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.213 |
| Tile | 6 / 11 / 19 / 25 of 32 [62.50%, 90.62%] at 48 | 1 / 3 / 8 / 10 of 32 [15.62%, 46.88%] at 48 | 0.368 |
| Tesseract | 24 / 27 / 30 / 30 of 32 [84.38%, 100.00%] at 48 | 6 / 8 / 9 / 9 of 32 [12.50%, 43.75%] at 48 | 0.366 |
| screen-bbox-v1 | 4 / 10 / 10 / 13 of 32 [25.00%, 56.25%] at 48 | 3 / 5 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.212 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | +6.25 [+0.00, +15.62] | +0.00 [-15.62, +15.62] | +0.00 [-12.50, +12.50] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -37.50 [-56.25, -21.88] | -9.38 [-25.00, +3.12] |
| Tesseract + edges + public 2B | +0.00 [-18.75, +18.75] | -53.12 [-71.88, -34.38] | -6.25 [-18.75, +6.25] |
| screen-bbox-v1 + d3.1-nano | -3.12 [-12.50, +6.25] | Identical proposals | Identical proposals |

### WebClick / calendars

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 12/32 (37.50%) [21.88%, 53.12%] | 12/22 (54.55%) | 0/32 (0.00%) | 0 | 32 | 0 | 944.0 / 1470.4 |
| Tile + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 1/32 (3.12%) | 1 | 31 | 0 | 1093.1 / 1579.5 |
| Tesseract + edges + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 0/32 (0.00%) | 0 | 32 | 0 | 1209.1 / 1761.6 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/22 (45.45%) | 0/32 (0.00%) | 0 | 32 | 0 | 1190.8 / 1556.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 8/32 (25.00%) [12.50%, 40.62%] | 8/22 (36.36%) | 0/32 (0.00%) | 0 | 32 | 0 | 987.8 / 1565.2 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 8 / 13 / 18 / 22 of 32 [53.12%, 84.38%] at 48 | 4 / 4 / 5 / 5 of 32 [3.12%, 28.12%] at 48 | 0.225 |
| Tile | 5 / 10 / 14 / 21 of 32 [46.88%, 81.25%] at 48 | 1 / 3 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.217 |
| Tesseract | 11 / 15 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 2 / 3 / 4 of 32 [3.12%, 25.00%] at 48 | 0.216 |
| screen-bbox-v1 | 6 / 11 / 19 / 22 of 32 [53.12%, 84.38%] at 48 | 3 / 6 / 7 / 8 of 32 [9.38%, 40.62%] at 48 | 0.292 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -12.50 [-31.25, +6.25] | +0.00 [-9.38, +9.38] | +9.38 [+0.00, +18.75] |
| Tile + public 2B | -6.25 [-28.12, +15.62] | +3.12 [-15.62, +21.88] | +6.25 [-12.50, +21.88] |
| Tesseract + edges + public 2B | -6.25 [-28.12, +18.75] | +3.12 [-15.62, +21.88] | +12.50 [+3.12, +25.00] |
| screen-bbox-v1 + d3.1-nano | -6.25 [-21.88, +9.38] | Identical proposals | Identical proposals |

### WebClick / humanbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 14/32 (43.75%) [28.12%, 59.38%] | 14/21 (66.67%) | 0/32 (0.00%) | 0 | 32 | 0 | 1022.2 / 1472.8 |
| Tile + public 2B | 20/32 (62.50%) [46.88%, 78.12%] | 20/23 (86.96%) | 0/32 (0.00%) | 0 | 32 | 0 | 933.1 / 1431.6 |
| Tesseract + edges + public 2B | 13/32 (40.62%) [25.00%, 56.25%] | 13/28 (46.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1301.8 / 1905.7 |
| screen-bbox-v1 + d3.1-nano | 15/32 (46.88%) [28.12%, 62.50%] | 15/21 (71.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1097.7 / 1518.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 11/32 (34.38%) [18.75%, 50.00%] | 11/21 (52.38%) | 0/32 (0.00%) | 0 | 32 | 0 | 1057.5 / 1622.6 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 6 / 11 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 1 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.250 |
| Tile | 10 / 16 / 20 / 23 of 32 [56.25%, 87.50%] at 48 | 2 / 4 / 9 / 11 of 32 [18.75%, 50.00%] at 48 | 0.393 |
| Tesseract | 18 / 22 / 27 / 28 of 32 [75.00%, 96.88%] at 48 | 4 / 5 / 5 / 7 of 32 [9.38%, 37.50%] at 48 | 0.305 |
| screen-bbox-v1 | 7 / 11 / 21 / 21 of 32 [50.00%, 81.25%] at 48 | 2 / 6 / 10 / 10 of 32 [15.62%, 46.88%] at 48 | 0.325 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -9.38 [-28.12, +9.38] | +0.00 [-15.62, +15.62] | +12.50 [-3.12, +28.12] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -6.25 [-28.12, +15.62] | -3.12 [-21.88, +15.62] |
| Tesseract + edges + public 2B | -6.25 [-21.88, +9.38] | -21.88 [-40.62, -3.12] | +9.38 [-9.38, +28.12] |
| screen-bbox-v1 + d3.1-nano | -12.50 [-25.00, -3.12] | Identical proposals | Identical proposals |

Intervals including zero leave the paired result inconclusive. The detector and selector answer different questions. The conditional selector column uses the same eligible candidates for the d3.1-nano and trained 2B comparison.

[Protocol, checkpoint hashes, predictions and reproduction commands](https://github.com/gogoymh/self-improving-computer-use/blob/preconquer-gogoymh/reports/wcd87/README.md).
<!-- wcd87:end -->

<!-- integrated-v1:begin -->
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
<!-- integrated-v1:end -->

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

| OS | CPU | Metal | CUDA |
|---|---|---|---|
| macOS, Apple Silicon | CI (`macos-15`) | M5 Max: tests incl. finite differences, full training run | – |
| macOS, Intel | CI (`macos-15-intel`): falls back to CPU | – | – |
| Linux x86_64 | CI (`ubuntu-latest`) | – | Code and tests written; **not compiled or run** (no NVIDIA toolchain here) |
| Windows x86_64 | CI (`windows-latest`) | – | Code and tests written; **not compiled or run** (no NVIDIA toolchain here) |

CI runs the CPU training tests on every push: device fallback, Gated DeltaNet backward, training-path parity and LoRA gradients, LoRA train/merge/gate on tiny `sicu-testkit` checkpoints, the planner's step-down ladder, Muon updates, and a Muon layer-LoRA run on a tiny checkpoint. `--device auto` picks CUDA, then Metal (`BF16`, or `F32` on Apple GPUs without `BF16`), then CPU, and logs why.

### 2. Run `bench_eval`, `tune`, and `model_publish`

```bash
# Prepare deterministic leak-free train/val/test splits (seed=42) and split-manifest.json
python3 scripts/download_benchmarks.py --out-root data/benchmarks --train-samples 64 --val-samples 64 --test-samples 64 --seed 42 --manifest-out reports/split-manifest.json

# 1) Evaluate baseline separately on train/val/test across all 8 benchmarks (bench_eval)
./target/release/sicu bench_eval \
  --model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --label "vllm-sr/d3.1-nano (baseline)" \
  --device auto \
  --image-profile fast-cpu \
  --seed 42 \
  --eval-split all \
  --allow-missing-images \
  --output reports/d3-baseline-splits.json

# 2) Hybrid tuning: fine-tune if memory allows, then WSP (train-only search, val-only selection, single-shot test eval)
./target/release/sicu tune \
  --strategy auto \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --data-root data/benchmarks \
  --out-dir artifacts/tune \
  --report-out reports/tune-v2-report.json \
  --recipe-out recipes/tune-v2-recipe.json \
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
./target/release/sicu model_publish \
  --checkpoint-dir artifacts/tune \
  --base-model-dir "$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b" \
  --repo-id <your-name>/computer-use-2b-v1 \
  --license apache-2.0 \
  --report reports/tune-v2-report.json \
  --dry-run
```

Omit `--dry-run` with `$HF_TOKEN` set to upload; the upload is one commit and deletes Hub files the package no longer has. The published 2B checkpoint is [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1), built from [`artifacts/v1`](artifacts/v1) with `--report reports/lora-v1-report.json --comparison-report reports/wsp-v2-report.json`; a better checkpoint replaces it instead of starting a new repository.
When the weights, the card or the banner change, upload `artifacts/v1` to v1 again and confirm with `python3 scripts/check_hf_sync.py --require-network` that the Hub files and card match `MODEL_MANIFEST.json` byte for byte.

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
claude mcp add sicu -- /path/to/sicu mcp_serve --model-dir /path/to/d3.1-nano
```

Any other stdio MCP client takes the same command. `--demo` instead of `--model-dir` tries the tools without a download.

| Tools | What they do |
|---|---|
| `cu_decide` `cu_decide_batch` `cu_rank` `cu_verify` | Choose, rank, or check on one screen; up to 20,000 candidates, zoom-verified when a screenshot has boxes |
| `cu_capture` | Current coordinate driver screenshot and a short-lived capture ID |
| `cu_locate` | Click point from a screenshot and an instruction alone, no candidate boxes needed |
| `cu_choose_action` | Next action and its target, without executing it |
| `cu_run_task` | Observe, decide, act, verify, until done or handed back |
| `cu_record_trace` `cu_trace_purge` `cu_status` | Local traces, local-handling rate, estimated saved tokens |
| `tune_plan` `tune_run` | Plan from free memory. Run benchmark tuning by default or fit verified desktop clicks with `local: true` |
| `tune_status` `tune_apply` `tune_rollback` `wsp_inspect` `bench_eval` | Edit, serve, score, and roll back checkpoints |

- **Hands back instead of guessing**: below the gate calibrated for the procedure and checkpoint in use (see [Limits](#limits)), on errors, when the screen does not change, and before anything irreversible or sensitive (delete, pay, send, passwords).
- **Rejects bad input with a reason**: boxes that are `NaN`, infinite, inverted, of zero area or outside 0–1000, and screenshots smaller than 8×8, wider or taller than 65,535 pixels, or over 128 M pixels.
- **Local only**: stdio, no network. Writes stay in `~/.sicu` (`--state-dir`). Traces are masked, expire after 30 days, and never come from password or payment screens.
- **Bring your own screen driver**: `--driver-cmd` starts a program that answers `{"op":"observe"}` and `{"op":"act",...}` over JSON lines. [`sicu-sim-driver`](crates/sicu-mcp/src/driver.rs) is the simulated screen. `sicu-desktop-driver` is the real one: macOS Accessibility, Windows UI Automation, Linux AT-SPI. See the coordinate support table below for native input.

Live decisions through `cu_decide`, `cu_decide_batch`, and `cu_choose_action` take a current screenshot with the instruction and ordered candidates. Supply `image_path` or `image_base64` from the same view as the candidate boxes. Element names accompany the image. Zoom verification uses a crop of that image. Without a screenshot the server returns `act: false` with `reason: "image_unavailable"`. An invalid screenshot returns a decoding or size error. Use `diagnostic: true` for offline scoring with the legacy decision tools. `cu_rank`, `cu_verify`, benchmark commands, and explicitly simulated tasks keep their existing inputs.

The released checkpoint scores candidates in their input order. The server reports a zero-based selected index and scores. Boxes use `[x1,y1,x2,y2]` in thousandths of the captured view, with the origin at its upper left. Boxed choices from `cu_decide` and `cu_choose_action` include the box center as `point`. `cu_locate` proposes boxes within image crops, maps the selected box and its center back to the original image, and rounds both to whole thousandths. `cu_run_task` can operate the selected driver handle or a verified coordinate.

### Run a coordinate task

On macOS, bring the target window to the foreground and give the process Accessibility and Screen Recording permission. Start the server with a driver configured for that app.

```sh
sicu mcp_serve --model-dir /path/to/checkpoint \
  --driver-cmd '["sicu-desktop-driver","--app","My Test App","--allow-coordinate-input"]'
```

Call `cu_capture {}` and use its `image_base64` with `cu_locate` or another detector. Send the capture ID with the detector's `target` box, point, or both. A box alone uses its center. Preserve `act: false` when the detector withholds the action. The server checks the target on the current image and applies its confidence and risk gates before dispatching. The capture ID expires after 30 seconds and is consumed when an input is dispatched. A new capture replaces the old one.

These are example `cu_run_task` arguments for different captures.

```json
{"goal":"Enter a title","steps":[{"instruction":"Title field","capture_id":"CAPTURE_ID","target":{"bbox":[120,180,720,245]},"action":{"type":"type","text":"Draft title"},"expect":"Draft title"}]}
```

```json
{"goal":"Scroll the results","steps":[{"instruction":"Results panel","capture_id":"CAPTURE_ID","target":{"point":[710,600]},"action":{"type":"scroll","direction":"down","amount":0.5},"expect":"Page two"}]}
```

```json
{"goal":"Move a card","steps":[{"instruction":"Draft card","capture_id":"CAPTURE_ID","target":{"point":[210,420]},"action":{"type":"drag","to":{"instruction":"Review column","target":{"point":[750,420]}}},"expect":"Ready for review"}]}
```

Other action types are `click`, `double_click`, `right_click` and `press_key` (for example, `{"type":"press_key","key":"cmd+a"}`). Scroll directions are `up`, `down`, `left` and `right`, with `amount` in pages (0.01–5). A step with an explicit action can omit both `target` and `capture_id` to let the server locate the target on a fresh frame. For a multi-step coordinate plan, use fresh automatic location on later steps or send those steps in separate calls with new captures. Element-ID plans use the existing step format.

A step reports `execution` and `verification` separately. `expect` matches text newly visible on the reread of the same surface. Without it, a visual or accessibility change counts as an observed change. An input can be executed even if verification fails or times out. A failed focus check can leave a focus click as a partial action. `next_step` advances past executed, partial and uncertain dispatches. On cancellation, a dispatched gesture completes its release and the server skips later input. Coordinate tasks keep input text, screenshots and decisions out of learning and trace storage.

| Driver | Coordinate input | Verification scope |
|---|---|---|
| macOS | Click, double-click, right-click, text, editing keys/chords, scroll and drag on the visible foreground capture. Text and keys require a confirmed, nonsensitive editable field. The key path supports characters, navigation/editing keys, `cmd+a`, `cmd+z` and `cmd+shift+z`. | Isolated AppKit window for native dispatch. |
| Windows | Native coordinate capture and input report `unsupported`. Existing UI Automation observation remains available. | Desktop driver cross-check. |
| Linux | Native coordinate capture and input report `unsupported`. Existing AT-SPI availability diagnosis remains available. | Desktop driver cross-check. |
| Trusted external driver | `observe_coordinates` returns a paired image, surface ID and capture bounds in input units. `act_at` consumes that pair and reports dispatch or refusal. | Public MCP tests use a simulated driver with fixture images and run without downloaded weights. |

### Train from verified desktop clicks

Start the MCP server with the checkpoint, a trusted screen driver, and the independent benchmark data prepared in [Quickstart](#2-run-bench_eval-tune-and-model_publish).

```sh
sicu mcp_serve --model-dir /path/to/checkpoint --driver-cmd /path/to/driver-that-certifies-learning-regions \
  --state-dir /path/to/local-state --data-root data/benchmarks --collect-local-images
```

Give `cu_run_task` explicit steps. Use an `expect` string that appears only after the intended click, for example `{"goal":"Open Settings","steps":[{"instruction":"Open Settings","expect":"Choose a category"}]}`.

Call `tune_run` with these MCP arguments to train manually.

```json
{"local":true,"min_examples":50,"activate":true}
```

Local runs fit layer LoRA from verified clicks and compare the merged candidate with the checkpoint currently selected in the state directory. They use every configured benchmark `val` sample by default, including holdouts, and require the swapped-instruction check. Set `vision:false` for text-only benchmark validation. Local training inputs still include images. A rejected candidate is discarded and the active checkpoint stays in use. With `activate:false` (the manual default), an accepted checkpoint is saved locally for later selection with `tune_rollback {"to":"<checkpoint>"}`. The default `tune_run` call still uses benchmark training.

Add `--local-tune-auto` to the server command to train after 50 new eligible cases and activate an accepted checkpoint, or use `--local-tune-auto 100` to change the threshold. The triggering task waits for training and returns its result under `local_tune`. To run on a schedule, have your MCP client call the same `tune_run` request with the same state directory. Remove the flag to disable automatic runs.

Check `tune_status` for `pending_local_examples`, `last_local_run` (losses, tensor changes and gate results), and `active`. Completed validation consumes the cases even when it rejects the candidate. Too few cases returns `insufficient_examples`. If a selected case expires or is deleted during training, the run returns `records_changed` and discards the candidate. Training and its outputs stay in the local state directory.

To reproduce the loop on a tiny checkpoint and fixture data, run `cargo test -p sicu-mcp --test driver_contract --test mcp_stdio`.

### Native screen box candidates

`screen-bbox-v1` is a separate Rust/Candle screenshot detector with its own trainable checkpoint. Use `sicu screen_bbox predict` for candidate coordinates and scores or `sicu screen_bbox locate` to choose a click with the 2B model. The released YOLOX-S weights are on [Hugging Face](https://huggingface.co/preconquer/screen-bbox-v1) and its card is mirrored in [reports/yolox-release](reports/yolox-release/README.md). The earlier anchor checkpoint stays in [artifacts/screen-bbox-v1](artifacts/screen-bbox-v1/README.md) for tests. Measured results, alone and with computer-use-2b-v1, are in [Integrated evaluation](#integrated-evaluation-screen-bbox-v1--computer-use-2b-v1).

For GPU selection, training batches, UI augmentation and checkpoint resume, see the [detector training guide](docs/bbox-training.md).

### Measured through MCP ([`reports/mcp-v3-report.json`](reports/mcp-v3-report.json))

The decision code behind `cu_decide`, `cu_rank`, `cu_choose_action` and `cu_run_task` (not the benchmark harness), the published `computer-use-2b-v1` weights, Apple M5 Max, Metal. Choice between each sample's candidate boxes on 7 benchmarks; gate thresholds chosen on `val` only, then measured once on the confirm split (1,050 samples).

| Confirm split | Before: single pass | Now: shortlist verification |
|---|---:|---:|
| Accuracy (macro, 7 benchmarks) | 70.5% | **87.7%** |
| Forward passes / latency | 1.00 / 0.52 s | 2.76 / 0.99 s |
| Gate thresholds (top-1 / margin) | 0.70 / 0.15 | 0.69 / 0.62 |
| Decisions the gate lets the server act on | 63.4% | 63.3% |
| Precision of those decisions | 88.0% | **94.3%** |

- The verified gate reached 95.0% precision on `val` (67.4% coverage) and **94.3% on confirm** (95% Wilson 92.3–95.8%): just below the 95% target. The weights published before 2026-12-18 (d3.1-nano + v2 pointer) acted on more decisions with lower precision: 76.3% coverage on `val`, 76.7% coverage and 92.3% precision on confirm.
- The verifier is one function (`sicu_engine::verify`) that the harness and the server both call; a test asserts bit-identical probabilities between `cu_decide` and the harness on the same sample.
- **`cu_locate`** on ScreenSpot-v2 (official point-in-box metric, 200 val-side samples: 64 `val` + 136 never-used mobile; measured with the weights published before 2026-12-18 and not repeated): **45.5%** (95% Wilson 38.8–52.4%), 6.9 passes, 1.95 s on average. Its confidence never cleared the conservative gate, so every point went back to the caller. Peak memory of all runs: 4,320 MB, one model resident.
- [ScreenSpot-v2 proposal experiment](reports/locate/README.md) measures candidate coverage and final clicks separately with the published v1. Set `proposal_strategy` to `screen` (local English Tesseract and overlapping crops) or `icons` (local OmniParser) in `cu_locate` for diagnostic points. The default remains `tile` with a 48-candidate limit. Experimental settings always return `act=false`.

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
./target/release/sicu perf_bench --model-dir /path/to/d3.1-nano --device metal --check
```

### Platforms

| Platform | Device | Matrix products |
|---|---|---|
| Apple M5 family, macOS 26+ | Metal | **Neural Accelerators** (`MetalPerformancePrimitives` `matmul2d`, BF16 in, F32 accumulation) where measured faster; candle elsewhere |
| Apple M1–M4, or macOS before 26 | Metal | candle's Metal kernels |
| Intel Mac | CPU | candle CPU |
| Windows, Linux | CPU (CUDA written, not yet run) | candle |

The accelerator path turns itself on when the GPU is in family Apple10, supports Metal 4 and compiles and passes a small self-test product; the log says `metal: neural accelerators on (Apple M5 Max)` or why not (`gpu family < apple10`, `no metal 4`). `SICU_NEURAL_ACCEL=off` switches it off. `sicu tune` prints the path, and `cu_status` reports it under `model.accelerator`.

### M5 Neural Accelerators

`neural_accel_bench` on an Apple M5 Max (36 GB, macOS 26.7.3) shared with other jobs (load 19–35 on 18 cores, so absolute times are high), accelerator path against `SICU_NEURAL_ACCEL=off` ([report](reports/m5-neural-accel-bench.json)). Training and decisions alternate off/on child processes over 4 rounds; medians of all rounds. An earlier run at load 9–13 gave 1.24x for the train step and 1.55x for one pass.

| d3.1-nano | Standard Metal | Neural Accelerators | |
|---|---:|---:|---:|
| MLP down projection, 1024 tokens (BF16) | 10.5 TFLOPS | 30.7 TFLOPS | **2.92x** |
| MLP input gradient `dY W` (BF16) | 10.2 TFLOPS | 31.9 TFLOPS | **3.12x** |
| Gated DeltaNet scan backward, one layer | 81.0 ms | 55.1 ms | **1.47x** |
| Gated DeltaNet scan forward with gradients, one layer | 14.1 ms | 23.6 ms | 0.60x |
| Multi-layer LoRA train step, 569 tokens | 3,098 ms | 2,581 ms | **1.20x** |
| Decision on a new screen, one pass | 475 ms | 302 ms | **1.57x** |
| Decision on a new screen, shortlist verification | 1,060 ms | 690 ms | **1.54x** |
| Peak memory, train step | 5,823 MB | 6,091 MB | +5% |

Each kind of product takes the faster side, from the same report (`matmul.per_op_table`, set in `prefers_accel`): text projections (2.29x), full attention (1.46x) and vision projections (2.06x) run on the accelerators; the F32 products (LoRA 0.88x, the Gated DeltaNet chunk products 0.84x, the LoRA merge 0.76x) are not faster there and stay on the existing path. Muon's batched 16×16 products were slower there too in one short run (0.036 ms on the accelerators, 0.024 ms on the standard path) and stay off them. Training also switches the Gated DeltaNet scan to a chunked matrix form whose backward pass is faster; forward-only passes keep the sequential kernel, which is faster there.

```bash
./target/release/sicu neural_accel_bench --model-dir /path/to/d3.1-nano   # writes reports/m5-neural-accel-bench.json
```

---

## Limits

- **The released LoRA checkpoint failed the `val` holdout and swapped-instruction checks.** The [LoRA release results](#multi-layer-lora-release) record those measurements alongside the confirm gains. Lower merge scales still failed the shortcut check. The 90-step run passed both `val` checks and has no confirm result.
- **The vision encoder is never trained.** Layer LoRA adapts the 24 text layers; the tail modes train the last layer's MLP, the final norm and the readout.
- **Fine-tuned weights are rounded to `BF16`** when written. The gate scores the written checkpoint, so the rounding is part of what it judges.
- **BF16 decisions differ slightly between paths.** The accelerator and candle sum in different orders, so on d3.1-nano option probabilities differed by up to 0.016 in one pass and 0.34 with shortlist verification, where the two paths can verify different candidates. Both paths picked the same option in all 16 benchmark decisions of each kind. The standard path is itself 0.002 to 0.03 from an F32 reference in one pass. Tests require the same choice and no loss of accuracy against F32, not identical numbers.
- **Training is slow on a laptop**: about 2.5 s per example on an M5 Max with Metal (one epoch of 5,826 examples took 4 h), and many times that on the CPU. CUDA kernels are written but have not been compiled or run.
- **Pointer-readout models (`VLX-Decide`) are WSP only.** The fine-tune path refuses them.
- **Memory estimates are estimates.** Layer LoRA landed within ±8.2% of the measured peak in the runs above. Screenshots matter: a 1280×58,079 page costs about 0.86 GiB to decode and mark. The in-run budget check and the OOM step-down cover what the estimate misses.
- **Gate thresholds hold for one procedure on one checkpoint.** The bundled calibration covers the published `computer-use-2b-v1` weights and, as a record, d3.1-nano with the v2 pointer (the weights published before 2026-12-18); plain d3.1-nano uses the conservative gate. A test (`published_checkpoint_is_calibrated`) fails when the published weights change without a new calibration. Thresholds are stored with the procedure string and the checkpoint fingerprint in [`recipes/gate-calibration.json`](recipes/gate-calibration.json), chosen on `val` only. After `tune_apply`, `tune_rollback`, another `--model-dir`, rotations or other verify settings, the server falls back to top-1 ≥ 0.90 and margin ≥ 0.30 and `cu_status` shows a warning until the gate is recalibrated (`sicu mcp_measure --split val`, then [`scripts/build_mcp_v3_report.py`](scripts/build_mcp_v3_report.py)).
- **Verification costs passes.** A verified decision takes several forward passes instead of one (averages in [`reports/mcp-v3-report.json`](reports/mcp-v3-report.json)). With more candidates than the model has answer codes, only the final round between group winners is verified. `verify: "off"` restores the single pass.
- **`cu_locate` is weak and has no calibrated gate**: 45.5% point-in-box on ScreenSpot-v2, and its confidence is gated with the conservative thresholds, so in the measured run every point went back to the caller. A wrong first tile cannot be recovered. Its proposals come from image edges, so elements without visible edges (flat text on flat background at low contrast) can be missed.
- **Scores are 8-way multiple choice**, not the official metric of each benchmark. Do not compare them with leaderboards.
- **64 samples per benchmark** give a 95% interval of about ±12 points for one score. New reports carry Wilson intervals and an exact McNemar test; the v1 report has neither.
- **The replaced v1 weights' history scores include the two-stage zoom**, which the baselines ran without. They are not from the edited weights alone, and cost 5x the latency.
- **GUI-360° has no screenshots** in this dataset. Its history scores come from text alone; new runs leave it out of vision scores.
- **CPU and Metal differ with a screenshot**: probabilities by up to about 0.04 (`F32` vs `BF16`).
- **The word lists behind "irreversible" cannot be complete.** They cover common English, Korean, Japanese, Chinese, and a few words of other languages. Mark dangerous elements `sensitive` in your driver.
- **Trace masking finds what has a form** (mail, phone, card, key, password), not names or street addresses.

---

## Desktop

For live tasks, the driver returns candidates and their paired image in one response to `{"op":"observe","image":true}`. It can provide `image_base64` or an observation-bound `image_path`. The task reobserves before acting and hands back with `screen_changed` if the surface, candidate list, or pixels have changed. The macOS driver uses ScreenCaptureKit on macOS 14 or later and needs Screen Recording permission. Drivers that cannot supply a paired image return control to the caller. Text-first latency figures below come from the offline desktop measurement. `scripts/check_desktop_report.py` recomputes the historical results from `reports/desktop-v1/`.

<!-- desktop-v1-numbers -->
```json
{
  "text_first_median_ms": 246.364,
  "text_first_met": false,
  "text_first_n": 254,
  "text_first_accuracy_pct": 92.28,
  "text_first_act_pct": 8.54,
  "absent_false_click_pct": 0.67,
  "absent_met": true,
  "absent_n": 448,
  "present_accuracy_pct": 88.17,
  "present_act_pct": 3.79,
  "risk_miss_pct": 8.71,
  "risk_false_alarm_pct": 41.86,
  "risk_miss_met": true,
  "risk_false_alarm_met": false,
  "risk_languages": 33,
  "risk_risky_n": 528,
  "risk_safe_n": 528,
  "driver_faults": 0
}
```

Image collection starts only with `--collect-local-images`. A trusted driver must certify which regions of the pre-action image contain no sensitive pixels by returning `learning_regions` in box coordinates. An empty or absent list means the image is ineligible. The built-in desktop driver leaves this list empty because it cannot classify arbitrary window pixels. The server blanks uncertified pixels and limits the retained PNG to 320 pixels on its longest side. At least some pixels of the selected box must survive. It stores the redacted image inline in `traces.jsonl` with the masked instruction and state, ordered candidate labels and boxes, zero-based verified click index, and external driver provenance. A step qualifies when the click makes its `expect` appear for the first time. Older text-only traces remain readable for telemetry and are excluded from visual training.

Traces expire after 30 days. `cu_trace_purge {}` removes expired traces and their images. `cu_trace_purge {"all":true}` removes the full trace log and processed-case digests. Simulation replay memory and trained checkpoints have separate files. Use `tune_rollback {"to":"base"}` to stop serving learned weights before removing their checkpoint directories.

Windows and Linux drivers compile and answer `diagnose`. A live window there is not pressed: an action that could take the focus is refused until that path is confirmed on a runner. macOS presses accessibility actions and gives the focus back if the app comes forward.

Recalibrate the text gate, the evidence limit and the risk limit after a checkpoint change with one command. It reads `val` and the development risk list only:

```bash
python3 scripts/recalibrate_desktop.py --model-dir /path/to/checkpoint
python3 scripts/build_desktop_v1_report.py
```

## Roadmap (Phase 2)

- **Windows and Linux live windows**: the drivers compile and answer `diagnose`. A live window is not pressed until that path is confirmed on a runner.
- **Instruction-faithful LoRA**: the swapped-instruction penalty is in the trainer. A checkpoint replaces v1 only after the `val` gate, the shortcut check, and a confirm gain on Shortlist.

---

## Credits & License

- **Hybrid Tuning Engine**: Original Rust-native memory planner, `candle` fine-tuning path, and WSP engine (`wsp-edit-ir/1`, failure-activation probing, copy-on-write layer-streaming `safetensors` edits, holdout-gated rollback) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, built on `Qwen/Qwen3.5-2B`)
- **Published Model**: [`preconquer/computer-use-2b-v1`](https://huggingface.co/preconquer/computer-use-2b-v1) (Apache 2.0)
- **License**: [Apache 2.0](LICENSE)

<!-- wcd95:begin -->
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
<!-- wcd95:end -->
