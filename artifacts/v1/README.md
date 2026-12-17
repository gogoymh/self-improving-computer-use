---
license: apache-2.0
base_model: vllm-sr/d3.1-nano
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - computer-use
  - decision-model
  - weight-space-programming
  - system-one
  - multimodal
  - preconquer
---

<div align="center">

<img src="assets/banner.svg" alt="Self-Improving Computer Use: a cursor made of weight tiles misses a target, rewrites a few of its own tiles, and hits it on the third try" width="100%" />

<h1>Self-Improving Computer Use</h1>

**Weight-Space Programming for Computer-Use Decision Models**

**`preconquer/computer-use-2b-v1`** — System-1 UI action-selection model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).

</div>

> [!WARNING]
> **🚧 Work in progress: benchmark results are under re-evaluation.**
> - **Not a like-for-like comparison.** The scores below for `computer-use-2b-v1` use an extra zoom-verification step (up to 9 model passes per decision). Both baselines use a single pass. The `+11.52` point margin therefore mixes the inference procedure with the weight edit. Measured like-for-like on the v2 confirm split, v1's weights alone change one-pass accuracy by -0.10 pp (5 lost / 4 won, exact McNemar p = 1.0000).
> - **Latency.** The same extra passes are why average latency is 7.56 s, against about 1.5 s for the baselines.
> - **Benchmark limits.** Scores measure multiple-choice candidate selection, not each benchmark's official metric. The GUI-360° samples contain no screenshots, and some wrong options can be ruled out by box size alone.
>
> A revised model and a like-for-like evaluation are in progress. Please do not cite these numbers as final.

- **License**: [Apache 2.0](LICENSE)
- **GitHub**: [gogoymh/self-improving-computer-use](https://github.com/gogoymh/self-improving-computer-use)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)
- **Tuning Method**: Original Rust-native Weight-Space Programming (`Self-Improving Computer Use`, CLI `wsp-cu-dm`) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/) using declarative Weight-Edit IR (`wsp-edit-ir/1`), failure-activation probing, copy-on-write layer-streaming `safetensors` edits, and holdout-gated rollback
- **Compatibility**: 100% `safetensors` schema parity (617 backbone tensors + `[255, 2048]` `F32` readout tensor, zero `NaN`/`Inf`) with both Python `transformers` (`trust_remote_code=True`) and native Rust `candle`

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust Weight-Space Programming engine (`Self-Improving Computer Use`, CLI `wsp-cu-dm`):
- **`model.safetensors`**: WSP edits applied via copy-on-write streaming to `language_model.norm.weight` (`vector_affine`) (617 tensors, 100% schema & dtype parity).
- **`decision_config.json`**: Temperature calibration (`temperature = 0.85`).
- **`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved untouched with 100% schema and runtime compatibility.

## Measured Benchmark Comparison

> [!WARNING]
> **Under re-evaluation.** `computer-use-2b-v1` was run with zoom verification, the baselines with a single pass. See the notice at the top of this page.

All scores below are actual measured outputs from native Rust `candle` execution on the deterministic, leak-free `test` split (`reports/split-manifest.json`; WSP tuning uses `train` only, acceptance/rollback uses `val` only, and `test` is evaluated once) (`hardware = macos (arm64)`, `device = metal`, `seed = 42`, `preprocessing = som=true,vision=true,profile=FastCpu,grounding=zoom_verify,zoom_w=0.75`). No scores are estimated or fabricated.

- **Mixed-procedure margin vs. best single-pass baseline**: `+11.52` percentage points (`+20.8%` relative). This gap mixes zoom verification (up to 9 passes) with the weight edit. It is not the effect of the weights alone. Like-for-like numbers are in the v2 report.

- Significance was not tested for this report: it has no per-sample outcomes.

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
> - Every task is a multiple choice between at most 8 candidates, not the official metric of each benchmark, so the scores do not compare with published leaderboards. GUI-360° is evaluated without screenshots. With 64 samples a single score has a 95% interval of about ±12 points.
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are recorded in [`reports/wsp-v1-report.json`](https://github.com/gogoymh/self-improving-computer-use/blob/main/reports/wsp-v1-report.json).

### Train / Val / Test Split Summary (`seed = 42`)

| Split | Purpose | Samples | d3.1-nano | computer-use-2b-v1 |
|---|---|---:|---:|---:|
| **train** | WSP hypothesis search & activation probing | 512 | 50.0% | — |
| **val** | Edit acceptance / rollback selection gate | 512 | 44.3% | 69.3% |
| **test** | Final single-shot untouched evaluation | 512 | 45.1% | 66.8% |

### WSP v1 Iteration Summary

| Iter | Hypothesis | Val Overall Acc | Val Mean GT Prob | Val Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Train-only sparse backbone final RMSNorm channel scalpel (top_k=512, lambda=40.0, clip=0.15) + temperature (0.85) + 2-stage ZoomVerify grounding (zoom_w=0.75) | 44.34% -> 69.34% | 0.3299 -> 0.5357 | 42.71% -> 79.17% | Pass / Clean | **adopted** |

## Quickstart

### Python (`transformers`)

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("preconquer/computer-use-2b-v1", trust_remote_code=True)
```

### Rust (`candle` / `wsp-cu-dm`)

```rust
use wsp_core::prompt::DecisionQuestion;
use wsp_engine::{DecisionEngine, EngineOptions};

let engine = DecisionEngine::load("path/to/computer-use-2b-v1", EngineOptions::default())?;
let question = DecisionQuestion {
    state: "Browser window showing a login dialog.".into(),
    instructions: "Which UI element should be clicked to submit the login form?".into(),
    options: vec![
        ("sign_in".into(), "Sign In button [150, 330, 350, 380]".into()),
        ("cancel".into(), "Cancel link [400, 330, 480, 380]".into()),
    ],
};
let decision = engine.decide(&question, None, false)?;
println!("selected={} probs={:?}", decision.best_key, decision.probabilities);
```

Or via the `wsp-cu-dm` CLI (Apple Silicon Metal, CUDA, or CPU-only):

```bash
cargo build --release --features metal
./target/release/wsp-cu-dm parity_check --model-dir path/to/computer-use-2b-v1 --device auto
```

## License

- **License**: [Apache 2.0](LICENSE)
