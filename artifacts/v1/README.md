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

<img src="assets/banner.gif" alt="Weight-Space Programming for Computer-Use Decision Models" width="100%" />

# Weight-Space Programming for Computer-Use Decision Models

**`preconquer/computer-use-2b-v1`** — Weight-Space Programmed (WSP) System-1 Computer-Use Decision Model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).

</div>

- **License**: [Apache 2.0](LICENSE)
- **GitHub**: [gogoymh/wsp-cu-dm](https://github.com/gogoymh/wsp-cu-dm)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)
- **Tuning Method**: Original Rust-native Weight-Space Programming (`wsp-cu-dm`) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/) using declarative Weight-Edit IR (`wsp-edit-ir/1`), failure-activation probing, copy-on-write layer-streaming `safetensors` edits, and holdout-gated rollback
- **Compatibility**: 100% `safetensors` schema parity (617 backbone tensors + `[255, 2048]` `F32` readout tensor, zero `NaN`/`Inf`) with both Python `transformers` (`trust_remote_code=True`) and native Rust `candle`

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust Weight-Space Programming engine (`wsp-cu-dm`):
- **`model.safetensors`**: WSP edits applied via copy-on-write streaming to `language_model.norm.weight` (`vector_affine`) (617 tensors, 100% schema & dtype parity).
- **`decision_config.json`**: Temperature calibration (`temperature = 0.85`).
- **`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved untouched with 100% schema and runtime compatibility.

## Measured Benchmark Comparison

All scores below are actual measured outputs from single-forward-pass native Rust `candle` execution (`hardware = macos (aarch64)`, `device = metal`, `seed = 42`, `preprocessing = som=true,vision=true,profile=FastCpu`). No scores are estimated or fabricated.

| Benchmark | VLX-Decide-2B | d3.1-nano | **computer-use-2b-v1** | GT Prob |
|---|---:|---:|---:|---:|
| **ScreenSpot-v2** (`64`) | 87.5% | 75.0% | **76.6%** | `0.55 -> 0.59` |
| **ScreenSpot-Pro** (`64`) | 59.4% | 48.4% | **48.4%** | `0.25 -> 0.28` |
| **OSWorld-G** (`64`) | 87.5% | 75.0% | **75.0%** | `0.51 -> 0.55` |
| **Mind2Web** (`64`) | 78.1% | 71.9% | **71.9%** | `0.54 -> 0.58` |
| **GUI-360°** (`64`) | 40.6% | 18.8% | **20.3%** | `0.16 -> 0.16` |
| **UI-Vision**\* (`64`) | 48.4% | 45.3% | **42.2%** | `0.27 -> 0.29` |
| **VenusBench-GD**\* (`64`) | 78.1% | 59.4% | **62.5%** | `0.39 -> 0.42` |
| **OmniAct**\* (`64`) | 60.9% | 48.4% | **51.6%** | `0.31 -> 0.33` |
| **Exploration Avg (5)** | 70.6% | 57.8% | **58.4%** | `0.40 -> 0.43` |
| **Holdout Avg (3)**\* | 62.5% | 51.0% | **52.1%** | `0.32 -> 0.35` |
| **Overall Avg (8)** | 67.6% | 55.3% | **56.1%** | `0.37 -> 0.40` |
| **Peak RSS** | 8.40 GB | 8.39 GB | **8.32 GB** | — |
| **Avg Latency** | 1.51 s | 1.47 s | **1.47 s** | — |

> **Notes**:
> - `*` = **Holdout generalization** benchmarks (excluded from WSP exploration tuning). Numbers in parentheses are evaluated sample counts (`n = 512` total, `seed = 42`); `GT Prob` is mean ground-truth probability from `vllm-sr/d3.1-nano` to `preconquer/computer-use-2b-v1`.
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are recorded in [`reports/wsp-v1-report.json`](https://github.com/gogoymh/wsp-cu-dm/blob/main/reports/wsp-v1-report.json).

### WSP v1 Iteration Summary

| Iter | Hypothesis | Exploration Acc | Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Geometric readout debiasing (RowNormalize 0..8, center=0.5, norm=1.0) + temperature (0.85) | 57.81% -> 57.50% | 0.4010 -> 0.4295 | 51.04% -> 51.04% | Pass / Clean | **rolled_back** |
| 2 | Backbone final RMSNorm channel scalpel (L2 lam=25) + readout RowNormalize (0..8, c=0.5) + temp (0.85) | 57.81% -> 57.19% | 0.4010 -> 0.4301 | 51.04% -> 51.04% | Pass / Clean | **rolled_back** |
| 3 | Vision merger (1.15x) + L23 full-attn o_proj (1.12x) + final RMSNorm scalpel + readout RowNormalize | 57.81% -> 57.50% | 0.4010 -> 0.4335 | 51.04% -> 51.04% | Pass / Clean | **rolled_back** |
| 4 | Exploration-5 5-fold-CV sparse backbone final RMSNorm channel scalpel (top_k=512, alpha=35.0, clip=0.15) + temperature (0.85) | 57.81% -> 58.44% | 0.4010 -> 0.4336 | 51.04% -> 52.08% | Pass / Clean | **adopted** |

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
