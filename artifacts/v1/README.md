---
license: apache-2.0
base_model: vllm-sr/d3.1-nano
library_name: transformers
tags:
  - computer-use
  - decision-model
  - weight-space-programming
  - system-one
  - multimodal
  - preconquer
---

# preconquer/computer-use-2b-v1

Weight-Space Programmed (WSP) **System-1 Computer-Use Decision Model** derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).

- **License**: [Apache 2.0](LICENSE)
- **GitHub**: [gogoymh/wsp-cu-dm](https://github.com/gogoymh/wsp-cu-dm)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)
- **Tuning Method**: Pure-Rust Weight-Space Programming (`wsp-cu-dm`) with declarative Weight-Edit IR (`wsp-edit-ir/1`), copy-on-write layer streaming, and automatic holdout rollback
- **Compatibility**: 100% `safetensors` schema parity (617 backbone tensors + `[255, 2048]` `F32` readout tensor, zero `NaN`/`Inf`) with both Python `transformers` (`trust_remote_code=True`) and native Rust `candle`

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust Weight-Space Programming engine (`wsp-cu-dm`):
- **`model.safetensors`**: WSP edits applied via copy-on-write streaming to `language_model.norm.weight` (`vector_affine`) (617 tensors, 100% schema & dtype parity).
- **`readout.safetensors`** (`weight`, shape `[255, 2048]`, `F32`): WSP edits `row_normalize` (`wsp-v1-recipe.json`).
- **`decision_config.json`**: Temperature calibration (`temperature = 0.85`).
- **`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved untouched with 100% schema and runtime compatibility.

## Measured Benchmark Comparison

All scores below are actual measured outputs from single-forward-pass native Rust `candle` execution (`hardware = macos (aarch64)`, `device = metal`, `seed = 42`, `preprocessing = som=true,vision=true,profile=FastCpu`). No scores are estimated or fabricated.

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
> - `*` = **Holdout generalization** benchmarks (excluded from WSP exploration tuning). Numbers in parentheses are evaluated sample counts (`n = 125` total, `seed = 42`); `GT Prob` is mean ground-truth probability from `vllm-sr/d3.1-nano` to `preconquer/computer-use-2b-v1`.
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - **E2E Release (`env-required`)**: `OSWorld-Verified` (`xlangai/OSWorld` / `verified`, 369 tasks) and `VisualWebArena` (`VisualWebArena` / `test`, 910 tasks) require live VM/Docker web-app clusters not running locally; the harness records `status: "env_required"` rather than fabricating scores.
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are recorded in [`reports/wsp-v1-report.json`](https://github.com/gogoymh/wsp-cu-dm/blob/main/reports/wsp-v1-report.json).

### WSP v1 Iteration Summary

| Iter | Hypothesis | Exploration Acc | Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Geometric readout debiasing (RowNormalize 0..8, center=0.5, norm=1.0) + temperature (0.85) | 65.77% -> 67.02% | 0.4348 -> 0.4673 | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 2 | Backbone final RMSNorm channel scalpel (L2 lam=25) + readout RowNormalize (0..8, c=0.5) + temp (0.85) | 67.02% -> 68.27% | 0.4673 -> 0.4688 | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 3 | Vision merger (1.15x) + L23 full-attn o_proj (1.12x) + final RMSNorm scalpel + readout RowNormalize | 68.27% -> 65.77% | 0.4688 -> 0.4748 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 4 | Vision merger (1.10x) + L23 attn (1.10x) / MLP (0.92x) + RMSNorm scalpel + rank-8 SVD readout | 68.27% -> 64.81% | 0.4688 -> 0.4935 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 5 | Readout RowNormalize (0..16, norm=1.0) + L2 diagonal ColumnScale (lam=25) + temp (0.85) | 68.27% -> 67.31% | 0.4688 -> 0.4682 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 6 | Vision merger (1.25x) + L19/L23 full-attn o_proj (1.08x) + readout RowNormalize (0..16) | 68.27% -> 66.06% | 0.4688 -> 0.4766 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |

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
