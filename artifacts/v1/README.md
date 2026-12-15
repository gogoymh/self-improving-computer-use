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
- **`readout.safetensors`** (`weight`, shape `[255, 2048]`, `F32`): Rank-4 contrastive readout alignment (`scale = 0.15`, recipe `wsp-v1-recipe.json`).
- **`decision_config.json`**: Temperature calibration (`temperature = 0.85`).
- **`model.safetensors`, `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved with 100% schema and runtime compatibility.

## Measured Benchmark Comparison

All scores below are actual measured outputs from single-forward-pass native Rust `candle` execution (`hardware = macos (aarch64)`, `device = metal`, `seed = 42`, `preprocessing = som=true,vision=true,profile=FastCpu`). No scores are estimated or fabricated.

| Benchmark | VLX-Decide-2B | d3.1-nano | **computer-use-2b-v1** | GT Prob |
|---|---:|---:|---:|---:|
| **ScreenSpot-v2** (`16`) | 87.5% | 81.3% | **81.3%** | `0.60 -> 0.65` |
| **ScreenSpot-Pro** (`16`) | 68.8% | 68.8% | **68.8%** | `0.37 -> 0.40` |
| **OSWorld-G** (`16`) | 100.0% | 93.8% | **93.8%** | `0.60 -> 0.65` |
| **Mind2Web** (`13`) | 61.5% | 53.8% | **53.8%** | `0.43 -> 0.46` |
| **GUI-360°** (`16`) | 50.0% | 31.3% | **31.3%** | `0.18 -> 0.20` |
| **UI-Vision**\* (`16`) | 75.0% | 37.5% | **37.5%** | `0.29 -> 0.30` |
| **VenusBench-GD**\* (`16`) | 100.0% | 75.0% | **75.0%** | `0.43 -> 0.48` |
| **OmniAct**\* (`16`) | 81.3% | 56.3% | **56.3%** | `0.39 -> 0.43` |
| **Exploration Avg (5)** | 73.6% | 65.8% | **65.8%** | `0.43 -> 0.47` |
| **Holdout Avg (3)**\* | 85.4% | 56.3% | **56.3%** | `0.37 -> 0.40` |
| **Overall Avg (8)** | 78.0% | 62.2% | **62.2%** | `0.41 -> 0.45` |
| **Peak RSS** | 8.61 GB | 8.60 GB | **8.63 GB** | — |
| **Avg Latency** | 1.40 s | 1.43 s | **1.50 s** | — |

> **Notes**:
> - `*` = **Holdout generalization** benchmarks (excluded from WSP exploration tuning). Numbers in parentheses are evaluated sample counts (`n = 125` total, `seed = 42`); `GT Prob` is mean ground-truth probability from `vllm-sr/d3.1-nano` to `preconquer/computer-use-2b-v1`.
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).
> - **E2E Release (`env-required`)**: `OSWorld-Verified` (`xlangai/OSWorld` / `verified`, 369 tasks) and `VisualWebArena` (`VisualWebArena` / `test`, 910 tasks) require live VM/Docker web-app clusters not running locally; the harness records `status: "env_required"` rather than fabricating scores.
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are recorded in [`reports/wsp-v1-report.json`](https://github.com/gogoymh/wsp-cu-dm/blob/main/reports/wsp-v1-report.json).

### WSP v1 Iteration Summary

| Iter | Hypothesis | Exploration Acc | Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |
|---:|---|---:|---:|---:|---|---|
| 1 | Scalpel rank-4 contrastive readout alignment (step=0.15) + temperature calibration (0.85) | 65.77% -> 65.77% | 0.4348 -> 0.4705 | 56.25% -> 56.25% | Pass / Clean | **adopted** |
| 2 | Scalpel rank-4 contrastive readout alignment (step=0.40) + temperature calibration (0.80) | 65.77% -> 63.27% | 0.4705 -> 0.4874 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 3 | Scalpel rank-4 contrastive readout alignment (step=0.80) + temperature calibration (0.75) | 65.77% -> 63.27% | 0.4705 -> 0.5051 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |
| 4 | Scalpel rank-4 contrastive readout alignment (step=0.25) + readout gain 1.05x | 65.77% -> 64.52% | 0.4705 -> 0.4499 | 56.25% -> 56.25% | Pass / Clean | **rolled_back** |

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
