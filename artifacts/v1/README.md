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

- **License**: Apache 2.0 ([`LICENSE`](LICENSE), upstream attributions preserved in [`NOTICE`](NOTICE))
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

| Benchmark | Role | Dataset Repo (`split`) | Samples (`n`) | `omlab/VLX-Decide-1.0-2B` (baseline) | `vllm-sr/d3.1-nano` (baseline) | `preconquer/computer-use-2b-v1` (WSP v1) | GT Prob (base -> v1) |
|---|---|---|---:|---:|---:|---:|---:|
| **ScreenSpot-v2** | Exploration | `OS-Copilot/ScreenSpot-v2` (`desktop_v2`) | 16 | 87.50% (14/16) | 81.25% (13/16) | 81.25% (13/16) | 0.5957 -> **0.6496** |
| **ScreenSpot-Pro** | Exploration | `TIGER-Lab/ScreenSpot-Pro` (`test`) | 16 | 68.75% (11/16) | 68.75% (11/16) | 68.75% (11/16) | 0.3677 -> **0.4030** |
| **OSWorld-G** | Exploration | `MMInstruction/OSWorld-G` (`test`) | 16 | 100.00% (16/16) | 93.75% (15/16) | 93.75% (15/16) | 0.6000 -> **0.6474** |
| **Multimodal-Mind2Web** | Exploration | `osunlp/Multimodal-Mind2Web` (`test_task`) | 13 | 61.54% (8/13) | 53.85% (7/13) | 53.85% (7/13) | 0.4289 -> **0.4565** |
| **GUI-360°** | Exploration | `vyokky/GUI-360` (`test`) | 16 | 50.00% (8/16) | 31.25% (5/16) | 31.25% (5/16) | 0.1817 -> **0.1962** |
| **UI-Vision** | Holdout | `ServiceNow/ui-vision` (`element_grounding_basic`) | 16 | 75.00% (12/16) | 37.50% (6/16) | 37.50% (6/16) | 0.2867 -> **0.3043** |
| **VenusBench-GD** | Holdout | `inclusionAI/VenusBench-GD` (`element_grounding_desktop`) | 16 | 100.00% (16/16) | 75.00% (12/16) | 75.00% (12/16) | 0.4333 -> **0.4758** |
| **OmniAct** | Holdout | `Writer/omniact` (`test`) | 16 | 81.25% (13/16) | 56.25% (9/16) | 56.25% (9/16) | 0.3944 -> **0.4327** |
| **OSWorld-Verified** | E2E Release | `xlangai/OSWorld` (`verified`) | 0 | `env-required`* | `env-required`* | `env-required`* | — |
| **VisualWebArena** | E2E Release | `VisualWebArena` (`test`) | 0 | `env-required`* | `env-required`* | `env-required`* | — |
| **Exploration Avg (5)** | — | `seed=42` | 77 | 73.56% | 65.77% | 65.77% | 0.4348 -> **0.4705** |
| **Holdout Avg (3)** | — | `seed=42` | 48 | 85.42% | 56.25% | 56.25% | 0.3715 -> **0.4043** |
| **Overall Evaluated Avg (8)** | — | `seed=42` | 125 | 78.00% | 62.20% | 62.20% | 0.4111 -> **0.4457** |
| **Peak RSS (MB)** | — | `rusage` / `mach` | — | 8607.25 MB | 8597.03 MB | 8625.09 MB | — |
| **Avg Latency (ms/sample)** | — | `metal` | — | 1404.36 ms | 1430.70 ms | 1497.76 ms | — |

*\*`OSWorld-Verified` and `VisualWebArena` require live VM/Docker web-app clusters not running locally; the harness records `status: "env_required"` rather than fabricating scores.*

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

## License & Attributions

Distributed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
Upstream attributions for `Qwen/Qwen3.5-2B`, `vllm-sr/d3.1-nano`, `vllm-sr/d3-turbo`, `vllm-sr/d3-ultra`, and Base Labs / Baseten (MIT) are preserved in [`NOTICE`](NOTICE).
