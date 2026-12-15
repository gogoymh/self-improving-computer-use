---
license: apache-2.0
base_model:
  - vllm-sr/d3.1-nano
  - Qwen/Qwen3.5-2B
tags:
  - computer-use
  - decision-model
  - weight-space-programming
  - rust
  - candle
  - safetensors
library_name: transformers
---

# wsp-cu-dm/d3.1-nano-wsp-v1

Weight-Space Programmed (WSP) Computer-Use Decision Model derived from `vllm-sr/d3.1-nano` (Apache 2.0).

## Modification Notice

This derivative model modifies weights of `vllm-sr/d3.1-nano` using the Rust WSP engine (`wsp-cu-dm`) while preserving 100% `safetensors` schema compatibility for both Python `transformers` (`AutoModel.from_pretrained(..., trust_remote_code=True)`) and pure Rust `candle` inference.

## Benchmark Comparison

| Benchmark | Role | VLX-Decide-1.0-2B | d3.1-nano (baseline) | d3.1-nano-wsp-v1 |
|---|---|---:|---:|---:|
| ScreenSpot-v2 | Exploration | 87.50% | 81.25% | 81.25% |
| ScreenSpot-Pro | Exploration | 68.75% | 68.75% | 68.75% |
| OSWorld-G | Exploration | 100.00% | 93.75% | 93.75% |
| Multimodal-Mind2Web | Exploration | 61.54% | 53.85% | 53.85% |
| GUI-360° | Exploration | 50.00% | 31.25% | 31.25% |
| UI-Vision | HoldoutGeneralization | 75.00% | 37.50% | 37.50% |
| VenusBench-GD | HoldoutGeneralization | 100.00% | 75.00% | 75.00% |
| OmniAct | HoldoutGeneralization | 81.25% | 56.25% | 56.25% |
| OSWorld-Verified | FinalReleaseE2E | env-required | env-required | env-required |
| VisualWebArena | FinalReleaseE2E | env-required | env-required | env-required |

## Usage

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("wsp-cu-dm/d3.1-nano-wsp-v1", trust_remote_code=True)
```
