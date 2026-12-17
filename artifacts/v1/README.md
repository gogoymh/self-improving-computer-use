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

**Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models**

**`preconquer/computer-use-2b-v1`** — System-1 UI action-selection model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).

</div>

- **License**: [Apache 2.0](LICENSE)
- **GitHub**: [gogoymh/self-improving-computer-use](https://github.com/gogoymh/self-improving-computer-use)
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)
- **Compatibility**: the 617 backbone tensors and the `[255, 2048]` `F32` readout are byte-identical to the base; the edit is the added `pointer.safetensors`, which both the native Rust runtime (`sicu`) and the bundled Python runtime (`d3_runtime.py`) apply.
- **Revision**: on 2026-12-17 the v1 weights were replaced. A rank-64 option pointer replaced the norm-channel edit, and `model.safetensors` is byte-identical to `vllm-sr/d3.1-nano` again. The earlier weights remain in this repository's commit history.

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):
- **`pointer.safetensors`** (new file: `query.weight` and `key.weight` `[64, 2048]` `F32`, `gate`): a rank-64 bilinear option pointer added to the readout logits (`wsp-v2-recipe.json`). `model.safetensors` and `readout.safetensors` are byte-identical to the base. Both the native Rust runtime (`sicu`) and the bundled Python runtime (`d3_runtime.py`) apply the pointer.
- **`d3_runtime.py`, `d3_compose.py`**: read `pointer.safetensors` and add its option scores to the readout logits, as `sicu` does (`scripts/check_python_pointer_parity.py` compares the two).
- **`model.safetensors`, `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved with 100% schema and runtime compatibility.

## What the weight edit adds

All scores below are measured on the fresh, image-disjoint confirmatory split (`reports/split-manifest-v2.json`, 1,050 samples across 7 vision benchmarks, interleaved on the same machine). Every task is multiple-choice candidate selection, not each benchmark's official metric.

Read the table in three blocks by procedure (one pass, shortlist, every candidate verified) and compare arms only within a block. The `wsp_*` arms run these weights; the `v1_*` arms ran the replaced v1 weights (norm-channel edit).

| Arm | Macro Avg | Micro Avg (95% Wilson CI) | Holdout (3) | Avg Passes | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `base_single` | 55.71% | 55.71% [52.7%, 58.7%] | 48.89% | 1.00 | 514 ms |
| `v1_single` | 55.62% | 55.62% [52.6%, 58.6%] | 49.11% | 1.00 | 517 ms |
| `wsp_single` | 58.86% | 58.86% [55.9%, 61.8%] | 51.56% | 1.00 | 515 ms |
| `vlx_single` | 68.86% | 68.86% [66.0%, 71.6%] | 63.33% | 1.00 | 509 ms |
| `base_short` | 84.67% | 84.67% [82.4%, 86.7%] | 81.33% | 4.14 | 1166 ms |
| `wsp_short` | 83.43% | 83.43% [81.1%, 85.6%] | 78.22% | 3.67 | 1073 ms |
| `vlx_short` | 84.48% | 84.48% [82.2%, 86.5%] | 79.56% | 2.74 | 849 ms |
| `base_full` | 86.57% | 86.57% [84.4%, 88.5%] | 82.89% | 8.85 | 2122 ms |
| `v1_full` | 86.48% | 86.48% [84.3%, 88.4%] | 82.67% | 8.85 | 2112 ms |
| `wsp_full` | 87.05% | 87.05% [84.9%, 88.9%] | 82.22% | 8.85 | 2130 ms |

- **`wsp_single` vs `base_single`**: `+3.14` pp macro (statistically significant improvement, exact McNemar `p = 0.0015`)
- **`wsp_single` vs `v1_single`**: `+3.24` pp macro (statistically significant improvement, exact McNemar `p = 0.0014`)
- **`v1_single` vs `base_single`**: `-0.10` pp macro (no statistically significant difference, exact McNemar `p = 1.0000`)
- **`wsp_single` vs `vlx_single`**: `-10.00` pp macro (statistically significant regression, exact McNemar `p = 0.0000`)
- **`wsp_short` vs `base_short`**: `-1.24` pp macro (no statistically significant difference, exact McNemar `p = 0.1299`)
- **`wsp_short` vs `wsp_full`** (same weights, shortlist cost): `-3.62` pp macro (statistically significant regression, exact McNemar `p = 0.0000`)
- **`wsp_short` vs `vlx_short`**: `-1.05` pp macro (no statistically significant difference, exact McNemar `p = 0.4391`)
- **`wsp_swapped` vs `base_swapped`**: `-0.29` pp macro (no statistically significant difference, exact McNemar `p = 0.8243`)
- **`v1_full` vs `base_full`**: `-0.10` pp macro (no statistically significant difference, exact McNemar `p = 1.0000`)
- **`wsp_full` vs `base_full`**: `+0.48` pp macro (no statistically significant difference, exact McNemar `p = 0.4869`)
- **`wsp_full` vs `v1_full`**: `+0.57` pp macro (no statistically significant difference, exact McNemar `p = 0.3915`)

Weight effect within each procedure (these weights against d3.1-nano): one pass `+3.14` pp (significant), shortlist `-1.24` pp (not significant), every candidate verified `+0.48` pp (not significant). The gain holds only on one-pass selection and disappears once verification is on.

Full per-benchmark results, iteration log, and v1 val ablation are in `reports/wsp-v2-report.json`.

## Quickstart

Both runtimes apply the pointer. Rust:

```bash
git clone https://github.com/gogoymh/self-improving-computer-use && cd self-improving-computer-use
cargo build --release --features metal   # drop --features metal on CPU-only machines
./target/release/sicu mcp_serve --model-dir <downloaded preconquer/computer-use-2b-v1>
```

Python (`transformers`):

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("preconquer/computer-use-2b-v1", trust_remote_code=True)
model.system_one(
    state="Login dialog with Email, Password and a Sign In button.",
    questions={"click": {"type": "choice", "instructions": "Submit the form.",
                         "criteria": {"email": "Email field", "sign_in": "Sign In button"}}},
)
```

## License

- **License**: [Apache 2.0](LICENSE)
