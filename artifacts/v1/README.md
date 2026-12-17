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

Scores come from a fresh, image-disjoint confirm split (`reports/split-manifest-v2.json`: 1,050 samples, 150 from each of 7 vision benchmarks), every arm run interleaved on one machine. They are multiple-choice candidate-selection accuracy, not each benchmark's official metric, so they cannot be compared with official leaderboard SOTA.

Rows are weights, columns are inference procedures: compare down a column for the weight effect, across a row for the procedure effect. Each cell is Macro Avg (7) with its 95% Wilson CI in small type; bold is the best in its column, `–` was not measured.

| Weights | One pass (`single`) | Shortlist verification (`short`) | Every candidate verified (`full`) |
|---|---:|---:|---:|
| `base` (d3.1-nano, baseline) | 55.71% <sub>52.7–58.7</sub> | **84.67%** <sub>82.4–86.7</sub> | 86.57% <sub>84.4–88.5</sub> |
| `wsp` (this model) | 58.86% <sub>55.9–61.8</sub> | 83.43% <sub>81.1–85.6</sub> | **87.05%** <sub>84.9–88.9</sub> |
| `v1` (replaced v1 weights) | 55.62% <sub>52.6–58.6</sub> | – | 86.48% <sub>84.3–88.4</sub> |
| `vlx` (VLX-Decide-2B, external) | **68.86%** <sub>66.0–71.6</sub> | 84.48% <sub>82.2–86.5</sub> | – |

Holdout (3), the benchmarks never used for fitting (UI-Vision, VenusBench-GD, OmniAct), same layout:

| Weights | One pass (`single`) | Shortlist verification (`short`) | Every candidate verified (`full`) |
|---|---:|---:|---:|
| `base` (d3.1-nano, baseline) | 48.89% | **81.33%** | **82.89%** |
| `wsp` (this model) | 51.56% | 78.22% | 82.22% |
| `v1` (replaced v1 weights) | 49.11% | – | 82.67% |
| `vlx` (VLX-Decide-2B, external) | **63.33%** | 79.56% | – |

Cost per question, over the weights measured with each procedure:

| Procedure | Avg passes | Avg latency |
|---|---:|---:|
| One pass (`single`) | 1.00 | 509–517 ms |
| Shortlist verification (`short`) | 2.74–4.14 | 849–1166 ms |
| Every candidate verified (`full`) | 8.85 | 2112–2130 ms |

With the same weights, shortlist verification scores `-3.62` pp against verifying every candidate (significant regression; `wsp_short` vs `wsp_full`, exact McNemar `p < 0.0001`).

Weight effect down each column, against `base`:

- **One pass**: `wsp_single` vs `base_single` `+3.14` pp, significant (exact McNemar `p = 0.0015`).
- **Shortlist verification**: `wsp_short` vs `base_short` `-1.24` pp, not significant (exact McNemar `p = 0.1299`).
- **Every candidate verified**: `wsp_full` vs `base_full` `+0.48` pp, not significant (exact McNemar `p = 0.4869`).
- **Shortcut check**: with instructions swapped between samples, `wsp_swapped` vs `base_swapped` is `-0.29` pp (21.14% vs 21.43%), so the edit learned no instruction-free prior. Always picking the smallest or largest box scores at most 18.67% on any benchmark.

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
