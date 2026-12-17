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
- **Revision**: on 2026-12-17 the v1 weights were replaced. A rank-64 option pointer replaced the norm-channel edit, and `model.safetensors` is byte-identical to `vllm-sr/d3.1-nano` again. The earlier weights remain in this repository's commit history. The replaced weights scored the same as d3.1-nano (one pass −0.10 pp, every candidate verified −0.10 pp, not significant).

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):
- **`pointer.safetensors`** (new file: `query.weight` and `key.weight` `[64, 2048]` `F32`, `gate`): a rank-64 bilinear option pointer added to the readout logits (`wsp-v2-recipe.json`). `model.safetensors` and `readout.safetensors` are byte-identical to the base. Both the native Rust runtime (`sicu`) and the bundled Python runtime (`d3_runtime.py`) apply the pointer.
- **`d3_runtime.py`, `d3_compose.py`**: read `pointer.safetensors` and add its option scores to the readout logits, as `sicu` does (`scripts/check_python_pointer_parity.py` compares the two).
- **`model.safetensors`, `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved with 100% schema and runtime compatibility.

## What the weight edit adds

Scores come from a fresh, image-disjoint confirm split (`reports/split-manifest-v2.json`: 1,050 samples, 150 from each of 7 vision benchmarks), every model run interleaved on one machine; VLX-Decide-2B with every candidate verified was added afterwards on the same machine. They are multiple-choice candidate-selection accuracy, not each benchmark's official metric, so they cannot be compared with official leaderboard SOTA.

Each cell is Macro Avg (7) with its 95% Wilson CI in small type. Columns are inference procedures, so compare down a column. Bold is the best in its column. Every model is measured with every procedure.

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | **68.86%** <sub>[66.0, 71.6]</sub> | 84.48% <sub>[82.2, 86.5]</sub> | **89.24%** <sub>[87.2, 91.0]</sub> |
| d3.1-nano (base) | 55.71% <sub>[52.7, 58.7]</sub> | **84.67%** <sub>[82.4, 86.7]</sub> | 86.57% <sub>[84.4, 88.5]</sub> |
| **computer-use-2b-v1 (ours)** | 58.86% <sub>[55.9, 61.8]</sub> | 83.43% <sub>[81.1, 85.6]</sub> | 87.05% <sub>[84.9, 88.9]</sub> |

With every candidate verified, computer-use-2b-v1 scores −2.19 pp against VLX-Decide-2B (66 lost / 43 won, exact McNemar p = 0.0346): VLX-Decide-2B is significantly better.

Per benchmark: accuracy (%), n = 150 per benchmark. Avg is Macro Avg (7). Rows are grouped by procedure; bold is the best in its column within a procedure.

| Model | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **One pass** | | | | | | | | |
| VLX-Decide-2B | **80.0** | **57.3** | **76.0** | **78.7** | **57.3** | **74.7** | **58.0** | **68.9** |
| d3.1-nano (base) | 68.0 | 42.0 | 65.3 | 68.0 | 38.7 | 57.3 | 50.7 | 55.7 |
| **computer-use-2b-v1 (ours)** | 69.3 | 48.0 | 66.7 | 73.3 | 44.0 | 58.7 | 52.0 | 58.9 |
| **Shortlist verification** | | | | | | | | |
| VLX-Decide-2B | 92.7 | 87.3 | **86.7** | 86.0 | 73.3 | 88.0 | **77.3** | 84.5 |
| d3.1-nano (base) | **93.3** | **90.0** | 77.3 | 88.0 | **81.3** | **88.7** | 74.0 | **84.7** |
| **computer-use-2b-v1 (ours)** | 90.7 | 89.3 | 80.0 | **89.3** | 78.0 | 86.0 | 70.7 | 83.4 |
| **Every candidate verified** | | | | | | | | |
| VLX-Decide-2B | 96.7 | **90.0** | **92.0** | 89.3 | **84.7** | **92.7** | **79.3** | **89.2** |
| d3.1-nano (base) | **97.3** | 89.3 | 78.7 | 92.0 | 83.3 | 91.3 | 74.0 | 86.6 |
| **computer-use-2b-v1 (ours)** | 96.7 | **90.0** | 83.3 | **92.7** | 83.3 | **92.7** | 70.7 | 87.0 |

\* Holdout benchmark, never used for fitting the weights.

GUI-360°, in the earlier `test` split, is not in the confirm split: its samples have no screenshots, and every confirm sample needs a real one (`scripts/prepare_v2_dataset.py`).

Holdout (3), the benchmarks never used for fitting (UI-Vision, VenusBench-GD, OmniAct), in the Macro Avg (7) layout:

| Model | One pass | Shortlist verification | Every candidate verified |
|---|---:|---:|---:|
| VLX-Decide-2B | **63.33%** | 79.56% | **85.56%** |
| d3.1-nano (base) | 48.89% | **81.33%** | 82.89% |
| **computer-use-2b-v1 (ours)** | 51.56% | 78.22% | 82.22% |

Cost per question, over the models measured with each procedure. VLX-Decide-2B's every-candidate latency comes from its later run, not interleaved with the others:

| Procedure | Avg passes | Avg latency |
|---|---:|---:|
| One pass | 1.00 | 509–515 ms |
| Shortlist verification | 2.74–4.14 | 849–1166 ms |
| Every candidate verified | 8.85 | 1788–2130 ms |

For computer-use-2b-v1, shortlist verification scores −3.62 pp against verifying every candidate (significant regression, exact McNemar p < 0.0001).

computer-use-2b-v1 against d3.1-nano on the same questions:

- **One pass**: +3.14 pp, significant (exact McNemar p = 0.0015).
- **Shortlist verification**: −1.24 pp, not significant (exact McNemar p = 0.1299).
- **Every candidate verified**: +0.48 pp, not significant (exact McNemar p = 0.4869).
- **Shortcut check**: with instructions swapped between samples, computer-use-2b-v1 scores 21.14% and d3.1-nano 21.43% (−0.29 pp), so the edit learned no instruction-free prior. Always picking the smallest or largest box scores at most 18.67% on any benchmark.

Full per-benchmark results, iteration log, and the replaced weights' val ablation are in `reports/wsp-v2-report.json`.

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
