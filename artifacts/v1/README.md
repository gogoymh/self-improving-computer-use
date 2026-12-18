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
- **Compatibility**: standard BF16 backbone weights with the original d3.1-nano tensor schema and readout.

## Modification Notice

This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):
- **model.safetensors (rank-16 LoRA merged into all 24 text layers after one epoch)**. The vision encoder and readout retain their upstream weights.

## What the weight edit adds

Scores come from a fresh, image-disjoint confirm split (`reports/split-manifest-v2.json`: 1,050 samples, 150 from each of 7 vision benchmarks). The LoRA checkpoint ran after the comparison models on the same machine. They are multiple-choice candidate-selection accuracy, not each benchmark's official metric, so they cannot be compared with official leaderboard SOTA.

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

The LoRA checkpoint failed the training `val` gate. Holdout accuracy fell from 85.94% to 83.85%, and OmniAct fell from 95.31% to 78.12%. With instructions swapped, it still picked the original target 37.52% of the time, 16.09 points above the base's 21.43%. Part of the confirm gain may come from cues other than the instruction.

LoRA results are in `reports/lora-v1-report.json`. The comparison scores and earlier pointer results are in `reports/wsp-v2-report.json`.

## History

On 2026-12-18, one epoch of multi-layer LoRA replaced the rank-64 option pointer. The previous pointer weights scored 58.86% one pass, 83.43% with Shortlist verification, and 87.05% with every candidate verified.

## Quickstart

Both runtimes load the merged checkpoint. Rust:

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
