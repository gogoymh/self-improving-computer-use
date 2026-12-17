#!/usr/bin/env python3
"""Build reports/lora-v1-report.json: the multi-layer LoRA checkpoint against d3.1-nano, the current
computer-use-2b-v1 and VLX-Decide-2B on the 1,050-item confirm split, procedure by procedure.

Inputs:
  - the `lora_*` predictions written by `sicu confirm_eval --models lora` (default
    reports/lora-v1-predictions.jsonl);
  - the `base_*`, `wsp_*` (current v1) and `vlx_*` predictions of reports/wsp-v2-predictions.jsonl, measured on
    the same items with the same procedures and settings;
  - the `sicu tune` report of the training run (layer-LoRA settings, per-epoch val gate, peak memory and the
    planner's estimate at the run's longest prompt);
  - optionally the `/usr/bin/time -l` output of that run (maximum resident set size).

Only the same procedure is compared (single with single, short with short, full with full, swapped with
swapped). Every comparison is an exact two-sided McNemar test on the paired items.

The publish rule is the mission's: publish only if Shortlist is significantly better than the current v1
(p < 0.05) and no other procedure is significantly worse than v1.

Usage: build_lora_v1_report.py --tune-report RUN.json [--time-log train.log] [--out reports/lora-v1-report.json]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v2_report import checkpoint_hashes, paired_compare, summarize_arm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCEDURES = ["single", "short", "full", "swapped"]
# (reference model, its arm prefix, procedures it was measured with)
REFERENCES = [
    ("d3.1-nano (base)", "base", ["single", "short", "full", "swapped"]),
    ("computer-use-2b-v1 (current)", "wsp", ["single", "short", "full", "swapped"]),
    ("VLX-Decide-2B", "vlx", ["single", "short", "full"]),
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def max_rss_from_time_log(path: Path) -> int | None:
    match = re.search(r"^\s*(\d+)\s+maximum resident set size", path.read_text(), re.M)
    return int(match.group(1)) if match else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-predictions", type=Path, default=ROOT / "reports/lora-v1-predictions.jsonl")
    ap.add_argument("--reference-predictions", type=Path, default=ROOT / "reports/wsp-v2-predictions.jsonl")
    ap.add_argument("--tune-report", type=Path, required=True)
    ap.add_argument("--time-log", type=Path)
    ap.add_argument("--checkpoint", type=Path, help="merged checkpoint directory (hashes)")
    ap.add_argument("--base-model-dir", type=Path, help="base checkpoint, to recompute the planner estimate")
    ap.add_argument("--max-image-pixels", type=int, help="largest train screenshot of the run (pixels)")
    ap.add_argument("--device", default="metal")
    ap.add_argument("--notes", type=Path, help="JSON object of run notes to include")
    ap.add_argument("--recipe", type=Path, default=ROOT / "recipes/lora-v1-recipe.json")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/lora-v1-report.json")
    args = ap.parse_args()

    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in load(args.reference_predictions):
        by_arm[r["arm"]].append(r)
    for r in load(args.lora_predictions):
        if r["arm"].startswith("lora_"):
            by_arm[r["arm"]].append(r)
    for proc in PROCEDURES:
        n = len(by_arm.get(f"lora_{proc}", []))
        if n != 1050:
            raise SystemExit(f"lora_{proc}: {n} predictions, expected 1050")

    def outcomes(arm: str) -> dict:
        return {(r["benchmark"], r["sample_id"]): bool(r["correct"]) for r in by_arm[arm]}

    used = [f"lora_{p}" for p in PROCEDURES] + [
        f"{prefix}_{p}" for _, prefix, procs in REFERENCES for p in procs
    ]
    arms = {arm: summarize_arm(by_arm[arm]) for arm in used}

    comparisons = []
    for name, prefix, procs in REFERENCES:
        for proc in procs:
            cmp = paired_compare(f"{prefix}_{proc}", f"lora_{proc}", outcomes(f"{prefix}_{proc}"), outcomes(f"lora_{proc}"))
            cmp["procedure"] = proc
            cmp["reference_model"] = name
            comparisons.append(cmp)

    def find(prefix: str, proc: str) -> dict:
        return next(c for c in comparisons if c["baseline"] == f"{prefix}_{proc}")

    short_v1 = find("wsp", "short")
    worse_vs_v1 = [
        proc
        for proc in ("single", "full")
        if find("wsp", proc)["p_value"] < 0.05 and find("wsp", proc)["macro_delta_pp"] < 0
    ]
    shortlist_wins = short_v1["significant_improvement"]
    confirm_rule = shortlist_wins and not worse_vs_v1
    tune_early = json.loads(args.tune_report.read_text()).get("tuning", {})
    val_adopted = tune_early.get("layer_lora_epoch") is not None
    swapped_base = find("base", "swapped")
    shortcut = swapped_base["p_value"] < 0.05 and swapped_base["macro_delta_pp"] > 0
    publish = confirm_rule and val_adopted and not shortcut
    reasons = []
    if not val_adopted:
        reasons.append(
            "the val gate rejected the checkpoint; publishing it would let the confirm split overrule val selection"
        )
    if shortcut:
        reasons.append(
            f"shortcut check: swapped-instruction accuracy rose {swapped_base['macro_delta_pp']:+.2f} pp over the base "
            f"(p = {swapped_base['p_value']:.2g}), so part of the gain does not depend on the instruction"
        )
    if not shortlist_wins:
        reasons.append(
            f"Shortlist vs current v1: {short_v1['macro_delta_pp']:+.2f} pp, p = {short_v1['p_value']:.4f} "
            "(needs a significant gain)"
        )
    for proc in worse_vs_v1:
        c = find("wsp", proc)
        reasons.append(f"{proc} vs current v1: {c['macro_delta_pp']:+.2f} pp, p = {c['p_value']:.4f} (significantly worse)")

    tune = json.loads(args.tune_report.read_text())
    tuning = tune.get("tuning", {})
    layer = tuning.get("layer_lora") or {}
    measured = int(layer["peak_bytes"])
    estimated = int(layer["estimated_peak_bytes"])
    estimate_command = None
    if args.base_model_dir:
        # The current planner on the run's shape (the run logged the estimate of its own build).
        cmd = [
            str(ROOT / "target/release/sicu"), "tune", "--strategy", "finetune", "--dry-run",
            "--base-model-dir", str(args.base_model_dir), "--device", args.device,
            "--memory-budget-gb", "64", "--batch-size", str(layer.get("batch_size", 16)),
            "--plan-seq-len", str(layer["max_seq_len"]),
        ]
        if args.max_image_pixels is not None:
            cmd += ["--plan-max-image-pixels", str(args.max_image_pixels)]
        plan = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        lora_est = next(e for e in plan["estimates"] if e["mode"] == layer.get("mode", "lora"))
        shown = ["sicu", *cmd[1:]]
        shown[shown.index("--base-model-dir") + 1] = "<d3.1-nano>"
        estimate_command = " ".join(shown)
        estimate_parts = {name: int(b) for name, b in lora_est["parts"]}
        logged = estimated
        estimated = int(lora_est["peak_bytes"])
    memory = {
        "device": layer.get("device"),
        "dtype": layer.get("dtype"),
        "max_seq_len": layer.get("max_seq_len"),
        "measured_peak_rss_bytes": measured,
        "measured_peak_note": "process peak while training: macOS lifetime-max physical footprint "
        "(includes Metal buffers), the larger of it and ru_maxrss",
        "estimated_peak_bytes": estimated,
        "estimate_note": "sicu-tune planner estimate (estimate_modes) for the run's mode, dtype, rank, batch and "
        "longest prompt",
        "relative_error": round((estimated - measured) / measured, 4),
    }
    if estimate_command:
        memory["estimate_command"] = estimate_command
        memory["estimate_parts_bytes"] = estimate_parts
        memory["estimate_logged_by_the_run_bytes"] = logged
        memory["estimate_logged_by_the_run_note"] = (
            "the run's own build counted neither the GPU pool nor the screenshot pipeline; both were "
            "measured after the run and added to the planner"
        )
    if args.time_log and args.time_log.is_file():
        memory["ru_maxrss_bytes"] = max_rss_from_time_log(args.time_log)

    report = {
        "schema_version": "sicu-lora-report/1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "multiple-choice UI candidate selection on the confirm split (150 items x 7 benchmarks)",
        "predictions_path": rel(args.lora_predictions),
        "reference_predictions_path": rel(args.reference_predictions),
        "recipe_path": rel(args.recipe) if args.recipe.is_file() else None,
        "procedures": {
            "single": "one forward pass over the Set-of-Marks screenshot",
            "short": "shortlist verification: candidates verified in Stage-1 order until none can win with a "
            "verify margin of 0.75, at most 8, fused with zoom_w=0.70",
            "full": "every visual candidate verified (one yes/no pass each), fused with zoom_w=0.75",
            "swapped": "single pass with another sample's instruction of the same benchmark (shortcut probe)",
        },
        "training": {
            "mode": layer.get("mode"),
            "layers": layer.get("layers"),
            "modules": layer.get("modules"),
            "rank": layer.get("rank"),
            "alpha": layer.get("alpha"),
            "trainable_params": layer.get("trainable_params"),
            "adapters": layer.get("adapters"),
            "learning_rate": layer.get("learning_rate"),
            "batch_size": layer.get("batch_size"),
            "train_samples": layer.get("train_samples"),
            "train_samples_per_benchmark": layer.get("train_samples_per_benchmark"),
            "examples_per_epoch": layer.get("examples_per_epoch"),
            "mean_seq_len": layer.get("mean_seq_len"),
            "seconds": layer.get("seconds"),
            "epochs": layer.get("epochs"),
            "adopted_epoch": tuning.get("layer_lora_epoch"),
            "data": "fit-role train samples of reports/split-manifest-v2.json; UI-Vision, VenusBench-GD and "
            "OmniAct never trained on",
            "losses": "cross-entropy over the options of the shortlist decision prompt (and the single-pass "
            "prompt), plus cross-entropy of yes/no on the zoom-verify prompt for one positive and one negative "
            "crop per sample",
            "selection": "every epoch scored on val with the shortlist procedure; adopted only if val improves "
            "without a holdout regression",
            "val_baseline": tune.get("d3_baseline_val"),
            "val_tuned": tune.get("tuned_val"),
            "attempts": tuning.get("finetune_attempts"),
        },
        "memory": memory,
        "arms": arms,
        "paired_comparisons": comparisons,
        "publish": {
            "rule": "publish only if Shortlist is significantly better than the current v1 (p < 0.05) and no "
            "other procedure is significantly worse than it, for a checkpoint the val gate adopted that passes the "
            "swapped-instruction shortcut check (swapped accuracy not significantly above the base)",
            "confirm_comparison_met": confirm_rule,
            "val_gate_adopted": val_adopted,
            "shortcut_detected": shortcut,
            "published": publish,
            "reasons": reasons,
        },
    }
    if args.notes and args.notes.is_file():
        report["notes"] = json.loads(args.notes.read_text())
    if args.checkpoint and args.checkpoint.is_dir():
        report["checkpoint_hashes"] = checkpoint_hashes(args.checkpoint)
    # Local paths name the user's home; keep them relative to it.
    text = json.dumps(report, indent=1).replace(str(Path.home()), "~")
    args.out.write_text(text + "\n")
    print(f"wrote {args.out}")
    for c in comparisons:
        print(
            f"{c['procedure']:8} vs {c['reference_model']:30} {c['macro_baseline_pct']:6.2f} -> "
            f"{c['macro_candidate_pct']:6.2f} ({c['macro_delta_pp']:+.2f} pp, "
            f"{c['only_baseline_correct']}/{c['only_candidate_correct']}, p = {c['p_value']:.4f})"
        )
    print(f"memory: measured {measured / 2**30:.2f} GiB, estimate {estimated / 2**30:.2f} GiB "
          f"({100 * memory['relative_error']:+.1f}%)")
    print(f"publish: {publish}" + (f" ({'; '.join(reasons)})" if reasons else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
