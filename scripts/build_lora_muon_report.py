#!/usr/bin/env python3
"""Build reports/lora-muon-report.json from the Muon trials and the one full run.

The comparison matches the AdamW run t1-sw4-lr1e4 in reports/lora-v2-report.json: same data,
sample order, seed, swapped-instruction penalty, rank, layers, batch and step count. The
optimizer and the learning rate are the only training changes. Publish uses that run's rule
and does not loosen it. Confirm is scored only after val adopts a candidate that passes the
shortcut check, on the split earlier reports already measured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lora_v2_report import confirm_block, rel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ADAMW_RUN = "t1-sw4-lr1e4"
ADAMW_DIR = ROOT / "data/cache/lora-v2/runs" / ADAMW_RUN
STEP_RE = re.compile(
    r"step (\d+)/90 loss ([\d.]+) decision ([\d.]+)% verify ([\d.]+)% "
    r"swapped \+([\d.]+) \((\d+)% active\) grad_norm ([\d.]+) lr ([\d.e+-]+) "
    r"([\d.]+)s/step footprint ([\d.]+) GiB"
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def last_per_step(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    by_step: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_step[int(row["step"])] = row
    return [by_step[k] for k in sorted(by_step)]


def adamw_curve(path: Path, report: dict) -> dict:
    text = (path / "log").read_text(errors="replace")
    points = []
    for match in STEP_RE.finditer(text):
        points.append(
            {
                "step": int(match.group(1)),
                "loss_mean": float(match.group(2)),
                "decision_accuracy_pct": float(match.group(3)),
                "verify_accuracy_pct": float(match.group(4)),
                "swapped_mean_penalty": float(match.group(5)),
                "swapped_active_pct": float(match.group(6)),
                "grad_norm": float(match.group(7)),
                "lr": float(match.group(8)),
                "seconds_per_step_this_process": float(match.group(9)),
                "footprint_gib": float(match.group(10)),
            }
        )
    # The run was resumed. Keep the last reading of each step from the process that finished.
    kept: dict[int, dict] = {}
    for point in points:
        kept[point["step"]] = point
    layer = report["tuning"]["layer_lora"]
    final = layer["epochs"][-1]
    val = iteration_view(report["iterations"][-1], final["steps"])
    return {
        "run": ADAMW_RUN,
        "report": "reports/lora-v2-report.json",
        "optimizer": "adamw",
        "learning_rate": layer["learning_rate"],
        "steps": final["steps"],
        "final_loss_mean": final["mean_loss"],
        "train_seconds": layer["seconds"],
        "peak_bytes": layer["peak_bytes"],
        "val_shortlist_pct": val["val_pct"],
        "val_holdout_pct": val["holdout_pct"],
        "swapped_pct": val["shortcut"]["candidate_pct"],
        "val_checkpoint": val,
        "logged_steps": [kept[k] for k in sorted(kept)],
        "log_note": "AdamW logged every 25 steps and at step 90. Its logged seconds per step "
        "are averages since the last restart. Intermediate cumulative times and unlogged losses are unavailable.",
    }


def iteration_view(it: dict, step: int) -> dict:
    shortcut = it["shortcut"]
    return {
        "step": step,
        "recipe_id": it.get("recipe_id"),
        "decision": it.get("decision"),
        "reason": it.get("reason"),
        "val_pct": it.get("exploration_after_pct"),
        "val_baseline_pct": it.get("exploration_before_pct"),
        "holdout_pct": it.get("holdout_after_pct"),
        "holdout_baseline_pct": it.get("holdout_before_pct"),
        "shortcut_detected": not shortcut["passed"],
        "shortcut": shortcut,
        "mcnemar_p_value": it["mcnemar_p_value"],
        "val_accuracy_pct": it.get("val_accuracy_pct"),
    }


def trial_row(path: Path) -> dict:
    report = load_json(path)
    cfg = (report.get("tuning") or {}).get("finetune_config") or {}
    layer = cfg.get("layer") or {}
    scored = [iteration_view(it, 30) for it in report["iterations"] if it["exploration_after_pct"] is not None]
    if len(scored) != 1:
        raise ValueError(f"{path}: expected exactly one scored checkpoint at step 30")
    return {
        "name": path.parent.name,
        "report": rel(path),
        "learning_rate": cfg.get("learning_rate"),
        "optimizer": (layer.get("optimizer") or {}).get("name"),
        "trial_steps": 30,
        "iterations": scored,
    }


def loss_match(steps: list[dict], adamw: dict) -> dict:
    def first_at_or_below(target: float) -> dict | None:
        for row in steps:
            if row.get("loss_mean") is not None and row["loss_mean"] <= target + 1e-12:
                return {
                    "step": row["step"],
                    "seconds": row.get("seconds"),
                    "loss_mean": row["loss_mean"],
                }
        return None

    targets = [{
        "name": "adamw_final",
        "loss_mean": adamw["final_loss_mean"],
        "adamw_step": adamw["steps"],
        "adamw_train_seconds": adamw["train_seconds"],
    }]
    for point in adamw["logged_steps"]:
        if point["step"] != adamw["steps"]:
            targets.append({
                "name": f"adamw_step_{point['step']}",
                "loss_mean": point["loss_mean"],
                "adamw_step": point["step"],
                "adamw_train_seconds": None,
            })
    reached = []
    for target in targets:
        hit = first_at_or_below(target["loss_mean"])
        reached.append({**target, "muon": hit})
    return {
        "definition": "First Muon step at or below each recorded AdamW cumulative mean. "
        "An early crossing can precede a higher final mean. Unlogged AdamW crossings are unknown.",
        "targets": reached,
    }


def side_by_side(steps: list[dict], adamw: dict) -> list[dict]:
    by_step = {row["step"]: row for row in steps}
    rows = []
    for point in adamw["logged_steps"]:
        muon = by_step.get(point["step"])
        rows.append(
            {
                "step": point["step"],
                "adamw_loss_mean": point["loss_mean"],
                "muon_loss_mean": None if muon is None else muon.get("loss_mean"),
                "adamw_seconds_per_step_this_process": point["seconds_per_step_this_process"],
                "muon_step_seconds": None if muon is None else muon.get("step_seconds"),
                "muon_seconds": None if muon is None else muon.get("seconds"),
                "adamw_footprint_gib": point["footprint_gib"],
                "muon_footprint_bytes": None if muon is None else muon.get("footprint_bytes"),
                "muon_peak_bytes": None if muon is None else muon.get("peak_bytes"),
            }
        )
    return rows


def predictions_from_summary(summary: dict, arm: str, split: str, extra: dict) -> list[dict]:
    rows = []
    for bench in summary.get("benchmarks") or []:
        stats = bench.get("stats") or {}
        for outcome in stats.get("outcomes") or []:
            rows.append(
                {
                    "benchmark": bench.get("benchmark"),
                    "sample_id": outcome.get("sample_id"),
                    "arm": arm,
                    "correct": bool(outcome.get("correct")),
                    "split": split,
                    "preprocessing_mode": summary.get("preprocessing_mode"),
                    **extra,
                }
            )
    return rows


def val_predictions(cache: Path, checkpoints: dict[str, tuple[str, int]]) -> list[dict]:
    rows = []
    found = set()
    for path in sorted(cache.glob("*.json")):
        summary = load_json(path)
        name = summary["model_name"].split(" (", 1)[0]
        if name not in checkpoints:
            continue
        mode = summary["preprocessing_mode"]
        if "instructions=swapped" in mode:
            procedure = "swapped"
        elif "grounding=zoom_shortlist" in mode:
            procedure = "short"
        else:
            continue
        label, step = checkpoints[name]
        arm = f"{label}_{procedure}"
        scores = predictions_from_summary(summary, arm, "val", {
            "checkpoint": label,
            "step": step,
            "checkpoint_sha256": summary["checkpoint_sha256"],
        })
        if arm in found or len(scores) != 448:
            raise ValueError(f"{path}: expected one summary of 448 predictions for {arm}")
        rows.extend(scores)
        found.add(arm)
    expected = {f"{label}_{proc}" for label, _ in checkpoints.values() for proc in ("short", "swapped")}
    if expected != found:
        raise ValueError(f"{cache}: missing predictions for {sorted(expected - found)}")
    return rows


def matched_config(report: dict) -> dict:
    config = report["tuning"]["finetune_config"]
    layer = config["layer"]
    return {
        **{key: value for key, value in config.items() if key not in {"learning_rate", "layer"}},
        "layer": {key: value for key, value in layer.items() if key not in {
            "optimizer", "checkpoints_per_epoch", "pause_at", "resume_dir", "save_epochs_dir",
        }},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "data/cache/lora-muon/runs")
    ap.add_argument("--trials", type=Path, default=ROOT / "data/cache/lora-muon/trials.json")
    ap.add_argument("--val-cache", type=Path, default=ROOT / "data/cache/lora-muon/val")
    ap.add_argument("--adamw-run", type=Path, default=ADAMW_DIR)
    ap.add_argument("--adamw-val-cache", type=Path, default=ROOT / "data/cache/lora-v2/val")
    ap.add_argument("--confirm-predictions", type=Path)
    ap.add_argument("--reference-predictions", type=Path, default=ROOT / "reports/wsp-v2-predictions.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/lora-muon-report.json")
    ap.add_argument("--predictions", type=Path, default=ROOT / "reports/lora-muon-predictions.jsonl")
    args = ap.parse_args()

    adamw_report = load_json(args.adamw_run / "report.json")
    adamw = adamw_curve(args.adamw_run, adamw_report)
    trials = [trial_row(path) for path in sorted(args.runs.glob("*/report-step30.json"))]
    if len({trial["learning_rate"] for trial in trials}) < 3:
        raise SystemExit("At least three distinct Muon learning rates must be scored")
    choice = load_json(args.trials)
    best_name = choice["best"]["name"]
    eligible = [t for t in trials if not t["iterations"][0]["shortcut_detected"]] or trials
    best_trial = max(eligible, key=lambda t: (t["iterations"][0]["val_pct"], t["iterations"][0]["holdout_pct"]))
    if best_name != best_trial["name"]:
        raise SystemExit("The full-run learning rate does not match the val trial selection")

    full_dir = args.runs / best_name
    full_report_path = full_dir / "report.json"
    report = load_json(full_report_path)
    layer = report["tuning"]["layer_lora"]
    if matched_config(report) != matched_config(adamw_report):
        raise SystemExit("AdamW and Muon training settings differ outside the optimizer, LR or checkpointing")
    adamw_layer = adamw_report["tuning"]["layer_lora"]
    for key in ("device", "dtype", "layers", "train_samples_per_benchmark", "examples_per_epoch"):
        if layer[key] != adamw_layer[key]:
            raise SystemExit(f"AdamW and Muon differ on {key}")
    base = report["d3_baseline_val"]
    adamw_base = adamw_report["d3_baseline_val"]
    for key in ("checkpoint_sha256", "preprocessing_mode", "seed"):
        if base[key] != adamw_base[key]:
            raise SystemExit(f"AdamW and Muon val baselines differ on {key}")
    if layer["optimizer"]["name"] != "muon" or layer["learning_rate"] != best_trial["learning_rate"]:
        raise SystemExit("Full-run optimizer or learning rate differs from the selected trial")
    steps = last_per_step(full_dir / "epochs" / "steps.jsonl")
    if [row["step"] for row in steps] != list(range(1, adamw["steps"] + 1)):
        raise SystemExit("The Muon step trace must cover every matched optimizer step")
    epoch_records = layer["epochs"]
    if len(report["iterations"]) != len(epoch_records):
        raise SystemExit("Each saved checkpoint must have a val judgment")
    its = [iteration_view(it, epoch["steps"]) for it, epoch in zip(report["iterations"], epoch_records)]
    if [it["step"] for it in its] != [30, 60, 90]:
        raise SystemExit("The full run must score checkpoints at steps 30, 60 and 90")
    adopted = [it for it in its if it["decision"] == "adopted"]
    best_measured = max(its, key=lambda it: (it["val_pct"], it["holdout_pct"]))
    full = {
        "name": best_name,
        "report": rel(full_report_path),
        "learning_rate": layer["learning_rate"],
        "optimizer": layer["optimizer"]["name"],
        "steps_completed": epoch_records[-1]["steps"],
        "train_seconds": layer["seconds"],
        "peak_bytes": layer["peak_bytes"],
        "epoch_records": epoch_records,
        "step_metrics": steps,
        "iterations": its,
        "val_gate_adopted": bool(adopted),
        "adopted": adopted[-1] if adopted else None,
    }

    candidate = full["adopted"] or best_measured
    val_gate_adopted = full["val_gate_adopted"]
    shortcut_detected = candidate["shortcut_detected"]
    confirm = None
    confirm_met = False
    if args.confirm_predictions:
        if not val_gate_adopted or shortcut_detected:
            raise SystemExit("confirm predictions were passed but val did not adopt a candidate that passes the shortcut check")
        confirm = confirm_block(args.confirm_predictions, args.reference_predictions)
        confirm_met = confirm["confirm_comparison_met"]
        shortcut_detected = confirm["shortcut_detected"]

    published = bool(val_gate_adopted and not shortcut_detected and confirm_met)
    reasons: list[str] = []
    if not val_gate_adopted:
        reasons.append(f"Best Muon val Shortlist was {best_measured['val_pct']:.2f}% "
                       f"against {best_measured['val_baseline_pct']:.2f}% for base, and "
                       f"holdout was {best_measured['holdout_pct']:.2f}% "
                       f"against {best_measured['holdout_baseline_pct']:.2f}%. No checkpoint passed the val gate.")
        reasons.append("Confirm was skipped because no checkpoint cleared the val gate.")
    if shortcut_detected:
        reasons.append(
            "shortcut check: swapped-instruction accuracy was significantly above the base, "
            "so part of the gain does not depend on the instruction"
        )
    if val_gate_adopted and not shortcut_detected and not confirm_met:
        if confirm is None:
            reasons.append("confirm was not run")
        else:
            short = confirm["shortlist_vs_v1"]
            reasons.append(
                f"Shortlist vs current v1: {short['macro_delta_pp']:+.2f} pp, "
                f"p = {short['p_value']:.4f} (needs a significant gain)"
            )
            for proc in confirm["worse_procedures"]:
                row = next(
                    c
                    for c in confirm["paired_comparisons"]
                    if c["procedure"] == proc and c["baseline"].startswith("wsp_")
                )
                reasons.append(
                    f"{proc} vs current v1: {row['macro_delta_pp']:+.2f} pp, p = {row['p_value']:.4f} "
                    "(significantly worse)"
                )
    if published:
        reasons.append(
            "val gate adopted the checkpoint, the shortcut check passed, and confirm met the comparison rule"
        )

    muon_better_on_val = bool(val_gate_adopted and not candidate["shortcut_detected"]
                              and candidate["val_pct"] > adamw["val_shortlist_pct"])

    # Full-run step 30 reuses the winning trial's predictions and checkpoint.
    muon_checkpoints = {"vllm-sr/d3.1-nano": ("base", 0)}
    for trial in trials:
        muon_checkpoints[trial["iterations"][0]["recipe_id"]] = (f"muon_{trial['name']}_s30", 30)
    for it in its[1:]:
        muon_checkpoints[it["recipe_id"]] = (f"muon_{best_name}_s{it['step']}", it["step"])
    prediction_rows = val_predictions(args.val_cache, muon_checkpoints)
    prediction_rows.extend(val_predictions(args.adamw_val_cache, {
        adamw["val_checkpoint"]["recipe_id"]: ("adamw", adamw["steps"]),
    }))
    if args.confirm_predictions and args.confirm_predictions.is_file():
        for line in args.confirm_predictions.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row["split"] = "confirm"
                prediction_rows.append(row)

    report = {
        "schema_version": "sicu-lora-report/2",
        "measurement_completed_at_utc": report["generated_at_utc"],
        "experiment": "lora-muon",
        "public_name": "computer-use-2b-v1",
        "note": "Muon and AdamW on d3.1-nano. One run of each cannot separate a seed difference from an optimizer difference.",
        "limitations": [
            "Each optimizer has one full run with seed 42. The difference may depend on the seed "
            "and cannot be separated from variation across seeds with this design.",
            "Both runs resumed. Training times come from the trainer's counters and do not "
            "include all restart, validation or checkpoint-selection time. Elapsed time is descriptive, "
            "as system load differed. The historical AdamW log is sparse.",
        ],
        "confirm_split_already_seen_by": [
            "reports/lora-v1-report.json",
            "reports/wsp-v2-report.json",
        ],
        "confirm_note": "The confirm split is the same 1,050 items lora-v1 and the published v1 comparison already measured. It is scored once, and only after val adopts a candidate that passes the shortcut check.",
        "matched_adamw_run": ADAMW_RUN,
        "conditions": {
            "same": [
                "fit-role train samples of reports/split-manifest-v2.json",
                "sample order from seed 42",
                "swapped-instruction penalty weight 4",
                "rank 16 and alpha 16 on all 24 text layers",
                "batch 16",
                "90 optimizer steps",
                "Metal on this M5 Max",
            ],
            "training_config": matched_config(report),
            "base_checkpoint_sha256": base["checkpoint_sha256"],
            "val_preprocessing_mode": base["preprocessing_mode"],
            "split_manifest_sha256": hashlib.sha256((ROOT / report["split_manifest_path"]).read_bytes()).hexdigest(),
            "device": layer["device"],
            "dtype": layer["dtype"],
            "train_samples": layer["train_samples"],
            "examples_per_epoch": layer["examples_per_epoch"],
            "acceleration_path": "neural-accelerator",
            "changed": ["optimizer", "learning_rate"],
            "checkpoints_per_epoch": {
                "adamw": 1,
                "muon": 3,
                "why": "Mid-epoch checkpoints were requested. They do not change the optimizer steps.",
            },
        },
        "search": {
            "adamw_learning_rate_trials": 1,
            "adamw_trained_learning_rate": 1e-4,
            "adamw_optimizer_steps_in_the_trained_run": 90,
            "adamw_val_judgments_in_wcd_68": 4,
            "adamw_note": "WCD-68 trained one AdamW learning rate (1e-4, 90 steps) and also judged three merge scales of the earlier epoch. Those scales are not new learning rates. lora-v1 used the same 1e-4 with no learning-rate search.",
            "muon_learning_rate_trials": len(trials),
            "muon_trial_steps": 30,
            "muon_optimizer_steps_in_the_search": 30 * len(trials),
            "selection_rule": "Highest val Shortlist among trials passing the shortcut check "
            "(all trials if none pass), with holdout as the tiebreaker. The winner continues "
            "from step 30 to step 90.",
            "chosen_trial": best_name,
            "trials_file": rel(args.trials) if args.trials.is_file() else None,
        },
        "adamw": adamw,
        "muon_trials": trials,
        "muon_full": full,
        "comparison": {
            "side_by_side_at_adamw_log_steps": side_by_side(steps, adamw),
            "loss_match": loss_match(steps, adamw),
            "muon_best_val_checkpoint": best_measured,
            "muon_val_shortlist_pct": best_measured["val_pct"],
            "adamw_val_shortlist_pct": adamw["val_shortlist_pct"],
            "muon_better_on_val_than_adamw": muon_better_on_val,
        },
        "publish": {
            "rule": "publish only if the val gate adopted the checkpoint, swapped-instruction accuracy is not significantly above the base, confirm Shortlist is significantly better than the current v1 (p < 0.05), and neither other procedure is significantly worse",
            "val_gate_adopted": val_gate_adopted,
            "shortcut_detected": shortcut_detected,
            "confirm_comparison_met": confirm_met,
            "published": published,
            "reasons": reasons,
        },
    }
    report["confirm"] = confirm
    text = json.dumps(report, indent=1).replace(str(Path.home()), "~")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
    pred_lines = [json.dumps(row, separators=(",", ":")) for row in prediction_rows]
    args.predictions.write_text(("\n".join(pred_lines) + "\n") if pred_lines else "")
    print(f"wrote {args.out} and {len(prediction_rows)} predictions")
    print(
        f"publish: adopted={val_gate_adopted} shortcut={shortcut_detected} "
        f"confirm={confirm_met} published={published} trials={len(trials)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
