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
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lora_v2_report import confirm_block, rel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ADAMW_LOSS = 0.5725893449374578
ADAMW_LOG = ROOT / "data/cache/lora-v2/runs/t1-sw4-lr1e4/log"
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


def adamw_curve() -> dict:
    text = ADAMW_LOG.read_text(errors="replace") if ADAMW_LOG.is_file() else ""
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
    peaks = re.findall(r"peak ([\d.]+) GiB", text)
    # The log prints the peak so far. The last line is the highest one that run recorded.
    peak = float(peaks[-1]) if peaks else None
    return {
        "run": "t1-sw4-lr1e4",
        "report": "reports/lora-v2-report.json",
        "optimizer": "adamw",
        "learning_rate": 1e-4,
        "steps": 90,
        "final_loss_mean": ADAMW_LOSS,
        "train_seconds": 6356.206056416,
        "peak_gib": peak,
        "val_shortlist_pct": 88.83928571428571,
        "val_holdout_pct": 85.9375,
        "val_baseline_shortlist_pct": 87.72321428571429,
        "swapped_pct": 23.883928571428573,
        "swapped_baseline_pct": 23.214285714285715,
        "swapped_p_value": 0.7011080384254444,
        "logged_steps": [kept[k] for k in sorted(kept)],
        "log_note": "AdamW logged the cumulative loss every 25 steps. Per-step lines were not recorded.",
    }


def iteration_view(it: dict) -> dict:
    shortcut = it.get("shortcut") or {}
    return {
        "recipe_id": it.get("recipe_id"),
        "decision": it.get("decision"),
        "reason": it.get("reason"),
        "val_pct": it.get("exploration_after_pct"),
        "val_baseline_pct": it.get("exploration_before_pct"),
        "holdout_pct": it.get("holdout_after_pct"),
        "holdout_baseline_pct": it.get("holdout_before_pct"),
        "shortcut_detected": bool(shortcut) and not shortcut.get("passed", True),
        "shortcut": shortcut or None,
        "val_accuracy_pct": it.get("val_accuracy_pct"),
    }


def trial_row(path: Path) -> dict:
    report = load_json(path)
    cfg = (report.get("tuning") or {}).get("finetune_config") or {}
    layer = cfg.get("layer") or {}
    its = [iteration_view(it) for it in report.get("iterations") or []]
    scored = [it for it in its if it["val_pct"] is not None]
    return {
        "name": path.parent.name,
        "report": rel(path),
        "learning_rate": cfg.get("learning_rate"),
        "optimizer": (layer.get("optimizer") or {}).get("name"),
        "max_steps": layer.get("max_steps"),
        "pause_at": layer.get("pause_at"),
        "iterations": scored,
        "val_pct": scored[-1]["val_pct"] if scored else None,
        "holdout_pct": scored[-1]["holdout_pct"] if scored else None,
        "shortcut_detected": scored[-1]["shortcut_detected"] if scored else None,
        "decision": scored[-1]["decision"] if scored else None,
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

    targets = [{"name": "adamw_final", "loss_mean": ADAMW_LOSS}]
    for point in adamw["logged_steps"]:
        targets.append({"name": f"adamw_step_{point['step']}", "loss_mean": point["loss_mean"]})
    reached = []
    for target in targets:
        hit = first_at_or_below(target["loss_mean"])
        reached.append({**target, "muon": hit})
    return {
        "definition": "first Muon step whose cumulative mean loss is at or below that AdamW cumulative mean",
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "data/cache/lora-muon/runs")
    ap.add_argument("--trials", type=Path, default=ROOT / "data/cache/lora-muon/trials.json")
    ap.add_argument("--val-cache", type=Path, default=ROOT / "data/cache/lora-muon/val")
    ap.add_argument("--confirm-predictions", type=Path)
    ap.add_argument("--reference-predictions", type=Path, default=ROOT / "reports/wsp-v2-predictions.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/lora-muon-report.json")
    ap.add_argument("--predictions", type=Path, default=ROOT / "reports/lora-muon-predictions.jsonl")
    args = ap.parse_args()

    adamw = adamw_curve()
    trials = []
    for path in sorted(args.runs.glob("*/report-step30.json")):
        trials.append(trial_row(path))
    choice = load_json(args.trials) if args.trials.is_file() else {}
    best_name = (choice.get("best") or {}).get("name")
    full_report_path = args.runs / best_name / "report.json" if best_name else None
    full = None
    steps: list[dict] = []
    if best_name:
        steps = last_per_step(args.runs / best_name / "epochs" / "steps.jsonl")
    if full_report_path and full_report_path.is_file():
        report = load_json(full_report_path)
        layer = (report.get("tuning") or {}).get("layer_lora") or {}
        its = [iteration_view(it) for it in report.get("iterations") or []]
        adopted = [it for it in its if it["decision"] == "adopted"]
        full = {
            "name": best_name,
            "report": rel(full_report_path),
            "learning_rate": layer.get("learning_rate"),
            "optimizer": (layer.get("optimizer") or {}).get("name"),
            "steps_completed": (layer.get("epochs") or [{}])[-1].get("steps") if layer.get("epochs") else None,
            "train_seconds": layer.get("seconds"),
            "peak_bytes": layer.get("peak_bytes"),
            "epoch_records": layer.get("epochs"),
            "iterations": its,
            "val_gate_adopted": bool(adopted),
            "adopted": adopted[-1] if adopted else None,
        }

    adopted_ok = bool(full and full["val_gate_adopted"] and full["adopted"] and not full["adopted"]["shortcut_detected"])
    confirm = None
    confirm_met = False
    confirm_shortcut = False
    if args.confirm_predictions:
        if not adopted_ok:
            raise SystemExit("confirm predictions were passed but val did not adopt a candidate that passes the shortcut check")
        confirm = confirm_block(args.confirm_predictions, args.reference_predictions)
        confirm_met = confirm["confirm_comparison_met"]
        confirm_shortcut = confirm["shortcut_detected"]

    if confirm is not None:
        shortcut_detected = confirm_shortcut
    elif full and full["adopted"]:
        shortcut_detected = bool(full["adopted"]["shortcut_detected"])
    else:
        shortcut_detected = False
    val_gate_adopted = bool(full and full["val_gate_adopted"])
    published = bool(val_gate_adopted and not shortcut_detected and confirm_met)
    reasons: list[str] = []
    if not val_gate_adopted:
        reasons.append(
            "no full-run checkpoint passed the val gate (a higher shortlist score, holdout not "
            "below the base, and swapped-instruction accuracy not significantly above the base)"
        )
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

    muon_better_on_val = False
    if full and full["adopted"] and full["adopted"]["val_pct"] is not None:
        muon_better_on_val = full["adopted"]["val_pct"] > adamw["val_shortlist_pct"]

    prediction_rows: list[dict] = []
    if full_report_path and full_report_path.is_file():
        report = load_json(full_report_path)
        if report.get("d3_baseline_val"):
            prediction_rows.extend(
                predictions_from_summary(
                    report["d3_baseline_val"], "base_short", "val", {"model": "d3.1-nano"}
                )
            )
        if report.get("tuned_val"):
            prediction_rows.extend(
                predictions_from_summary(
                    report["tuned_val"],
                    "muon_short",
                    "val",
                    {"model": "muon", "run": best_name},
                )
            )
    if args.val_cache.is_dir():
        for path in sorted(args.val_cache.glob("*.json")):
            summary = load_json(path)
            mode = summary.get("preprocessing_mode") or ""
            if "instructions=swapped" not in mode:
                continue
            name = summary.get("model_name") or ""
            arm = "base_swapped" if "baseline" in name else "muon_swapped"
            prediction_rows.extend(
                predictions_from_summary(summary, arm, "val", {"model_name": name})
            )
    if args.confirm_predictions and args.confirm_predictions.is_file():
        for line in args.confirm_predictions.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row["split"] = "confirm"
                prediction_rows.append(row)

    report = {
        "schema_version": "sicu-lora-report/2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "lora-muon",
        "public_name": "computer-use-2b-v1",
        "note": "Muon and AdamW on d3.1-nano. One run of each cannot separate a seed difference from an optimizer difference.",
        "limitations": [
            "Each optimizer was trained once. A gap on this pair of runs can be a seed difference, and this comparison cannot tell those apart."
        ],
        "confirm_split_already_seen_by": [
            "reports/lora-v1-report.json",
            "reports/wsp-v2-report.json",
        ],
        "confirm_note": "The confirm split is the same 1,050 items lora-v1 and the published v1 comparison already measured. It is scored once, and only after val adopts a candidate that passes the shortcut check.",
        "matched_adamw_run": "t1-sw4-lr1e4",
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
            "selection_rule": "highest val Shortlist among the short trials whose shortcut check passed; if none passed, the highest val Shortlist. The full run uses that learning rate and is the run the publish rule sees.",
            "chosen_trial": best_name,
            "trials_file": rel(args.trials) if args.trials.is_file() else None,
        },
        "adamw": adamw,
        "muon_trials": trials,
        "muon_full": full,
        "comparison": {
            "side_by_side_at_adamw_log_steps": side_by_side(steps, adamw) if steps else [],
            "loss_match": loss_match(steps, adamw) if steps else None,
            "muon_val_shortlist_pct": None
            if not (full and full["adopted"])
            else full["adopted"]["val_pct"],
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
    if confirm is not None:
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
