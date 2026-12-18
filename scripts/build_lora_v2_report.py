#!/usr/bin/env python3
"""Build reports/lora-v2-report.json from the val scale sweep, the tune reports, and (only when a
candidate was adopted) the one confirm evaluation.

v2 is the experiment number. The public model stays computer-use-2b-v1.

The publish object records the mission's rule and nothing looser: publish only when the val gate
adopted the checkpoint, the swapped-instruction check did not fire, and confirm Shortlist beats the
published v1 at p < 0.05 with neither other procedure significantly worse. Confirm is absent when
no candidate passed val, and confirm_comparison_met stays false.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v2_report import (  # noqa: E402
    HOLDOUT,
    mcnemar_exact_p,
    paired_compare,
    summarize_arm,
)

ROOT = Path(__file__).resolve().parent.parent
FINAL_PAIRS = 1050
PROCEDURES = ("single", "short", "full", "swapped")
REFERENCES = (
    ("d3.1-nano (base)", "base", ("single", "short", "full", "swapped")),
    ("computer-use-2b-v1 (current)", "wsp", ("single", "short", "full", "swapped")),
    ("VLX-Decide-2B", "vlx", ("single", "short", "full")),
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def outcomes(rows: list[dict], arm: str) -> dict:
    return {
        (r["benchmark"], r["sample_id"]): bool(r["correct"])
        for r in rows
        if r["arm"] == arm
    }


def macro_of(mapping: dict, holdout_only: bool) -> float:
    groups: dict[str, list[bool]] = {}
    for (bench, _), correct in mapping.items():
        if holdout_only and bench not in HOLDOUT:
            continue
        groups.setdefault(bench, []).append(correct)
    if not groups:
        raise SystemExit("no benchmarks in the comparison")
    return 100.0 * sum(sum(v) / len(v) for v in groups.values()) / len(groups)


def per_bench(mapping: dict) -> dict[str, float]:
    groups: dict[str, list[bool]] = {}
    for (bench, _), correct in mapping.items():
        groups.setdefault(bench, []).append(correct)
    return {b: round(100.0 * sum(v) / len(v), 2) for b, v in sorted(groups.items())}


def shortcut_of(base: dict, cand: dict) -> dict:
    keys = sorted(set(base) & set(cand))
    only_b = sum(base[k] and not cand[k] for k in keys)
    only_c = sum(cand[k] and not base[k] for k in keys)
    p = mcnemar_exact_p(only_b, only_c)
    factor = FINAL_PAIRS / max(len(keys), 1)
    projected = mcnemar_exact_p(round(only_b * factor), round(only_c * factor))
    fired = (p < 0.05 or projected < 0.05) and only_c > only_b
    return {
        "baseline_pct": round(macro_of(base, False), 2),
        "candidate_pct": round(macro_of(cand, False), 2),
        "only_baseline_correct": only_b,
        "only_candidate_correct": only_c,
        "pairs": len(keys),
        "p_value": p,
        "projected_p_value": projected,
        "projected_pairs": FINAL_PAIRS,
        "shortcut_detected": fired,
    }


def score_gate(base: dict, cand: dict) -> dict:
    """The runner's val rule on one procedure: a real paired gain, a higher macro, holdout held."""
    keys = sorted(set(base) & set(cand))
    only_b = sum(base[k] and not cand[k] for k in keys)
    only_c = sum(cand[k] and not base[k] for k in keys)
    overall_b, overall_c = macro_of(base, False), macro_of(cand, False)
    hold_b, hold_c = macro_of(base, True), macro_of(cand, True)
    adopted = only_c > only_b and overall_c > overall_b + 1e-6 and hold_c + 1e-6 >= hold_b
    return {
        "baseline_pct": round(overall_b, 2),
        "candidate_pct": round(overall_c, 2),
        "holdout_baseline_pct": round(hold_b, 2),
        "holdout_candidate_pct": round(hold_c, 2),
        "only_baseline_correct": only_b,
        "only_candidate_correct": only_c,
        "p_value": mcnemar_exact_p(only_b, only_c),
        "per_benchmark_pct": per_bench(cand),
        "score_gate_adopted": adopted,
    }


def scale_attempts(directory: Path) -> list[dict]:
    base_rows = load_jsonl(directory / "base.jsonl")
    attempts = []
    for path in sorted(directory.glob("x*.jsonl")):
        rows = load_jsonl(path)
        short = score_gate(outcomes(base_rows, "base_short"), outcomes(rows, "lora_short"))
        single = score_gate(outcomes(base_rows, "base_single"), outcomes(rows, "lora_single"))
        swapped = shortcut_of(outcomes(base_rows, "base_swapped"), outcomes(rows, "lora_swapped"))
        scale = path.stem[1:]
        adopted = short["score_gate_adopted"] and not swapped["shortcut_detected"]
        reason = []
        if not short["score_gate_adopted"]:
            reason.append(
                f"shortlist val {short['baseline_pct']:.2f}% -> {short['candidate_pct']:.2f}%, "
                f"holdout {short['holdout_baseline_pct']:.2f}% -> {short['holdout_candidate_pct']:.2f}%"
            )
        if swapped["shortcut_detected"]:
            reason.append(
                f"swapped {swapped['baseline_pct']:.2f}% -> {swapped['candidate_pct']:.2f}% "
                f"(p = {swapped['p_value']:.3g}, projected p = {swapped['projected_p_value']:.3g})"
            )
        attempts.append(
            {
                "name": f"lora-v1-epoch-1-merge-x{scale}",
                "kind": "merge_scale",
                "split": "val",
                "settings": {
                    "source": "lora-v1 epoch 1 adapters",
                    "merge_scale": float(scale),
                    "retrained": False,
                },
                "shortlist": short,
                "single": {
                    "baseline_pct": single["baseline_pct"],
                    "candidate_pct": single["candidate_pct"],
                    "holdout_candidate_pct": single["holdout_candidate_pct"],
                },
                "swapped": swapped,
                "val_gate_adopted": adopted,
                "rejected_because": reason,
            }
        )
    return attempts


def tune_attempt(path: Path) -> dict:
    report = json.loads(path.read_text())
    tuning = report.get("tuning") or {}
    layer = tuning.get("layer_lora") or {}
    cfg = (tuning.get("finetune_config") or {}).get("layer") or {}
    iterations = []
    adopted_any = False
    for it in report.get("iterations") or []:
        shortcut = it.get("shortcut") or {}
        decision = it.get("decision")
        adopted_any = adopted_any or decision == "adopted"
        iterations.append(
            {
                "recipe_id": it.get("recipe_id"),
                "decision": decision,
                "reason": it.get("reason"),
                "exploration_before_pct": it.get("exploration_before_pct"),
                "exploration_after_pct": it.get("exploration_after_pct"),
                "holdout_before_pct": it.get("holdout_before_pct"),
                "holdout_after_pct": it.get("holdout_after_pct"),
                "shortcut_detected": bool(shortcut) and not shortcut.get("passed", True),
                "shortcut": shortcut or None,
                "val_accuracy_pct": it.get("val_accuracy_pct"),
            }
        )
    return {
        "name": path.parent.name,
        "kind": "layer_lora",
        "split": "val",
        "report": rel(path),
        "settings": {
            "layers": layer.get("layers"),
            "rank": layer.get("rank"),
            "alpha": layer.get("alpha"),
            "learning_rate": layer.get("learning_rate") or cfg.get("learning_rate"),
            "swapped_weight": cfg.get("swapped_weight"),
            "batch_size": layer.get("batch_size"),
            "epochs_configured": cfg.get("epochs"),
            "max_steps": cfg.get("max_steps"),
            "checkpoints_per_epoch": cfg.get("checkpoints_per_epoch"),
            "steps_completed": (
                (layer.get("epochs") or [{}])[-1].get("steps")
                if isinstance(layer.get("epochs"), list)
                else None
            ),
            "epoch_records": [
                {
                    "epoch": e.get("epoch"),
                    "steps": e.get("steps"),
                    "epoch_end": e.get("epoch_end"),
                    "mean_loss": e.get("mean_loss"),
                    "decision_accuracy_pct": e.get("decision_accuracy_pct"),
                    "verify_accuracy_pct": e.get("verify_accuracy_pct"),
                    "swapped_mean_penalty": e.get("swapped_mean_penalty"),
                    "swapped_active": e.get("swapped_active"),
                    "swapped_examples": e.get("swapped_examples"),
                    "seconds": e.get("seconds"),
                }
                for e in (layer.get("epochs") or [])
                if isinstance(e, dict)
            ],
            "train_samples": layer.get("train_samples"),
            "examples_per_epoch": layer.get("examples_per_epoch"),
            "seconds": layer.get("seconds"),
            "device": layer.get("device"),
            "merge_scales": tuning.get("merge_scales"),
        },
        "candidate": tuning.get("layer_lora_candidate"),
        "adopted_epoch": tuning.get("layer_lora_epoch"),
        "val_gate_adopted": bool(tuning.get("finetune_adopted")) or adopted_any,
        "iterations": iterations,
    }


def confirm_block(predictions: Path, reference: Path) -> dict:
    by_arm: dict[str, list[dict]] = {}
    for row in load_jsonl(reference):
        by_arm.setdefault(row["arm"], []).append(row)
    for row in load_jsonl(predictions):
        if row["arm"].startswith("lora_"):
            by_arm.setdefault(row["arm"], []).append(row)
    for proc in PROCEDURES:
        n = len(by_arm.get(f"lora_{proc}", []))
        if n != FINAL_PAIRS:
            raise SystemExit(f"lora_{proc}: {n} predictions, expected {FINAL_PAIRS}")

    def arm_outcomes(arm: str) -> dict:
        return {(r["benchmark"], r["sample_id"]): bool(r["correct"]) for r in by_arm[arm]}

    used = [f"lora_{p}" for p in PROCEDURES] + [
        f"{prefix}_{p}" for _, prefix, procs in REFERENCES for p in procs
    ]
    comparisons = []
    for name, prefix, procs in REFERENCES:
        for proc in procs:
            cmp = paired_compare(
                f"{prefix}_{proc}",
                f"lora_{proc}",
                arm_outcomes(f"{prefix}_{proc}"),
                arm_outcomes(f"lora_{proc}"),
            )
            cmp["procedure"] = proc
            cmp["reference_model"] = name
            comparisons.append(cmp)

    def find(prefix: str, proc: str) -> dict:
        return next(c for c in comparisons if c["baseline"] == f"{prefix}_{proc}")

    short_v1 = find("wsp", "short")
    worse = [
        proc
        for proc in ("single", "full")
        if find("wsp", proc)["p_value"] < 0.05 and find("wsp", proc)["macro_delta_pp"] < 0
    ]
    swapped = find("base", "swapped")
    return {
        "predictions": rel(predictions),
        "reference_predictions": rel(reference),
        "arms": {arm: summarize_arm(by_arm[arm]) for arm in used},
        "paired_comparisons": comparisons,
        "confirm_comparison_met": bool(short_v1["significant_improvement"] and not worse),
        "shortcut_detected": bool(swapped["p_value"] < 0.05 and swapped["macro_delta_pp"] > 0),
        "shortlist_vs_v1": short_v1,
        "worse_procedures": worse,
        "note": "The confirm split is the same 1,050 items the lora-v1 run already measured. "
        "It was not a fresh split, and it was scored once, after val selected the candidate.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale-dir", type=Path, default=ROOT / "data/cache/lora-v2/scale")
    ap.add_argument("--tune-report", type=Path, action="append", default=[])
    ap.add_argument("--confirm-predictions", type=Path)
    ap.add_argument("--reference-predictions", type=Path, default=ROOT / "reports/wsp-v2-predictions.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/lora-v2-report.json")
    args = ap.parse_args()

    attempts: list[dict] = []
    if args.scale_dir.is_dir() and (args.scale_dir / "base.jsonl").is_file():
        attempts.extend(scale_attempts(args.scale_dir))
    train_attempts = [tune_attempt(p) for p in args.tune_report]
    attempts.extend(train_attempts)

    adopted = [a for a in train_attempts if a["val_gate_adopted"]]
    scale_adopted = [a for a in attempts if a["kind"] == "merge_scale" and a["val_gate_adopted"]]
    val_gate_adopted = bool(adopted or scale_adopted)
    confirm = None
    confirm_met = False
    confirm_shortcut = False
    if args.confirm_predictions:
        if not val_gate_adopted:
            raise SystemExit("confirm predictions were passed but val adopted no candidate")
        confirm = confirm_block(args.confirm_predictions, args.reference_predictions)
        confirm_met = confirm["confirm_comparison_met"]
        confirm_shortcut = confirm["shortcut_detected"]

    # The blocking shortcut is the one on the candidate val would publish. Failed cheap scales
    # stay in attempts either way.
    chosen = adopted[-1]["candidate"] if adopted else (scale_adopted[-1]["name"] if scale_adopted else None)
    if confirm is not None:
        shortcut_detected = confirm_shortcut
    elif adopted:
        shortcut_detected = any(it["shortcut_detected"] for it in adopted[-1]["iterations"] if it["decision"] == "adopted")
    elif scale_adopted:
        shortcut_detected = False
    else:
        shortcut_detected = any(
            a["kind"] == "merge_scale" and a["swapped"]["shortcut_detected"] for a in attempts
        ) or any(
            it["shortcut_detected"]
            for a in train_attempts
            for it in a["iterations"]
        )

    published = bool(val_gate_adopted and not shortcut_detected and confirm_met)
    reasons: list[str] = []
    if not val_gate_adopted:
        reasons.append(
            "no checkpoint passed the val gate (a higher shortlist score, holdout not below the "
            "base, and swapped-instruction accuracy not significantly above the base)"
        )
    if shortcut_detected:
        reasons.append(
            "shortcut check: swapped-instruction accuracy was significantly above the base, "
            "so part of the gain does not depend on the instruction"
        )
    if val_gate_adopted and not confirm_met:
        if confirm is None:
            reasons.append("confirm was not run")
        else:
            short = confirm["shortlist_vs_v1"]
            reasons.append(
                f"Shortlist vs current v1: {short['macro_delta_pp']:+.2f} pp, "
                f"p = {short['p_value']:.4f} (needs a significant gain)"
            )
            for proc in confirm["worse_procedures"]:
                row = next(c for c in confirm["paired_comparisons"] if c["procedure"] == proc and c["baseline"].startswith("wsp_"))
                reasons.append(
                    f"{proc} vs current v1: {row['macro_delta_pp']:+.2f} pp, p = {row['p_value']:.4f} "
                    "(significantly worse)"
                )
    if published:
        reasons.append("val gate adopted the checkpoint, the shortcut check passed, and confirm met the comparison rule")

    report = {
        "schema_version": "sicu-lora-report/2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "lora-v2",
        "public_name": "computer-use-2b-v1",
        "note": "v2 is the experiment number only. It is not a model name and not a new repository.",
        "confirm_split_already_seen_by": "reports/lora-v1-report.json",
        "data": "fit-role train samples of reports/split-manifest-v2.json; UI-Vision, VenusBench-GD "
        "and OmniAct are never trained on",
        "selection": {
            "rule": "val only, with the existing holdout gate and the swapped-instruction check; "
            "confirm is scored once after a candidate is adopted",
            "chosen": chosen,
            "val_gate_adopted": val_gate_adopted,
        },
        "attempts": attempts,
        "publish": {
            "rule": "publish only if the val gate adopted the checkpoint, swapped-instruction "
            "accuracy is not significantly above the base, confirm Shortlist is significantly "
            "better than the current v1 (p < 0.05), and neither other procedure is significantly worse",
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
    print(f"wrote {args.out}")
    print(
        f"publish: adopted={val_gate_adopted} shortcut={shortcut_detected} "
        f"confirm={confirm_met} published={published}"
    )
    for a in attempts:
        if a["kind"] == "merge_scale":
            s, w = a["shortlist"], a["swapped"]
            print(
                f"{a['name']}: short {s['baseline_pct']}->{s['candidate_pct']} "
                f"holdout {s['holdout_baseline_pct']}->{s['holdout_candidate_pct']} "
                f"swapped {w['baseline_pct']}->{w['candidate_pct']} "
                f"adopted={a['val_gate_adopted']}"
            )
        else:
            print(f"{a['name']}: val_gate_adopted={a['val_gate_adopted']} candidate={a['candidate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
