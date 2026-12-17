#!/usr/bin/env python3
"""Aggregate reports/wsp-v2-predictions.jsonl, v1 val ablation, BF16 audit,
iteration log, and checkpoint hashes into reports/wsp-v2-report.json.

After an arm is added to the predictions (`sicu confirm_eval` resumes per arm), rebuild with
`--refresh-from reports/wsp-v2-report.json`: arms, paired tests and targets are recomputed from the
predictions, every other section is kept from that report, and the run stops if any arm that was
already in it changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HOLDOUT = ["UiVision", "VenusBenchGd", "OmniAct"]
EXPLORATION = ["ScreenSpotV2", "ScreenSpotPro", "OSWorldG", "MultimodalMind2Web"]


def wilson_95_pct(correct: int, total: int) -> tuple[float, float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    p = correct / total
    z2 = z * z
    center = p + z2 / (2.0 * total)
    spread = z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total))
    scale = 100.0 / (1.0 + z2 / total)
    return (max(0.0, (center - spread) * scale), min(100.0, (center + spread) * scale))


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    d = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(d + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_compare(name_a: str, name_b: str, a_map: dict, b_map: dict) -> dict[str, Any]:
    keys = sorted(set(a_map.keys()) & set(b_map.keys()))
    only_a = sum(1 for k in keys if a_map[k] and not b_map[k])
    only_b = sum(1 for k in keys if b_map[k] and not a_map[k])
    p = mcnemar_exact_p(only_a, only_b)
    benches = sorted({k[0] for k in keys})
    mac_a = sum(
        sum(a_map[k] for k in keys if k[0] == b) / sum(1 for k in keys if k[0] == b)
        for b in benches
    ) / len(benches)
    mac_b = sum(
        sum(b_map[k] for k in keys if k[0] == b) / sum(1 for k in keys if k[0] == b)
        for b in benches
    ) / len(benches)
    verdict = (
        "statistically significant improvement"
        if (p < 0.05 and only_b > only_a)
        else ("statistically significant regression" if p < 0.05 else "no statistically significant difference")
    )
    return {
        "baseline": name_a,
        "candidate": name_b,
        "pairs": len(keys),
        "only_baseline_correct": only_a,
        "only_candidate_correct": only_b,
        "macro_baseline_pct": round(mac_a * 100.0, 3),
        "macro_candidate_pct": round(mac_b * 100.0, 3),
        "macro_delta_pp": round((mac_b - mac_a) * 100.0, 3),
        "p_value": p,
        "significant_improvement": bool(p < 0.05 and only_b > only_a),
        "verdict": verdict,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hashes(dir_path: Path) -> dict[str, str]:
    out = {}
    for fname in ("model.safetensors", "readout.safetensors", "pointer.safetensors", "decision_config.json"):
        p = dir_path / fname
        if p.is_file():
            out[fname] = sha256_file(p)
    return out


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_bench[r["benchmark"]].append(r)

    per_bench = {}
    for b, items in sorted(by_bench.items()):
        n = len(items)
        c = sum(1 for x in items if x["correct"])
        lo, hi = wilson_95_pct(c, n) or (0.0, 0.0)
        per_bench[b] = {
            "sample_count": n,
            "correct_count": c,
            "accuracy_pct": round(100.0 * c / n, 3),
            "wilson_low_pct": round(lo, 3),
            "wilson_high_pct": round(hi, 3),
            "avg_forward_passes": round(sum(x["forward_passes"] for x in items) / n, 3),
            "avg_latency_ms": round(sum(x["latency_ms"] for x in items) / n, 2),
        }

    benches = sorted(per_bench.keys())
    n_tot = len(rows)
    c_tot = sum(1 for x in rows if x["correct"])
    lo, hi = wilson_95_pct(c_tot, n_tot) or (0.0, 0.0)
    macro_overall = sum(per_bench[b]["accuracy_pct"] for b in benches) / len(benches)
    exp_b = [b for b in benches if b in EXPLORATION]
    hold_b = [b for b in benches if b in HOLDOUT]
    macro_exp = sum(per_bench[b]["accuracy_pct"] for b in exp_b) / len(exp_b) if exp_b else None
    macro_hold = sum(per_bench[b]["accuracy_pct"] for b in hold_b) / len(hold_b) if hold_b else None

    return {
        "sample_count": n_tot,
        "correct_count": c_tot,
        "micro_accuracy_pct": round(100.0 * c_tot / n_tot, 3),
        "macro_overall_pct": round(macro_overall, 3),
        "macro_exploration_pct": round(macro_exp, 3) if macro_exp is not None else None,
        "macro_holdout_pct": round(macro_hold, 3) if macro_hold is not None else None,
        "wilson_low_pct": round(lo, 3),
        "wilson_high_pct": round(hi, 3),
        "avg_forward_passes": round(sum(x["forward_passes"] for x in rows) / n_tot, 3),
        "avg_latency_ms": round(sum(x["latency_ms"] for x in rows) / n_tot, 2),
        "benchmarks": per_bench,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="reports/wsp-v2-predictions.jsonl")
    ap.add_argument(
        "--refresh-from",
        default=None,
        help="An existing report: keep its sections that do not come from the predictions "
        "(ablation, iterations, tuning, audits, checkpoint hashes); then the inputs below are not needed.",
    )
    ap.add_argument("--ablation-dir")
    ap.add_argument("--iterations-json")
    ap.add_argument("--shortlist-tuning-json")
    ap.add_argument("--base-model-dir")
    # The first v1 weights (norm-channel edit) were replaced on 2026-12-17; their files are in the Hub
    # history of preconquer/computer-use-2b-v1. artifacts/v1 now holds the v2 (pointer) package.
    ap.add_argument("--v1-model-dir")
    ap.add_argument("--v2-model-dir", default="artifacts/v1")
    ap.add_argument("--vlx-model-dir")
    ap.add_argument("--output", default="reports/wsp-v2-report.json")
    ap.add_argument(
        "--apply-check",
        default=None,
        help="JSON written by wsp_apply. Supplies the post-dtype tensor deltas. "
        "The historical v1 channel counts are not filled in from memory.",
    )
    ap.add_argument("--v1-bf16-audit", default=None, help="JSON with the v1 norm-weight channels left after BF16 saving")
    ap.add_argument("--v2-val", nargs=2, action="append", metavar=("NAME", "SUMMARY_JSON"),
                    help="A bench_eval summary of the frozen v2 settings on val; repeatable")
    args = ap.parse_args()
    previous = json.loads(Path(args.refresh_from).read_text(encoding="utf-8")) if args.refresh_from else None
    if previous is None:
        missing = [f"--{n.replace('_', '-')}" for n in
                   ("ablation_dir", "iterations_json", "shortlist_tuning_json", "base_model_dir",
                    "v1_model_dir", "vlx_model_dir") if getattr(args, n) is None]
        if missing:
            ap.error(f"{', '.join(missing)} required without --refresh-from")

    preds = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in preds:
        by_arm[r["arm"]].append(r)

    arms_summary = {arm: summarize_arm(rows) for arm, rows in sorted(by_arm.items())}
    if previous is not None:
        changed = [arm for arm, old in previous.get("arms", {}).items() if arms_summary.get(arm) != old]
        if changed:
            raise SystemExit(f"arms already in {args.refresh_from} changed: {', '.join(changed)}; "
                             "the predictions of recorded arms must stay as they were")
        added = sorted(set(arms_summary) - set(previous.get("arms", {})))
        print(f"refresh: {len(arms_summary) - len(added)} arms unchanged, added: {', '.join(added) or 'none'}")

    def outcome_map(arm: str) -> dict[tuple[str, str], bool]:
        return {(r["benchmark"], r["sample_id"]): bool(r["correct"]) for r in by_arm.get(arm, [])}

    pairs_to_test = [
        ("base_single", "wsp_single"),
        ("v1_single", "wsp_single"),
        ("base_single", "v1_single"),
        ("vlx_single", "wsp_single"),
        ("base_short", "wsp_short"),
        ("v1_full", "wsp_short"),
        ("wsp_full", "wsp_short"),
        ("vlx_short", "wsp_short"),
        ("base_swapped", "wsp_swapped"),
        ("base_full", "v1_full"),
        ("base_full", "wsp_full"),
        ("v1_full", "wsp_full"),
        ("vlx_full", "wsp_full"),
        ("vlx_full", "base_full"),
    ]
    comparisons = [
        paired_compare(a, b, outcome_map(a), outcome_map(b))
        for a, b in pairs_to_test
        if a in by_arm and b in by_arm
    ]

    # Load v1 val ablation
    v1_ablation = {}
    for cell in (("base_single", "v1_single", "base_full", "v1_full") if previous is None else ()):
        p = Path(args.ablation_dir) / f"{cell}.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            v1_ablation[cell] = {
                "overall_evaluated_avg_pct": d.get("overall_evaluated_avg_pct"),
                "exploration_avg_pct": d.get("exploration_avg_pct"),
                "holdout_avg_pct": d.get("holdout_avg_pct"),
                "avg_latency_ms": d.get("avg_latency_ms"),
                "preprocessing_mode": d.get("preprocessing_mode"),
                "benchmarks": {
                    b["benchmark"]: {
                        "correct": b["correct_count"],
                        "total": b["sample_count"],
                        "accuracy_pct": b["accuracy_pct"],
                        "avg_latency_ms": b["avg_latency_ms"],
                    }
                    for b in d.get("benchmarks", [])
                },
            }

    # Frozen v2 settings measured on val before the confirm run (same harness).
    v2_val = {}
    for name, rel in (args.v2_val or []):
        d = json.loads(Path(rel).read_text(encoding="utf-8"))
        v2_val[name] = {
            "overall_evaluated_avg_pct": d.get("overall_evaluated_avg_pct"),
            "holdout_avg_pct": d.get("holdout_avg_pct"),
            "avg_latency_ms": d.get("avg_latency_ms"),
            "preprocessing_mode": d.get("preprocessing_mode"),
        }

    # Per-benchmark paired tests for the weights-only comparison.
    per_bench_pairs = {}
    for a, b in (("base_single", "wsp_single"), ("v1_single", "wsp_single"), ("base_short", "wsp_short")):
        if a in by_arm and b in by_arm:
            am, bm = outcome_map(a), outcome_map(b)
            per_bench_pairs[f"{b}_vs_{a}"] = {
                bench: paired_compare(
                    a, b,
                    {k: v for k, v in am.items() if k[0] == bench},
                    {k: v for k, v in bm.items() if k[0] == bench},
                )
                for bench in sorted({k[0] for k in am})
            }

    def macro(arm: str) -> float | None:
        a = arms_summary.get(arm)
        return a["macro_overall_pct"] if a else None

    def holdout_delta(a: str, b: str) -> float | None:
        if a not in arms_summary or b not in arms_summary:
            return None
        pa, pb = arms_summary[a]["benchmarks"], arms_summary[b]["benchmarks"]
        return round(sum(pb[h]["accuracy_pct"] - pa[h]["accuracy_pct"] for h in HOLDOUT) / len(HOLDOUT), 3)

    def ratio(a: str, b: str, key: str) -> float | None:
        if a not in arms_summary or b not in arms_summary:
            return None
        return round(arms_summary[a][key] / arms_summary[b][key], 4)

    heur = {
        arm: {b: v["accuracy_pct"] for b, v in arms_summary[arm]["benchmarks"].items()}
        for arm in ("heur_smallest", "heur_largest")
        if arm in arms_summary
    }
    targets = {
        "note": "Targets set before the confirm run. Met or not, the numbers are reported as measured.",
        "wsp_single_minus_base_single_pp": None if macro("wsp_single") is None else round(macro("wsp_single") - macro("base_single"), 3),
        "wsp_single_minus_v1_single_pp": None if macro("wsp_single") is None else round(macro("wsp_single") - macro("v1_single"), 3),
        "wsp_short_minus_v1_full_pp": None if macro("wsp_short") is None else round(macro("wsp_short") - macro("v1_full"), 3),
        "wsp_swapped_minus_base_swapped_pp": None if "wsp_swapped" not in arms_summary else round(
            arms_summary["wsp_swapped"]["micro_accuracy_pct"] - arms_summary["base_swapped"]["micro_accuracy_pct"], 3),
        "box_size_heuristic_max_pct": max((v for d in heur.values() for v in d.values()), default=None),
        "holdout_wsp_single_minus_base_single_pp": holdout_delta("base_single", "wsp_single"),
        "wsp_short_over_wsp_full_latency": ratio("wsp_short", "wsp_full", "avg_latency_ms"),
        "wsp_short_avg_passes": arms_summary.get("wsp_short", {}).get("avg_forward_passes"),
        "wsp_short_minus_wsp_full_micro_pp": None if "wsp_short" not in arms_summary else round(
            arms_summary["wsp_short"]["micro_accuracy_pct"] - arms_summary["wsp_full"]["micro_accuracy_pct"], 3),
    }

    if previous is None:
        iterations = json.loads(Path(args.iterations_json).read_text(encoding="utf-8"))
        shortlist_tuning = json.loads(Path(args.shortlist_tuning_json).read_text(encoding="utf-8"))

    run_notes = {
        "interleaved": "every arm except vlx_full ran once on 2026-12-16, models interleaved per 64-sample chunk on one Apple M5 Max (Metal)",
        "vlx_full": "added on 2026-12-17 on the same machine and split with the same full settings; resumed per arm, so no recorded prediction was rerun",
    }
    if previous is not None:
        report = dict(previous)
        report.update({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "arm_run_notes": run_notes,
            "targets_check": targets,
            "per_benchmark_paired": per_bench_pairs,
            "arms": arms_summary,
            "paired_comparisons": comparisons,
        })
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")
        return

    report = {
        "schema_version": "wsp-experiment-report/2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_manifest_path": "reports/split-manifest-v2.json",
        "predictions_path": args.predictions,
        "recipe_path": "recipes/wsp-v2-recipe.json",
        "dtype_rounding_audit": (
            json.loads(Path(args.apply_check).read_text(encoding="utf-8")).get("tensor_deltas")
            if args.apply_check
            else None
        ),
        "task": "multiple-choice candidate selection over each sample's candidate boxes; not each benchmark's official metric",
        "arm_definitions": {
            "single": "one forward pass over the Set-of-Marks screenshot",
            "full": "zoom verification of every visual candidate (one yes/no pass per candidate, early exit off), fused with the full-screen pass (zoom_w=0.75)",
            "short": "the new shortlist: candidates verified in Stage-1 order until no unverified one can win with a verify margin of 0.75, at most 8, fused with zoom_w=0.70; chosen on val",
            "swapped": "single pass with each sample's instruction replaced by another sample's of the same benchmark (prior / shortcut probe)",
            "heur_smallest / heur_largest": "always pick the smallest / largest candidate box, no model",
        },
        "v1_bf16_rounding_audit": (
            json.loads(Path(args.v1_bf16_audit).read_text(encoding="utf-8")) if args.v1_bf16_audit else None
        ),
        "v1_val_ablation": v1_ablation,
        "v2_frozen_settings_on_val": v2_val,
        "targets_check": targets,
        "per_benchmark_paired": per_bench_pairs,
        "shortlist_val_tuning": shortlist_tuning,
        "iterations": iterations,
        "checkpoint_hashes": {
            "base": checkpoint_hashes(Path(args.base_model_dir)),
            "v1": checkpoint_hashes(Path(args.v1_model_dir)),
            "v2": checkpoint_hashes(Path(args.v2_model_dir)),
            "vlx": checkpoint_hashes(Path(args.vlx_model_dir)),
        },
        "arm_run_notes": run_notes,
        "arms": arms_summary,
        "paired_comparisons": comparisons,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
