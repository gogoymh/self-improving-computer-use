#!/usr/bin/env python3
"""Summarize matched visual-pointer predictions and apply the release gates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from build_v2_report import mcnemar_exact_p, sha256_file as file_hash

PROCEDURES = ("single", "short", "full")
VAL_MODELS = ("base", "public", "vlx", "lora", "wsp")
CONFIRM_MODELS = ("public", "vlx", "lora", "wsp")
HOLDOUT = {"UiVision", "VenusBenchGd", "OmniAct"}
SOURCE_BOX_BENCHMARKS = {
    "ScreenSpotV2", "ScreenSpotPro", "OSWorldG", "MultimodalMind2Web", "UiVision", "VenusBenchGd"
}
ALPHA = 0.05


def read_predictions(path, expected, models, swapped=False):
    arms = {
        f"{model}_{procedure}"
        for model in models
        for procedure in (PROCEDURES + (("swapped",) if swapped and model in {"base", "lora", "wsp"} else ()))
    }
    data = {arm: {} for arm in arms}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["benchmark"], row["sample_id"])
            arm = row["arm"]
            if arm not in data or key not in expected or key in data[arm]:
                raise ValueError(f"{path}: unexpected or duplicate prediction for {arm}, {key}")
            if row["localization"]["center_in_target"] is None:
                raise ValueError(f"{path}: missing source target box for {arm}, {key}")
            data[arm][key] = row
    for arm, rows in data.items():
        if rows.keys() != expected:
            raise ValueError(f"{path}: {arm} has {len(rows)} rows, expected {len(expected)}")
    return dict(sorted(data.items()))


def hit(row):
    return row["localization"]["center_in_target"]


def summarize(rows):
    benchmarks = defaultdict(list)
    for (benchmark, _), row in rows.items():
        benchmarks[benchmark].append(row)
    metrics = {}
    for benchmark, items in sorted(benchmarks.items()):
        n = len(items)
        correct = sum(row["correct"] for row in items)
        center_hits = sum(hit(row) for row in items)
        metrics[benchmark] = {
            "n": n,
            "correct": correct,
            "accuracy_pct": 100 * correct / n,
            "center_hits": center_hits,
            "center_in_target_pct": 100 * center_hits / n,
            "mean_latency_ms": mean(row["latency_ms"] for row in items),
            "median_latency_ms": median(row["latency_ms"] for row in items),
            "mean_forward_passes": mean(row["forward_passes"] for row in items),
        }
    return {
        "benchmarks": metrics,
        "macro_accuracy_pct": mean(m["accuracy_pct"] for m in metrics.values()),
        "macro_center_in_target_pct": mean(
            metrics[b]["center_in_target_pct"] for b in sorted(SOURCE_BOX_BENCHMARKS)
        ),
        "holdout_accuracy_pct": mean(metrics[b]["accuracy_pct"] for b in sorted(HOLDOUT)),
        "selection_accuracy_pct": mean(
            m["accuracy_pct"] for b, m in metrics.items() if b not in HOLDOUT
        ),
        "mean_latency_ms": mean(r["latency_ms"] for r in rows.values()),
        "median_latency_ms": median(r["latency_ms"] for r in rows.values()),
        "mean_forward_passes": mean(r["forward_passes"] for r in rows.values()),
    }


def compare(reference, candidate, metric, projected_n=None):
    losses = sum(metric(row) and not metric(candidate[k]) for k, row in reference.items())
    gains = sum(not metric(row) and metric(candidate[k]) for k, row in reference.items())
    n = len(reference)
    stats = {
        "pairs": n,
        "gains": gains,
        "losses": losses,
        "delta_pp": (gains - losses) * 100 / n,
        "p_value": mcnemar_exact_p(losses, gains),
    }
    if projected_n:
        factor = projected_n / n
        stats["projected_pairs"] = projected_n
        stats["projected_p_value"] = mcnemar_exact_p(
            int(losses * factor + 0.5), int(gains * factor + 0.5)
        )
    return stats


def regressed(result):
    return result["losses"] > result["gains"] and result["p_value"] < ALPHA


def coordinate_comparisons(data):
    def source_boxes(arm):
        return {key: row for key, row in data[arm].items() if key[0] in SOURCE_BOX_BENCHMARKS}

    return {
        procedure: compare(
            source_boxes(f"public_{procedure}"), source_boxes(f"wsp_{procedure}"), hit
        )
        for procedure in PROCEDURES
    }


def val_gate(data, summary, confirm_n):
    base = summary["base_short"]
    candidate = summary["wsp_short"]
    paired = compare(data["base_short"], data["wsp_short"], lambda row: row["correct"])
    swapped = compare(
        data["base_swapped"], data["wsp_swapped"], lambda row: row["correct"], confirm_n
    )
    coordinates = coordinate_comparisons(data)
    checks = {
        "val_shortlist_gain": candidate["macro_accuracy_pct"] > base["macro_accuracy_pct"]
        and paired["gains"] > paired["losses"],
        "val_holdout_preserved": candidate["holdout_accuracy_pct"] >= base["holdout_accuracy_pct"],
        "swapped_shortcut_check": swapped["gains"] <= swapped["losses"]
        or min(swapped["p_value"], swapped["projected_p_value"]) >= ALPHA,
        "val_center_metric": not any(map(regressed, coordinates.values())),
    }
    return {
        "checks": checks,
        "adopted": all(checks.values()),
        "shortlist_vs_base": paired,
        "accuracy_vs_public_v1": accuracy_comparisons(data, "public", "wsp"),
        "swapped_vs_base": swapped,
        "center_in_target_vs_public_v1": coordinates,
    }


def confirm_gate(data):
    correct = accuracy_comparisons(data, "public", "wsp")
    coordinates = coordinate_comparisons(data)
    checks = {
        "shortlist_gain": correct["short"]["gains"] > correct["short"]["losses"]
        and correct["short"]["p_value"] < ALPHA,
        "single_and_full_preserved": not any(regressed(correct[p]) for p in ("single", "full")),
        "confirm_center_metric": not any(map(regressed, coordinates.values())),
    }
    return {
        "checks": checks,
        "eligible": all(checks.values()),
        "accuracy_vs_public_v1": correct,
        "center_in_target_vs_public_v1": coordinates,
    }


def accuracy_comparisons(data, reference, candidate):
    return {
        procedure: compare(
            data[f"{reference}_{procedure}"], data[f"{candidate}_{procedure}"],
            lambda row: row["correct"],
        )
        for procedure in PROCEDURES
    }


def sample_keys(rows):
    return {(row["benchmark"], row["sample_id"]) for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("reports/split-manifest-v2.json"))
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--val-decision", type=Path, help="frozen report written before confirm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    val_keys = sample_keys(row for row in manifest["tuning"] if row["role"] in {"select", "gate"})
    confirm_keys = sample_keys(manifest["confirm"])
    data = read_predictions(args.val, val_keys, VAL_MODELS, swapped=True)
    val = {arm: summarize(rows) for arm, rows in data.items()}
    decision = val_gate(data, val, len(confirm_keys))
    report = {
        "schema_version": "sicu-visual-pointer-report/1",
        "provenance": json.loads(args.provenance.read_text()),
        "split_manifest_sha256": file_hash(args.manifest),
        "val_predictions_sha256": file_hash(args.val),
        "source_box_benchmarks": sorted(SOURCE_BOX_BENCHMARKS),
        "val": val,
        "val_ablation": {
            "lora_vs_nano": accuracy_comparisons(data, "base", "lora"),
            "pointer_vs_lora": accuracy_comparisons(data, "lora", "wsp"),
        },
        "val_decision": decision,
        "confirm": None,
        "decision": "awaiting_confirm" if decision["adopted"] else "retain_public_v1",
    }
    if args.confirm:
        if not (decision["adopted"] and args.val_decision):
            parser.error("confirm requires a frozen, passing val decision")
        if json.loads(args.val_decision.read_text()) != report:
            parser.error("val data, provenance or criteria differ from the frozen decision")
        confirmation = read_predictions(args.confirm, confirm_keys, CONFIRM_MODELS)
        result = confirm_gate(confirmation)
        report.update(
            confirm={arm: summarize(rows) for arm, rows in confirmation.items()},
            confirm_predictions_sha256=file_hash(args.confirm),
            confirm_decision=result,
            confirm_pointer_vs_lora=accuracy_comparisons(confirmation, "lora", "wsp"),
            decision="eligible_for_packaging" if result["eligible"] else "retain_public_v1",
        )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["decision"])


if __name__ == "__main__":
    main()
