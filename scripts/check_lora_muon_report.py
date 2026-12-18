#!/usr/bin/env python3
"""Check the Muon comparison against the recorded val predictions and README."""

import hashlib
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

from build_v2_report import mcnemar_exact_p


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def key(row):
    return row["benchmark"], row["sample_id"]


def check_checkpoint(predictions, label, step, judgment, holdout):
    shortlist = predictions[label + "_short"]
    swapped = predictions[label + "_swapped"]
    rows = [*shortlist.values(), *swapped.values()]
    assert all(row["step"] == step for row in rows), label
    assert len({row["checkpoint_sha256"] for row in rows}) == 1, label
    for key_, arm, samples in (
        ("val_pct", shortlist, shortlist),
        ("holdout_pct", shortlist, holdout),
        ("val_baseline_pct", predictions["base_short"], shortlist),
        ("holdout_baseline_pct", predictions["base_short"], holdout),
    ):
        assert isclose(judgment[key_], 100 * sum(arm[k]["correct"] for k in samples) / len(samples)), label
    shortcut = judgment["shortcut"]
    base_swapped = predictions["base_swapped"]
    assert isclose(shortcut["candidate_pct"], 100 * sum(row["correct"] for row in swapped.values()) / len(swapped)), label
    base_only = sum(base_swapped[k]["correct"] and not swapped[k]["correct"] for k in swapped)
    candidate_only = sum(swapped[k]["correct"] and not base_swapped[k]["correct"] for k in swapped)
    assert (base_only, candidate_only) == (shortcut["only_baseline_correct"], shortcut["only_candidate_correct"]), label
    assert isclose(shortcut["p_value"], mcnemar_exact_p(base_only, candidate_only)), label


def readme_row(name, checkpoint, loss, seconds, peak_bytes):
    return (
        f"| {name} | {checkpoint['step']} | {checkpoint['val_pct']:.2f} | "
        f"{checkpoint['holdout_pct']:.2f} | {checkpoint['shortcut']['candidate_pct']:.2f} | "
        f"{loss:.4f} | {seconds:.0f} | {peak_bytes / 2**30:.2f} |"
    )


def main():
    report = json.loads((REPORTS / "lora-muon-report.json").read_text())
    manifest_bytes = (REPORTS / "split-manifest-v2.json").read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == report["conditions"]["split_manifest_sha256"]
    manifest = json.loads(manifest_bytes)
    val = {key(row) for row in manifest["tuning"] if row["role"] in {"select", "gate"}}
    holdout = {key(row) for row in manifest["tuning"] if row["role"] == "gate"}
    predictions = defaultdict(dict)
    with (REPORTS / "lora-muon-predictions.jsonl").open() as lines:
        for line in lines:
            row = json.loads(line)
            arm = predictions[row["arm"]]
            assert row["split"] == "val" and key(row) not in arm, row
            arm[key(row)] = row
    assert all(arm.keys() == val for arm in predictions.values())

    adamw = report["adamw"]
    trial_rates = {trial["learning_rate"] for trial in report["muon_trials"]}
    assert len(trial_rates) == report["search"]["muon_learning_rate_trials"] >= 3
    for trial in report["muon_trials"]:
        check_checkpoint(predictions, f"muon_{trial['name']}_s30", 30, trial["iterations"][0], holdout)
    muon = report["muon_full"]
    eligible_trials = [
        trial for trial in report["muon_trials"] if trial["iterations"][0]["shortcut"]["passed"]
    ] or report["muon_trials"]
    winning_trial = max(
        eligible_trials,
        key=lambda trial: (trial["iterations"][0]["val_pct"], trial["iterations"][0]["holdout_pct"]),
    )
    assert report["search"]["chosen_trial"] == winning_trial["name"] == muon["name"]
    assert muon["learning_rate"] == winning_trial["learning_rate"]
    assert [it["step"] for it in muon["iterations"]] == [30, 60, 90]
    for it in muon["iterations"]:
        check_checkpoint(predictions, f"muon_{muon['name']}_s{it['step']}", it["step"], it, holdout)
    check_checkpoint(predictions, "adamw", adamw["steps"], adamw["val_checkpoint"], holdout)

    steps = muon["step_metrics"]
    assert [row["step"] for row in steps] == list(range(1, 91))
    assert all(row["peak_bytes"] >= row["footprint_bytes"] for row in steps)
    for record in muon["epoch_records"]:
        point = steps[record["steps"] - 1]
        assert isclose(record["mean_loss"], point["loss_mean"])
        assert isclose(record["seconds"], point["seconds"])
    assert report["publish"]["val_gate_adopted"] == any(
        it["decision"] == "adopted" for it in muon["iterations"]
    )
    if not report["publish"]["val_gate_adopted"]:
        assert report["confirm"] is None and not report["publish"]["published"]

    readme = (ROOT / "README.md").read_text().splitlines()
    assert readme_row("AdamW", adamw["val_checkpoint"], adamw["final_loss_mean"],
                      adamw["train_seconds"], adamw["peak_bytes"]) in readme
    assert readme_row("Muon", muon["iterations"][-1], steps[-1]["loss_mean"],
                      muon["train_seconds"], muon["peak_bytes"]) in readme
    print("Muon and AdamW report values agree with the paired val predictions and README table.")


if __name__ == "__main__":
    main()
