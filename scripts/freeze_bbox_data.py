"""Seal the eligible reserve and training data before fitting any primary model."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from bbox_development import lines, rows
from bbox_power import plan
from bbox_frozen import indexed
from run_bbox_blind import atomic_new, sha


def power_for(cache, report, prediction_file):
    dev = rows(cache / "dev-private.jsonl")
    pool = rows(cache / "test-pool-private.jsonl")
    truth = indexed((report / "dev-truth.jsonl").read_bytes())
    if {r["id"] for r in dev} != truth.keys():
        raise ValueError("development truth changed")

    def outcomes(path):
        result = {}
        records = indexed(path.read_bytes())
        if records.keys() != truth.keys():
            raise ValueError("incomplete development power inputs")
        for key, row in records.items():
            x1, y1, x2, y2 = truth[key]["bbox_px"]
            p = row["click_px"]
            result[key] = bool(
                row["candidates"] and not row["error"] and p and x1 <= p[0] <= x2 and y1 <= p[1] <= y2
            )
        return result

    return plan(
        {r["id"]: r["cluster"] for r in dev},
        outcomes(prediction_file),
        outcomes(cache / "diagnostics/tile/predictions.jsonl"),
        pool,
    )


def main(cache, report):
    dev = rows(cache / "dev-private.jsonl")
    test = rows(cache / "test-pool-private.jsonl")
    power = power_for(cache, report, cache / "diagnostics/tuned/predictions.jsonl")
    history = json.loads((cache / "history.json").read_bytes())
    for split in ("dev", "test"):
        for r in rows(Path("reports/wcd87") / (split + ".jsonl")):
            history["ids"].append(r["id"])
            history["raw"].append(r["source_sha256"])
            history["pixels"][r["rgb_sha256"]] = [r["aspect"], int(r["dhash"], 16)]
    atomic_new(
        report / "historical-inventory.json.gz",
        gzip.compress(json.dumps(history, sort_keys=True).encode(), mtime=0),
    )
    catalogs = {}
    train = rows(cache / "training/identities.jsonl")
    fields = ("id", "source_sha256", "rgb_sha256", "dhash", "aspect", "site")
    for split, data in [("train", train), ("dev", dev), ("test", test)]:
        body = lines(
            [
                dict(
                    {k: r[k] for k in fields},
                    template=r.get("template"),
                    source_id=r.get("source_id", r["id"]),
                    split=split,
                )
                for r in data
            ]
        )
        atomic_new(report / f"{split}-identities.jsonl", body)
        catalogs[split] = sha(report / f"{split}-identities.jsonl")
    lock = dict(
        identity_sha256=catalogs,
        history_sha256=sha(report / "historical-inventory.json.gz"),
        counts=dict(train=len(train), dev=len(dev), test=len(test)),
        power=power,
        dev_truth_sha256=sha(report / "dev-truth.jsonl"),
        reserve_sha256=sha(cache / "test-pool-private.jsonl"),
        private_dev_sha256=sha(cache / "dev-private.jsonl"),
        archive=str(cache),
        training_inputs={a: sha(cache / "training" / (a + ".json")) for a in "ABCD"},
        supply_audit_sha256=sha(report / "power-supply-audit.json"),
        supply_protocol_sha256=sha(report / "power-supplement.json"),
        admission_sha256=sha(cache / "evaluation-pool/admission.json"),
        site_review_sha256=sha(report / "supplemental-headers.json"),
        review_sha256=sha(report / "background-decisions.json"),
        candidate_review_sha256=sha(cache / "review/candidates.json"),
        random_sample_sha256=sha(cache / "training/review-sample.json"),
        partition_sha256=sha(cache / "partition-audit.json"),
        sources_sha256=sha(report / "source-audit.json"),
    )
    atomic_new(
        report / "data-lock.json",
        json.dumps(lock, sort_keys=True, indent=2).encode() + b"\n",
    )


def fix_test_size(cache, report, selected):
    data = json.loads((report / "data-lock.json").read_bytes())
    pool_path = cache / "test-pool-private.jsonl"
    if sha(pool_path) != data["reserve_sha256"]:
        raise ValueError("test reserve changed after training")
    measured = report / "development" / f"{selected[0]}-{selected[1]}.jsonl"
    power = power_for(cache, report, measured)
    test = rows(pool_path)[: power["frozen_screens"]]
    inputs = [dict(id=r["id"], instruction=r["instruction"], png_sha256=r["png_sha256"]) for r in test]
    answers = [
        dict(
            id=r["id"],
            cluster=r["cluster"],
            role=r["role"],
            width=r["width"],
            height=r["height"],
            bbox_px=[v * n for v, n in zip(r["bbox"], [r["width"], r["height"]] * 2)],
        )
        for r in test
    ]
    atomic_new(cache / "test-inputs.jsonl", lines(inputs))
    public_inputs = [
        dict(
            id=r["id"],
            png_sha256=r["png_sha256"],
            instruction_sha256=hashlib.sha256(r["instruction"].encode()).hexdigest(),
        )
        for r in inputs
    ]
    atomic_new(report / "inputs.jsonl", lines(public_inputs))
    atomic_new(report / "truth.jsonl", lines(answers))
    return dict(
        power=power,
        inputs_sha256=sha(report / "inputs.jsonl"),
        truth_sha256=sha(report / "truth.jsonl"),
        private_inputs_sha256=sha(cache / "test-inputs.jsonl"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    main(args.cache, args.report)
