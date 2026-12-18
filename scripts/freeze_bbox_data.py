"""Seal identity catalogs, audited labels, and the powered final denominator."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from bbox_development import lines, rows
from bbox_power import plan
from bbox_frozen import indexed
from run_bbox_blind import atomic_new, sha


def main(cache, report):
    dev = rows(cache / "dev-private.jsonl")
    pool = rows(cache / "test-pool-private.jsonl")
    truth = indexed((report / "dev-truth.jsonl").read_bytes())
    if {r["id"] for r in dev} != truth.keys():
        raise ValueError("development truth changed")

    def outcomes(name):
        result = {}
        records = indexed((cache / "diagnostics" / name / "predictions.jsonl").read_bytes())
        if records.keys() != truth.keys():
            raise ValueError("incomplete development power inputs")
        for key, row in records.items():
            x1, y1, x2, y2 = truth[key]["bbox_px"]
            p = row["click_px"]
            result[key] = bool(
                row["candidates"] and not row["error"] and p and x1 <= p[0] <= x2 and y1 <= p[1] <= y2
            )
        return result

    power = plan({r["id"]: r["cluster"] for r in dev}, outcomes("tuned"), outcomes("tile"), pool)
    test = pool[: power["frozen_screens"]]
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
            [dict({k: r[k] for k in fields}, template=r.get("template"), split=split) for r in data]
        )
        atomic_new(report / f"{split}-identities.jsonl", body)
        catalogs[split] = sha(report / f"{split}-identities.jsonl")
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
    lock = dict(
        identity_sha256=catalogs,
        history_sha256=sha(report / "historical-inventory.json.gz"),
        counts=dict(train=len(train), dev=len(dev), test=len(test)),
        power=power,
        dev_truth_sha256=sha(report / "dev-truth.jsonl"),
        inputs_sha256=sha(report / "inputs.jsonl"),
        truth_sha256=sha(report / "truth.jsonl"),
        archive=str(cache),
        private_inputs_sha256=sha(cache / "test-inputs.jsonl"),
        training_inputs={a: sha(cache / "training" / (a + ".json")) for a in "ABCD"},
        review_sha256=sha(report / "background-decisions.json"),
        candidate_review_sha256=sha(cache / "review/candidates.json"),
        random_sample_sha256=sha(cache / "training/review-sample.json"),
        partition_sha256=sha(cache / "partition-audit.json"),
        sources_sha256=sha(report / "source-audit.json"),
    )
    atomic_new(report / "data-lock.json", json.dumps(lock, sort_keys=True, indent=2).encode() + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    main(args.cache, args.report)
