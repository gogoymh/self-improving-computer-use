"""Isolate learned confidence using sealed, unfiltered development candidate traces."""

import argparse
import gzip
import json
from pathlib import Path

from audit_bbox_checkpoint import audit
from bbox_repair_paths import seal
from replay_bbox_baseline import iou, rect
from run_bbox_repair import CACHE, OUTPUT, PUBLIC, REPORT, digest, rows


def top48(trace):
    # Sort all valid candidates across both sources, without using the previous
    # suppression flags, which depend on the order in the original experiment.
    ranked = sorted(
        (r for r in trace if r["valid"]),
        key=lambda r: (-r["confidence"], r["anchor_id"]),
    )
    boxes = []
    selected = []
    for r in ranked:
        box = rect(r["corrected"])
        if any(iou(box, other) > 0.55 for other in boxes):
            continue
        boxes.append(box)
        selected.append(r["rounded"])
        if len(selected) == 48:
            break
    return selected


def compare(name, checkpoint):
    path = OUTPUT / (name + "-stages.jsonl.gz")
    if not path.exists():
        audit(name, checkpoint)
    weight = digest(checkpoint)
    preds = []
    with gzip.open(path, "rt") as f:
        for screen in map(json.loads, f):
            if screen["checkpoint"] != weight:
                raise ValueError("trace has different weights")
            preds.append(dict(id=screen["id"], boxes=top48(screen["trace"])))
    out = OUTPUT / (name + "-confidence-only.jsonl")
    seal(
        out,
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in preds).encode(),
    )
    truth = {r["id"]: r["bbox"] for r in rows(REPORT / "dev-truth.jsonl")}
    hits = {k: 0 for k in (8, 16, 32, 48)}
    for r in rows(out):
        target = truth.pop(r["id"])
        best = [iou([v / 1000 for v in b], target) for b in r["boxes"]]
        for k in hits:
            hits[k] += max(best[:k], default=0) >= 0.5
    if truth:
        raise ValueError("missing screens")
    return dict(
        weights=weight,
        trace=digest(path),
        predictions=digest(out),
        hits=hits,
        screens=len(preds),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="*", default=["frozen-C-87-new-proposals", "anchor-C-17-epoch2"]
    )
    for name in parser.parse_args().names:
        checkpoint = (
            CACHE / "runs/C-87/10000/model.safetensors"
            if name == "frozen-C-87-new-proposals"
            else OUTPUT / name / "model.safetensors"
        )
        result = compare(name, checkpoint)
        seal(
            PUBLIC / (name + "-confidence-only.json"),
            (json.dumps(result, sort_keys=True, indent=2) + "\n").encode(),
        )
        print(name, result["hits"], flush=True)
