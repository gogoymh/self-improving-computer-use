"""Seal complete anchor traces before joining targets for checkpoint diagnosis."""

import gzip
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

from replay_bbox_baseline import iou, rect
from run_bbox_repair import CACHE, CLI, OUTPUT, PUBLIC, REPORT, digest, rows


def audit(name, checkpoint):
    path = OUTPUT / (name + "-stages.jsonl.gz")
    if not path.exists():
        temp = path.with_suffix(".partial")
        with gzip.open(temp, "wt") as f:
            for input in rows(OUTPUT / "dev-inputs.jsonl"):
                result = json.loads(
                    subprocess.check_output(
                        [
                            CLI,
                            "screen_bbox",
                            "trace",
                            "--threads",
                            "2",
                            "--device",
                            "metal",
                            "--checkpoint",
                            checkpoint,
                            "--image",
                            input["image"],
                        ],
                        stderr=subprocess.DEVNULL,
                    )
                )
                f.write(
                    json.dumps(
                        {
                            "id": input["id"],
                            "checkpoint": result["checkpoint"],
                            "trace": result["trace"],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        os.link(temp, path)
        temp.unlink()
    truth = {r["id"]: r for r in rows(REPORT / "dev-truth.jsonl")}
    counts = defaultdict(Counter)
    examples = []
    weight = digest(checkpoint)
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            target = truth.pop(row["id"])
            if row["checkpoint"] != weight:
                raise ValueError("unexpected trace checkpoint")
            trace = row["trace"]
            valid = [r for r in trace if r["valid"]]
            kept = [r for r in valid if r["suppressed_by"] is None]
            stages = {
                "original": [rect(r["original"]) for r in trace],
                "corrected": [rect(r["corrected"]) for r in trace],
            }
            for stage, rr in (
                ("rounded", valid),
                ("deduplicated", kept),
                ("top48", kept[:48]),
            ):
                stages[stage] = [[v / 1000 for v in r["rounded"]] for r in rr]
            hits = {
                k: max((iou(b, target["bbox"]) for b in bb), default=0)
                for k, bb in stages.items()
            }
            for typ in ("all", target["visual_type"]):
                c = counts[typ]
                c.update(screens=1, candidates=len(trace))
                c.update({k: int(v >= 0.5) for k, v in hits.items()})
                c["missing_at_025"] += int(hits["original"] < 0.25)
            if hits["original"] >= 0.5 and hits["top48"] < 0.5 and len(examples) < 8:
                examples.append(
                    dict(id=row["id"], type=target["visual_type"], best=hits)
                )
    if truth:
        raise ValueError("missing trace screens")
    return dict(checkpoint=weight, trace=digest(path), counts=counts, failures=examples)


if __name__ == "__main__":
    for name, checkpoint in (
        ("frozen-C-87-new-proposals", CACHE / "runs/C-87/10000/model.safetensors"),
        ("anchor-C-17-epoch2", OUTPUT / "anchor-C-17-epoch2/model.safetensors"),
    ):
        evidence = audit(name, checkpoint)
        (PUBLIC / (name + "-stages.json")).write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n"
        )
        print(name, evidence["counts"]["all"], flush=True)
