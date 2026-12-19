"""Audit identical raw candidates under the old and repaired postprocessing."""

import gzip
import json
import subprocess
from collections import Counter, defaultdict

from replay_bbox_baseline import CACHE, REPORT, iou, rect
from run_bbox_repair import OUTPUT, PUBLIC, digest, rows


def footprint(box):
    a, b, c, d = box
    return (a + c) / 2, (b + d) / 2, (c - a) * (d - b)


def repaired(rows):
    ranking = []
    for r in rows:
        b = rect(r["corrected"])
        x, y, area = footprint(b)
        tile = min(3, int(y * 4)) * 4 + min(3, int(x * 4))
        bucket = tile + 16 * int(area >= 0.003) + 16 * int(area >= 0.04)
        quality = 0.9 + 0.1 * iou(b, rect(r["original"]))
        ranking.append((r["confidence"] * quality, bucket, b, r))
    counts = Counter()
    kept = []
    while ranking:
        idx = max(
            range(len(ranking)),
            key=lambda i: (
                ranking[i][0] / (1 + 0.04 * counts[ranking[i][1]]),
                -ranking[i][3]["anchor_id"],
            ),
        )
        _, bucket, b, r = ranking.pop(idx)
        if r["valid"] and all(iou(b, k[0]) <= 0.55 for k in kept):
            kept.append((b, r))
            counts[bucket] += 1
    return [r for _, r in kept]


def stages(trace, truth):
    records = trace["trace"]
    old = [r for r in records if r["valid"] and r["suppressed_by"] is None]
    new = repaired(records)
    convert = lambda rr: [[v / 1000 for v in r["rounded"]] for r in rr]
    boxes = {
        "original": [rect(r["original"]) for r in records],
        "corrected": [rect(r["corrected"]) for r in records],
        "rounded": convert([r for r in records if r["valid"]]),
        "old_deduplicated": convert(old),
        "new_deduplicated": convert(new),
        "old_top48": convert(old[:48]),
        "new_top48": convert(new[:48]),
    }
    return {
        stage: max((iou(b, truth) for b in proposals), default=0)
        for stage, proposals in boxes.items()
    }


def audit():
    run = json.loads((REPORT / "training.json").read_bytes())
    exe = CACHE / run["binary_path"]
    if digest(exe) != run["binary_sha256"]:
        raise ValueError("historical executable changed")
    checkpoint = CACHE / "runs/C-87/10000/model.safetensors"
    frozen = OUTPUT / "C-87-stages.jsonl.gz"
    if not frozen.exists():
        # This phase has no access to the target box.
        inputs = rows(OUTPUT / "dev-inputs.jsonl")
        stage = OUTPUT / "C-87-stages.partial.gz"
        with gzip.open(stage, "wt") as dst:
            for r in inputs:
                result = json.loads(
                    subprocess.check_output(
                        [
                            exe,
                            "screen_bbox",
                            "trace",
                            "--threads",
                            "1",
                            "--checkpoint",
                            checkpoint,
                            "--image",
                            r["image"],
                        ],
                        stderr=subprocess.DEVNULL,
                    )
                )
                dst.write(
                    json.dumps(
                        dict(id=r["id"], trace=result["trace"]), separators=(",", ":")
                    )
                    + "\n"
                )
        stage.rename(frozen)
    truth = {r["id"]: r for r in rows(REPORT / "dev-truth.jsonl")}
    counts = defaultdict(Counter)
    examples = []
    with gzip.open(frozen, "rt") as fp:
        for t in map(json.loads, fp):
            target = truth.pop(t["id"])
            v = stages(t, target["bbox"])
            for typ in ("all", target["visual_type"]):
                counts[typ].update({s: int(value >= 0.5) for s, value in v.items()})
                counts[typ]["screens"] += 1
            if len(examples) < 8 and v["corrected"] >= 0.5 and v["old_top48"] < 0.5:
                examples.append(
                    dict(id=t["id"], visual_type=target["visual_type"], overlaps=v)
                )
    if truth:
        raise ValueError("missing traces")
    return dict(
        sha256=digest(frozen),
        checkpoint=digest(checkpoint),
        source_binary=digest(exe),
        counts=counts,
        failures=examples,
    )


if __name__ == "__main__":
    (PUBLIC / "postprocessing.json").write_text(
        json.dumps(audit(), sort_keys=True, indent=2) + "\n"
    )
