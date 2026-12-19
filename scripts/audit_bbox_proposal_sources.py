"""Count which proposal sources occupy the final budget in sealed development traces."""

import gzip
import json
from collections import Counter
from itertools import zip_longest

from replay_bbox_baseline import iou
from run_bbox_repair import OUTPUT, PUBLIC, REPORT, digest, rows


def audit(name):
    historical = OUTPUT / "C-87-stages.jsonl.gz"
    measured = OUTPUT / (name + "-stages.jsonl.gz")
    truth = {r["id"]: r["bbox"] for r in rows(REPORT / "dev-truth.jsonl")}
    counts = Counter()
    with gzip.open(historical, "rt") as old, gzip.open(measured, "rt") as new:
        for previous, current in zip_longest(
            map(json.loads, old), map(json.loads, new)
        ):
            if previous is None or current is None or previous["id"] != current["id"]:
                raise ValueError("source trace mismatch")
            historical_boxes = {
                r["anchor_id"]: r["original"] for r in previous["trace"]
            }
            limit = min(len(historical_boxes), 192)
            kept = []
            for r in current["trace"]:
                contour = r["anchor_id"] < limit
                if contour and historical_boxes[r["anchor_id"]] != r["original"]:
                    raise ValueError("contour geometry mismatch")
                if r["valid"] and r["suppressed_by"] is None:
                    kept.append((contour, r["rounded"]))
            target = truth.pop(current["id"])

            def hits(items):
                return any(iou([x / 1000 for x in b], target) >= 0.5 for _, b in items)

            top = kept[:48]
            contours = [p for p in kept if p[0]]
            counts.update(
                screens=1,
                slots=len(top),
                contour_slots=sum(c for c, _ in top),
                grid_slots=sum(not c for c, _ in top),
                hits=hits(top),
                any_contour_hit_in_top48=hits([p for p in top if p[0]]),
                any_grid_hit_in_top48=hits([p for p in top if not p[0]]),
                first48_surviving_contours_hit=hits(contours[:48]),
            )
    if truth:
        raise ValueError("missing screens")
    return dict(counts=counts, historical=digest(historical), measured=digest(measured))


if __name__ == "__main__":
    results = {
        name: audit(name)
        for name in ("frozen-C-87-new-proposals", "anchor-C-17-epoch2")
    }
    (PUBLIC / "proposal-sources.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    for name, result in results.items():
        print(name, result["counts"])
