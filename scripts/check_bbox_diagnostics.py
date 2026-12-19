"""Recount candidate losses and gains and verify the exhaustive NMS prefix."""

from collections import Counter
import gzip
import json

from bbox_frozen import checked_bytes


def center_hit(box, truth):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return truth[0] <= x <= truth[2] and truth[1] <= y <= truth[3]


def trace_counts(trace, truth, production):
    by_stage = {
        key: set()
        for key in (
            "original",
            "corrected",
            "rounded",
            "deduplicated",
            "top8",
            "top16",
            "top32",
            "top48",
        )
    }
    kept = []
    seen = set()
    for row in trace:
        key = row["anchor_id"]
        if key in seen:
            raise ValueError("duplicate candidate ID")
        seen.add(key)
        for stage in ("original", "corrected"):
            box = [row[stage][k] for k in ("x1", "y1", "x2", "y2")]
            if center_hit(box, truth):
                by_stage[stage].add(key)
        if not row["valid"]:
            continue
        hit = center_hit([v / 1000 for v in row["rounded"]], truth)
        if hit:
            by_stage["rounded"].add(key)
        if row["suppressed_by"] is not None:
            if row["suppressed_by"] not in {r["anchor_id"] for r in kept}:
                raise ValueError("invalid suppression chain")
            continue
        kept.append(row)
        if hit:
            by_stage["deduplicated"].add(key)
            for limit in (8, 16, 32, 48):
                if len(kept) <= limit:
                    by_stage[f"top{limit}"].add(key)
    if [dict(bbox=r["rounded"], confidence=r["confidence"]) for r in kept[:48]] != production:
        raise ValueError("exhaustive NMS differs from production top 48")
    counts = Counter()
    for before, after in [
        ("original", "corrected"),
        ("corrected", "rounded"),
        ("rounded", "deduplicated"),
        *(("deduplicated", f"top{k}") for k in (8, 16, 32, 48)),
    ]:
        left, right = by_stage[before], by_stage[after]
        counts[f"{before}/{after}/lost"] = len(left - right)
        counts[f"{before}/{after}/gained"] = len(right - left)
        counts[f"{before}/{after}/screen_lost"] = int(bool(left) and not right)
        counts[f"{before}/{after}/screen_gained"] = int(bool(right) and not left)
    return counts


def verify_diagnostics(root):
    lock = json.loads((root / "diagnostics-lock.json").read_bytes())
    truth = {
        r["id"]: r
        for r in map(
            json.loads, checked_bytes(root / "dev-truth.jsonl", lock["truth_sha256"]).splitlines()
        )
    }
    traces = list(
        map(
            json.loads,
            gzip.decompress(
                checked_bytes(root / "development-traces.jsonl.gz", lock["trace_sha256"])
            ).splitlines(),
        )
    )
    if len(truth) != 300 or len(traces) != 300 or {r["id"] for r in traces} != truth.keys():
        raise ValueError("development traces do not cover frozen screens")
    totals = Counter()
    for row in traces:
        totals.update(trace_counts(row["trace"], truth[row["id"]]["bbox"], row["production"]))
    if dict(totals) != json.loads((root / "stage-changes.json").read_bytes()):
        raise ValueError("reported stage transitions do not match traces")
    from recount_bbox_diagnostics import recount

    if recount(root) != json.loads((root / "diagnostic-controls.json").read_bytes()):
        raise ValueError("reported controlled comparisons differ from development rows")
    return totals
