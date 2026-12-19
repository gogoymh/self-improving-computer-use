"""Score closed prediction rows with pixel-space truth while retaining empty/error rows."""

import math
from collections import defaultdict


def score(records, truth):
    if not truth or records.keys() != truth.keys():
        raise ValueError("score denominator differs from the frozen item list")
    totals = defaultdict(int)
    latency = []
    detection = []
    strata = defaultdict(lambda: [0, 0])
    for key, t in truth.items():
        row = records[key]
        width, height = t["width"], t["height"]
        x1, y1, x2, y2 = t["bbox_px"]
        if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
            raise ValueError("invalid pixel truth")

        def inside(point):
            return point is not None and x1 <= point[0] <= x2 and y1 <= point[1] <= y2

        def candidate_point(p):
            return [int(min(n - 1, (v / 1000) * n) + 0.5) for v, n in zip(p["point"], (width, height))]

        candidates = row["candidates"]
        if len(candidates) > 48:
            raise ValueError("candidate budget exceeded")
        pred = row.get("prediction")
        if pred is not None and (
            not candidates or candidates[pred["selected"]]["point"] != pred["point"]
        ):
            raise ValueError("selector point differs from candidate")
        failed = bool(row["error"] or pred is None)
        if not failed and candidate_point(candidates[pred["selected"]]) != row["click_px"]:
            raise ValueError("saved pixel click differs from selected proposal")
        hit = bool(not failed and candidates and inside(row["click_px"]))
        available = any(inside(candidate_point(p)) for p in candidates)
        if row["act"] and failed:
            raise ValueError("failed row allowed an action")
        totals["hits"] += hit
        totals["available"] += available
        totals["selection_hits"] += hit and available
        totals["selection_errors"] += available and not hit
        totals["candidate_misses"] += not available
        totals["allowed"] += row["act"]
        totals["wrong_allowed"] += row["act"] and not hit
        totals["held"] += not row["act"] and not failed
        totals["failed"] += failed
        if pred is not None and pred["forward_passes"] != row["model_calls"]:
            raise ValueError("reported model passes differ from actual calls")
        totals["forward_passes"] += row["model_calls"]
        totals["ocr_calls"] += row["ocr_calls"]
        proposals = [p for p in candidates if p["source"] != "fallback_grid"]
        best = 0.0
        center = False
        for i in range(48):
            if i < len(proposals):
                p = proposals[i]
                center |= inside(candidate_point(p))
                b = p["bbox"]
                a, c = b["x1"] * width, b["x2"] * width
                d, e = b["y1"] * height, b["y2"] * height
                intersection = max(0, min(c, x2) - max(a, x1)) * max(0, min(e, y2) - max(d, y1))
                union = (c - a) * (e - d) + (x2 - x1) * (y2 - y1) - intersection
                best = max(best, intersection / union)
            if i + 1 in (8, 16, 32, 48):
                totals[f"center@{i + 1}"] += center
                totals[f"iou50@{i + 1}"] += best >= 0.5
                totals[f"mean_best_iou@{i + 1}"] += best / len(truth)
        latency.append(row["elapsed_ms"])
        if pred:
            detection.append(pred["generation_ms"])
        totals["peak_rss_bytes"] = max(totals["peak_rss_bytes"], row["rss_bytes"])
        rel_area = (x2 - x1) * (y2 - y1) / (width * height)
        for group in (
            "role/" + t["role"],
            "area/" + ("small" if rel_area < 0.001 else "medium" if rel_area < 0.01 else "large"),
            "viewport/" + ("wide" if width >= 1600 else "narrow"),
        ):
            strata[group][0] += hit
            strata[group][1] += 1
    if not all(math.isfinite(v) and v >= 0 for v in latency + detection):
        raise ValueError("invalid timing")
    return dict(
        totals,
        n=len(truth),
        hit_rate=totals["hits"] / len(truth),
        conditional_hits=totals["selection_hits"] / totals["available"] if totals["available"] else None,
        mean_ms=sum(latency) / len(latency),
        p95_ms=sorted(latency)[math.ceil(0.95 * len(latency)) - 1],
        mean_generation_ms=sum(detection) / len(detection) if detection else None,
        strata=dict(strata),
    )
