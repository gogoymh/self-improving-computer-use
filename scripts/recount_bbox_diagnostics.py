"""Independently count the two controlled selection contrasts and OCR-only recall."""

import gzip
import json
import math
import struct
from collections import Counter, defaultdict

from wcd90_paths import recorded_path
from bbox_metrics import score
from bbox_frozen import checked_bytes, indexed
from check_bbox_diagnostics import center_hit
from check_wcd87 import iou


def recount(report):
    lock = json.loads((report / "diagnostics-lock.json").read_bytes())
    root = recorded_path(lock["archive"]) / "diagnostics"
    truth = indexed(checked_bytes(report / "dev-truth.jsonl", lock["truth_sha256"]))
    models = {
        arm: indexed(checked_bytes(root / arm / "predictions.jsonl", digest))
        for arm, digest in lock["models"].items()
    }
    ocr = indexed(checked_bytes(root / "ocr.jsonl", lock["ocr_sha256"]))
    traces = indexed(
        gzip.decompress(checked_bytes(report / "development-traces.jsonl.gz", lock["trace_sha256"]))
    )
    if any(rows.keys() != truth.keys() for rows in [*models.values(), ocr, traces]):
        raise ValueError("diagnostic inputs have different coverage")
    transitions = Counter()
    ocr_strata = defaultdict(Counter)

    def point_hit(p, box):
        return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]

    def boxes(row):
        return [tuple(r["bbox"][k] for k in ("x1", "y1", "x2", "y2")) for r in row["candidates"]]

    def correct(row, box):
        p = row["click_px"]
        return bool(p and row["candidates"] and not row["error"] and point_hit(p, box))

    for key, t in truth.items():
        box = t["bbox"]
        tpx = t["bbox_px"]
        ref = models["tuned"][key]
        order = models["order"][key]
        coords = models["coordinates"][key]
        if ref["error"] or order["error"] or coords["error"]:
            transitions["controlled_failure"] += 1
        else:
            retained = [r for r in traces[key]["trace"] if r["valid"] and r["suppressed_by"] is None][
                :48
            ]
            for row, items, stage in [
                (ref, retained, "rounded"),
                (coords, retained, "original"),
                (order, sorted(retained, key=lambda r: r["anchor_id"]), "rounded"),
            ]:
                output = [r for r in row["candidates"] if r["source"] != "fallback_grid"]
                if len(output) != len(items):
                    raise ValueError("control changes the frozen anchor IDs")
                for candidate, item in zip(output, items):
                    actual = [candidate["bbox"][k] * 1000 for k in ("x1", "y1", "x2", "y2")]
                    want = (
                        item["rounded"]
                        if stage == "rounded"
                        else [
                            math.floor(
                                struct.unpack("f", struct.pack("f", 1000 * item["original"][k]))[0] + 0.5
                            )
                            for k in ("x1", "y1", "x2", "y2")
                        ]
                    )
                    if any(abs(a - b) > 0.001 for a, b in zip(actual, want)):
                        raise ValueError(f"wrong {stage} geometry for anchor {item['anchor_id']}")
            if sorted(boxes(ref)) != sorted(boxes(order)) or len(ref["candidates"]) != len(
                coords["candidates"]
            ):
                raise ValueError("control changed candidate membership or count")
            transitions["order_gained"] += correct(order, tpx) and not correct(ref, tpx)
            transitions["order_lost"] += correct(ref, tpx) and not correct(order, tpx)
            transitions["correction_gained"] += correct(ref, tpx) and not correct(coords, tpx)
            transitions["correction_lost"] += correct(coords, tpx) and not correct(ref, tpx)
            available = any(point_hit([v / 1000 for v in r["point"]], box) for r in ref["candidates"])
            first = ref["before_verification"]
            if not isinstance(first, int) or not 0 <= first < len(ref["candidates"]):
                raise ValueError("missing pre-verification selection")
            first_hit = point_hit([v / 1000 for v in ref["candidates"][first]["point"]], box)
            transitions["selection_lost"] += available and not first_hit
            transitions["verification_lost"] += first_hit and not correct(ref, tpx)
            transitions["verification_gained"] += not first_hit and correct(ref, tpx)
        transitions["invalid_corrected_boxes"] += sum(not r["valid"] for r in traces[key]["trace"])
        candidates = [tuple(b[k] for k in ("x1", "y1", "x2", "y2")) for b in ocr[key]["boxes"]]
        # Keep the source type and the independently reviewed text/icon category.
        for label in ("all", t["role"], t["visual_type"]):
            g = ocr_strata[label]
            g["screens"] += 1
            g["center_hits"] += any(center_hit(b, box) for b in candidates)
            best = max((iou(box, b) for b in candidates), default=0.0)
            g["iou50"] += best >= 0.5
            g["sum_best_iou"] += best
            g["elapsed_ms"] += ocr[key]["elapsed_ms"]
    detector_strata = {}
    for arm, records in models.items():
        detector_strata[arm] = {}
        for typ in ("all", "text", "icon", "mixed", "unclear"):
            targets = {k: t for k, t in truth.items() if typ == "all" or t["visual_type"] == typ}
            if not targets:
                continue
            result = score({k: records[k] for k in targets}, targets)
            detector_strata[arm][typ] = {
                k: result[k]
                for k in (
                    "n",
                    "hits",
                    "available",
                    "selection_errors",
                    "center@48",
                    "iou50@48",
                    "mean_best_iou@48",
                    "mean_ms",
                    "p95_ms",
                    "mean_generation_ms",
                    "forward_passes",
                )
            }
    return dict(
        transitions=dict(transitions),
        ocr={k: dict(v) for k, v in ocr_strata.items()},
        methods=detector_strata,
    )
