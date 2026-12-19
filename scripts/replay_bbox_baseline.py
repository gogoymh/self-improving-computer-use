"""Replay the frozen CPU detector without invoking its decision model."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

from wcd90_paths import PROJECT, STORAGE, recorded_path

REPORT = PROJECT / "reports/wcd90"
CACHE = recorded_path(STORAGE)
OUTPUT = PROJECT / "data/cache/wcd95/replay"
KEYS = ("x1", "y1", "x2", "y2")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"digest mismatch: {path}")
    return data


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def rect(mapping):
    return [mapping[k] for k in KEYS]


def inside(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces",
        action="store_true",
        help="re-run all original train and dev anchors",
    )
    args = parser.parse_args()
    record = json.loads((REPORT / "training.json").read_bytes())
    lock = json.loads((REPORT / "diagnostics-lock.json").read_bytes())
    truth = {
        r["id"]: r
        for r in map(
            json.loads,
            checked(REPORT / "dev-truth.jsonl", lock["truth_sha256"]).splitlines(),
        )
    }
    for arm in ("B", "C"):
        run = next(
            r for r in record["runs"] if r["condition"] == arm and r["seed"] == 87
        )
        rows = list(
            map(
                json.loads,
                checked(
                    REPORT / "development" / f"{arm}-87.jsonl",
                    run["development_sha256"],
                ).splitlines(),
            )
        )
        assert len(rows) == len(truth) and {r["id"] for r in rows} == truth.keys()
        totals = Counter()
        for row in rows:
            t = truth[row["id"]]
            candidates = [
                p for p in row["candidates"] if p["source"] != "fallback_grid"
            ]
            boxes = [rect(p["bbox"]) for p in candidates]
            totals["screens"] += 1
            totals["iou50_at_48"] += any(iou(b, t["bbox"]) >= 0.5 for b in boxes)
            totals["float_center_hit_screens"] += any(
                inside((a + c) / 2, (b + d) / 2, t["bbox"]) for a, b, c, d in boxes
            )
            points = (
                [
                    math.floor(min(size - 1, v / 1000 * size) + 0.5)
                    for size, v in zip((t["width"], t["height"]), p["point"])
                ]
                for p in candidates
            )
            totals["rounded_pixel_hit_screens"] += any(
                inside(*p, t["bbox_px"]) for p in points
            )
        print(arm, dict(totals), flush=True)
    if not args.traces:
        return
    binary = CACHE / record["binary_path"]
    checked(binary, record["binary_sha256"])
    checkpoint = CACHE / run["segments"][-1]["path"] / "model.safetensors"
    checked(checkpoint, rows[0]["detector"])
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def trace(image):
        return json.loads(
            subprocess.check_output(
                [
                    binary,
                    "screen_bbox",
                    "trace",
                    "--threads",
                    "1",
                    "--checkpoint",
                    checkpoint,
                    "--image",
                    image,
                ],
                env={**os.environ, "RUST_LOG": "error"},
            )
        )

    totals = Counter()
    for row in rows:
        r = trace(CACHE / "evaluation-pool" / (row["id"] + ".png"))
        target = truth[row["id"]]["bbox"]
        anchors = r["trace"]
        original = [iou(rect(a["original"]), target) for a in anchors]
        totals["original_below_025"] += max(original, default=0) < 0.25
        stages = {
            "original": original,
            "corrected": [iou(rect(a["corrected"]), target) for a in anchors],
        }
        valid = [a for a in anchors if a["valid"]]
        kept = [a for a in valid if a["suppressed_by"] is None]
        for name, proposals in (
            ("rounded", valid),
            ("deduplicated", kept),
            ("top48", kept[:48]),
        ):
            stages[name] = [
                iou([v / 1000 for v in a["rounded"]], target) for a in proposals
            ]
        for name, overlaps in stages.items():
            totals[name] += max(overlaps, default=0) >= 0.5
    print("C development stages", dict(totals), flush=True)
    dataset = CACHE / run["dataset_path"]
    totals = Counter()
    import numpy as np

    groups = defaultdict(Counter)
    for row in json.loads(dataset.read_bytes())["images"]:
        labels = row["boxes"]
        # Compare both tie conventions and the f32 precision used by the Rust trainer.
        archive = OUTPUT / (Path(row["image"]).stem + ".json")
        if archive.exists():
            anchors = json.loads(archive.read_bytes())
        else:
            anchors = [
                rect(a["original"])
                for a in trace(dataset.parent / row["image"])["trace"]
            ]
            archive.write_text(json.dumps(anchors))
        matches = set()
        first_matches = set()
        label32 = np.array(
            [label["bbox"] for label in row["boxes"]], dtype=np.float32
        ) / np.float32(1000)
        for anchor in anchors:
            if any(
                iou(anchor, [v / 1000 for v in box]) > 0
                for box in row["review"]["ignore"]
            ):
                continue
            a = np.array(anchor, dtype=np.float32)
            wh = np.maximum(
                0, np.minimum(label32[:, 2:], a[2:]) - np.maximum(label32[:, :2], a[:2])
            )
            inter = wh.prod(axis=1)
            union = (
                np.prod(a[2:] - a[:2])
                + (label32[:, 2:] - label32[:, :2]).prod(axis=1)
                - inter
            )
            overlaps = inter / np.maximum(union, 1e-9)
            if len(overlaps) and overlaps.max() >= 0.25:
                indices = np.flatnonzero(overlaps == overlaps.max())
                matches.add(int(indices[-1]))
                first_matches.add(int(indices[0]))
        for index, label in enumerate(labels):
            a, b, c, d = label["bbox"]
            area = (c - a) * (d - b) / 1e6
            for group in (
                "role/" + label["role"],
                "area/"
                + ("small" if area < 0.001 else "medium" if area < 0.01 else "large"),
            ):
                groups[group].update(total=1, contributed=int(index in matches))
        totals["first_tie_unique"] += len(first_matches)
        totals.update(
            screens=1,
            labels=len(labels),
            unique_matches=len(matches),
            no_match=int(not matches),
        )
    print("C training", dict(totals))
    first = run["segments"][0]
    logs = map(
        json.loads,
        checked(
            CACHE / first["path"] / "training.jsonl", first["log_sha256"]
        ).splitlines(),
    )
    counts = Counter()
    for row in logs:
        counts.update(
            positives=row["positives"],
            background=row["background"],
            background_screens=int(row["background"] > 0),
        )
    print("C first epoch", dict(counts))
    (OUTPUT.parent / "baseline-labels.json").write_text(
        json.dumps(
            dict(training=totals, epoch=counts, groups=groups), sort_keys=True, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
