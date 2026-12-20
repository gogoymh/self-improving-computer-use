"""Separate center and size limits for the wide detector's saved top 48 boxes."""

import json
from collections import Counter
from statistics import median

from replay_bbox_baseline import iou
from run_bbox_repair import OUTPUT, PUBLIC, REPORT, rows, digest


def audit(path):
    truth = {r["id"]: r["bbox"] for r in rows(REPORT / "dev-truth.jsonl")}
    records = rows(path)
    counts = Counter()
    predicted_areas = []
    target_areas = []
    examples = []
    for r in records:
        t = truth.pop(r["id"])
        tw, th = t[2] - t[0], t[3] - t[1]
        target_areas.append(tw * th)
        observed, shape_only, center_only = [], [], []
        for proposal in r["boxes"]:
            x, y, u, v = [a / 1000 for a in proposal["bbox"]]
            w, h = u - x, v - y
            predicted_areas.append(w * h)
            # Recenter both boxes at the origin to retain only width/height overlap.
            shared = min(tw, w) * min(th, h)
            shape_only.append(shared / (tw * th + w * h - shared))
            # Keep the predicted center and substitute the true width/height.
            cx, cy = (x + u) / 2, (y + v) / 2
            center_only.append(
                iou([cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2], t)
            )
            observed.append(iou([x, y, u, v], t))
        best = max(observed, default=0)
        size = max(shape_only, default=0)
        center = max(center_only, default=0)
        counts.update(
            screens=1,
            hits=best >= 0.5,
            any_compatible_size=size >= 0.5,
            any_compatible_center=center >= 0.5,
            no_compatible_center_or_size=(size < 0.5 and center < 0.5),
        )
        if len(examples) < 6 and best < 0.5:
            examples.append(
                dict(id=r["id"], best=best, size_only=size, center_only=center)
            )
    if truth:
        raise ValueError("incomplete dense predictions")
    return dict(
        counts=counts,
        median_target_area=median(target_areas),
        median_predicted_area=median(predicted_areas),
        predictions=digest(path),
        examples=examples,
    )


if __name__ == "__main__":
    results = {}
    for epoch in (1, 2, 3):
        name = f"wide-D-42-epoch{epoch}"
        results[name] = audit(OUTPUT / name / "development-boxes.jsonl")
        print(name, results[name]["counts"])
    (PUBLIC / "dense-localization.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
