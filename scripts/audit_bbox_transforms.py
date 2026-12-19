"""Reconstruct original-label visibility independently from the optimizer log."""

import hashlib
import json
from collections import Counter

import numpy as np

from run_bbox_repair import OUTPUT, PUBLIC, rows


def transform(config, step, index):
    if not config["enabled"]:
        return 1, 0, 0
    h = hashlib.sha256(f"{config['seed']}/{step}/{index}".encode()).digest()
    unit = lambda i: np.float32(h[i]) / np.float32(255)
    choices = [name for name in ("scale", "crop", "translate") if config[name]]
    z = np.float32(1)
    dx = dy = np.float32(0)
    if choices:
        choice = choices[h[0] % len(choices)]
        if choice == "scale":
            z = np.float32(0.75) + np.float32(0.75) * unit(1)
        if choice == "crop":
            z = np.float32(1) / np.sqrt(np.float32(0.7) + np.float32(0.3) * unit(1))
            dx = (unit(2) - np.float32(0.5)) * (z - np.float32(1))
            dy = (unit(3) - np.float32(0.5)) * (z - np.float32(1))
        if choice == "translate":
            dx = np.float32(0.2) * unit(2) - np.float32(0.1)
            dy = np.float32(0.2) * unit(3) - np.float32(0.1)
    return z, dx, dy


def project(boxes, t):
    b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    z, dx, dy = t
    if z == 1 and dx == 0 and dy == 0:
        return b, np.zeros(len(b), dtype=bool)
    raw = (b - 500) * z + 500 + np.array([dx, dy, dx, dy], dtype=np.float32) * 1000
    result = np.clip(raw, 0, 1000)
    return result, (result != raw).any(axis=1)


def audit(directory, manifest):
    aug = json.loads((directory / "state.json").read_bytes())["config"]["augmentation"]
    images = json.loads(manifest.read_bytes())["images"]
    totals = Counter()
    for row in rows(directory / "training.jsonl"):
        index = row["index"]
        image = images[index]
        t = transform(aug, row["exposure"] - 1, index)
        labels = [r["bbox"] for r in image["boxes"]]
        b, clipped = project(labels, t)
        visible = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        if len(b) and not any(visible & ~clipped):
            totals["reverted_screens"] += 1
            t = (1, 0, 0)
            b, clipped = project(labels, t)
            visible[:] = True
        ignored, _ = project(image["review"]["ignore"], t)
        ignore = np.concatenate([ignored, b[clipped & visible]])
        observed = row["label_outcomes"] or ["unmatched"] * len(b)
        if len(observed) != len(b):
            raise ValueError("label ID count differs")
        for j, outcome in enumerate(observed):
            state = (
                "visible"
                if visible[j] and not clipped[j]
                else "clipped" if visible[j] else "outside"
            )
            if state == "visible" and outcome != "loss":
                overlap = np.minimum(ignore[:, 2:], b[j, 2:]) - np.maximum(
                    ignore[:, :2], b[j, :2]
                )
                state = (
                    "ignored_overlap"
                    if (overlap > 0).all(axis=1).any()
                    else "eligible_but_unused"
                )
            if outcome == "loss" and state != "visible":
                raise ValueError("clipped label submitted to loss")
            if outcome in ("outside", "clipped") and outcome != state:
                raise ValueError("clipping reason mismatch")
            totals[state] += 1
        totals["screens"] += 1
        totals["loss_ids"] += observed.count("loss")
    return totals


if __name__ == "__main__":
    results = {
        name: audit(OUTPUT / name, OUTPUT / (cohort + ".json"))
        for name, cohort in (
            ("anchor-paired-supervision", "C"),
            ("anchor-C-17-epoch1", "C"),
            ("wide-D-42-epoch1", "D"),
        )
    }
    (PUBLIC / "augmentation-audit.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
