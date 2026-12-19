"""Measure proposal recall on every frozen development screen between primary checkpoints."""

import json
import math
import subprocess

from wcd90_paths import recorded_path
from bbox_frozen import checked_bytes, indexed
from run_bbox_blind import atomic_new, sha


def count(rows, truth, fingerprint):
    if rows.keys() != truth.keys():
        raise ValueError("incomplete interval validation")
    hits = 0
    for key, row in rows.items():
        if row["model_sha256"] != fingerprint or len(row["candidates"]) > 48:
            raise ValueError("wrong detector or proposal budget")
        item = truth[key]
        x1, y1, x2, y2 = item["bbox_px"]
        hit = False
        for candidate in row["candidates"]:
            left, top, right, bottom = candidate["bbox"]
            if not (
                0 <= left < right <= 1000
                and 0 <= top < bottom <= 1000
                and math.isfinite(candidate["confidence"])
            ):
                raise ValueError("invalid interval proposal")
            x = (left + right) / 2000 * item["width"]
            y = (top + bottom) / 2000 * item["height"]
            hit |= x1 <= x <= x2 and y1 <= y <= y2
        hits += hit
    return hits


def evaluate(cache, report, binary, model, dest, device="auto"):
    lock = json.loads((report / "development-lock.json").read_bytes())
    inputs = indexed(checked_bytes(cache / "development-inputs.jsonl", lock["inputs_sha256"]))
    truth = indexed(checked_bytes(report / "dev-truth.jsonl", lock["truth_sha256"]))
    digest = sha(model)
    dest.mkdir(exist_ok=True)
    output = dest / "predictions.jsonl"
    if not output.exists():
        rows = []
        for key, item in inputs.items():
            image = recorded_path(item["image"])
            checked_bytes(image, lock["pixels"][key])
            data = subprocess.check_output(
                [
                    str(binary),
                    "--threads",
                    "4",
                    "screen_bbox",
                    "predict",
                    "--checkpoint",
                    str(model),
                    "--image",
                    image,
                    "--budget",
                    "48",
                    "--device",
                    device,
                ],
                stderr=subprocess.DEVNULL,
            )
            observed = json.loads(data)
            if observed["detector_checkpoint"] != digest:
                raise ValueError("development checkpoint changed")
            row = dict(id=key, model_sha256=digest, candidates=observed["candidates"])
            rows.append(json.dumps(row, sort_keys=True).encode() + b"\n")
        atomic_new(output, b"".join(rows))
    return dict(center_hits=count(indexed(output.read_bytes()), truth, digest))
