"""Local PP-OCRv6 Small ONNX adapter. Only a PNG crosses stdin, no task metadata."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml


def models(directory, download=False):
    pins = json.loads(Path(__file__).with_suffix(".json").read_text())
    for kind, pin in pins.items():
        for name, digest in pin["sha256"].items():
            path = directory / f"{kind}-{name}"
            if download and not path.exists():
                url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{name}"
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "3", url, "-o", path], check=True
                )
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {path}")


def normalized_box(points, width, height):
    # Scale each axis separately. No letterbox, rotation or document unwarping.
    x, y = np.clip(points / [width, height], 0, 1).T
    return {
        "x1": float(x.min()),
        "y1": float(y.min()),
        "x2": float(x.max()),
        "y2": float(y.max()),
    }


def detect(image, session, config):
    h, w = image.shape[:2]
    scale = min(1, 1536 / max(h, w))
    size = tuple(32 * max(1, round(v * scale / 32)) for v in (w, h))
    bgr = cv2.resize(image, size).astype(np.float32) / 255
    norm = config["PreProcess"]["transform_ops"][3]["NormalizeImage"]
    data = (bgr - np.float32(norm["mean"])) / np.float32(norm["std"])
    prob = session.run(None, {"x": data.transpose(2, 0, 1)[None]})[0][0, 0]
    height, width = prob.shape
    db = config["PostProcess"]
    contours, _ = cv2.findContours(
        (prob > db["thresh"]).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    for contour in contours[: db["max_candidates"]]:
        rect = cv2.minAreaRect(contour)
        a, b = rect[1]
        if min(a, b) < 3:
            continue
        quad = np.rint(cv2.boxPoints(rect)).astype(np.int32)
        x, y, dx, dy = cv2.boundingRect(quad)
        x, y = max(0, x), max(0, y)
        roi = prob[y : y + dy, x : x + dx]
        mask = np.zeros(roi.shape, np.uint8)
        cv2.fillPoly(mask, [quad - (x, y)], 1)
        if cv2.mean(roi, mask)[0] < db["box_thresh"]:
            continue
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(quad.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        paths = offset.Execute(db["unclip_ratio"] * a * b / (2 * (a + b)))
        if len(paths) != 1:
            continue
        expanded = cv2.minAreaRect(np.int32(paths[0]))
        if min(expanded[1]) >= 5:
            boxes.append(normalized_box(cv2.boxPoints(expanded), width, height))
    return sorted(boxes, key=lambda box: (box["y1"], box["x1"]))


def read_line(crop, session, chars):
    h, w = crop.shape[:2]
    width = min(3200, math.ceil(w * 48 / h))
    data = np.zeros((48, max(320, width), 3), np.float32)
    data[:, :width] = cv2.resize(crop, (width, 48)).astype(np.float32) / 127.5 - 1
    probs = session.run(None, {"x": data.transpose(2, 0, 1)[None]})[0][0]
    if probs.shape[1] != len(chars):
        raise ValueError("CTC dictionary mismatch")
    ids = probs.argmax(axis=1)
    keep = (ids != 0) & (ids != np.r_[0, ids[:-1]])
    text = "".join(chars[i] for i in ids[keep])
    return text, float(probs.max(axis=1)[keep].mean()) if text else 0.0


def recognize(image, directory):
    models(directory)
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    def load(kind):
        session = ort.InferenceSession(
            str(directory / f"{kind}-inference.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        return session, yaml.load(
            (directory / f"{kind}-inference.yml").read_bytes(), Loader=yaml.CSafeLoader
        )

    det, config = load("det")
    rec, dictionary = load("rec")
    chars = [""] + dictionary["PostProcess"]["character_dict"] + [" "]
    h, w = image.shape[:2]
    labels = []
    for box in detect(image, det, config):
        # Crop from the original BGR image. Return the continuous box to Rust.
        crop = image[
            int(box["y1"] * h) : math.ceil(box["y2"] * h),
            int(box["x1"] * w) : math.ceil(box["x2"] * w),
        ]
        if crop.size:
            text, score = read_line(crop, rec, chars)
            if text.strip():
                labels.append({"text": text, "score": score, "bbox": box})
    return labels


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if sys.argv[2:] == ["--download"]:
        directory.mkdir(parents=True, exist_ok=True)
        models(directory, download=True)
    else:
        png = np.frombuffer(sys.stdin.buffer.read(), np.uint8)
        print(
            json.dumps(
                recognize(cv2.imdecode(png, cv2.IMREAD_COLOR), directory),
                allow_nan=False,
            )
        )
