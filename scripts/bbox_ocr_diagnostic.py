"""Frozen PP-OCRv6 Small detector-only development comparator."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import onnxruntime as ort
import yaml

from locate_paddle import detect


def run(models, inputs, output):
    pin = json.loads(Path(__file__).with_name("locate_paddle.json").read_bytes())["det"]
    for name, expected in pin["sha256"].items():
        if hashlib.sha256((models / ("det-" + name)).read_bytes()).hexdigest() != expected:
            raise ValueError(f"PP-OCRv6 {name} differs from WCD-82")
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(models / "det-inference.onnx"), options, providers=["CPUExecutionProvider"]
    )
    config = yaml.safe_load((models / "det-inference.yml").read_bytes())
    with inputs.open() as source, output.open("x") as dest:
        for line in source:
            row = json.loads(line)
            start = time.perf_counter()
            image = cv2.imread(str(inputs.parent / row["image_path"]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("unreadable development image")
            boxes = detect(image, session, config)
            dest.write(
                json.dumps(
                    dict(
                        id=row["sample_id"], boxes=boxes, elapsed_ms=(time.perf_counter() - start) * 1000
                    ),
                    sort_keys=True,
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "inputs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.models, args.inputs, args.output)
