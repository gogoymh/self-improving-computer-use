"""Collect the pretraining development controls, including all anchors and full OCR detection."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import uuid

from wcd90_paths import recorded_path
from bbox_development import predict, rows, lines
from check_bbox_diagnostics import trace_counts
from collections import Counter
from run_bbox_blind import atomic_new, sha


def main(cache, report, paddle_python, paddle_dir):
    root = cache / "diagnostics"
    root.mkdir(exist_ok=True)
    lock = json.loads((report / "development-lock.json").read_bytes())
    inputs = rows(cache / "development-inputs.jsonl")
    truth = rows(report / "dev-truth.jsonl")
    if (
        sha(cache / "development-inputs.jsonl") != lock["inputs_sha256"]
        or sha(report / "dev-truth.jsonl") != lock["truth_sha256"]
    ):
        raise ValueError("development inputs changed")
    for row in inputs:
        row["image"] = str(recorded_path(row["image"]))
    detector = Path("artifacts/screen-bbox-v1/model.safetensors")
    modes = [
        ("initial", "bbox", Path("target/wcd87/initial.safetensors")),
        ("tile", "tile", None),
        ("tuned", "bbox", detector),
        ("order", "order", detector),
        ("coordinates", "coordinates", detector),
    ]
    for name, source, path in modes:
        predict(cache, report, source, path, root / name)
    ocr_inputs = [
        dict(sample_id=r["id"], image_path=r["image"], instruction=r["instruction"]) for r in inputs
    ]
    (root / "ocr-inputs.jsonl").write_bytes(lines(ocr_inputs))
    if not (root / "ocr.jsonl").exists():
        # An interrupted comparator leaves its partial rows available for inspection.
        stage = root / ("ocr-" + uuid.uuid4().hex + ".pending")
        subprocess.run(
            [
                str(paddle_python),
                "scripts/bbox_ocr_diagnostic.py",
                str(paddle_dir),
                str(root / "ocr-inputs.jsonl"),
                str(stage),
            ],
            check=True,
        )
        observed = rows(stage)
        if [r["id"] for r in observed] != [r["id"] for r in inputs]:
            raise ValueError("incomplete OCR development predictions")
        atomic_new(root / "ocr.jsonl", stage.read_bytes())
        stage.unlink()
    traces = []
    tally = Counter()
    for input_, target in zip(inputs, truth):
        if input_["id"] != target["id"]:
            raise ValueError("development input order differs from truth")
        result = subprocess.check_output(
            [
                "target/release/sicu",
                "--threads",
                "4",
                "screen_bbox",
                "trace",
                "--checkpoint",
                str(detector),
                "--image",
                input_["image"],
            ]
        )
        row = json.loads(result)
        row["id"] = input_["id"]
        tally.update(trace_counts(row["trace"], target["bbox"], row["production"]))
        traces.append(row)
    atomic_new(report / "development-traces.jsonl.gz", gzip.compress(lines(traces), mtime=0))
    atomic_new(
        report / "stage-changes.json", json.dumps(tally, sort_keys=True, indent=2).encode() + b"\n"
    )
    diagnostic_lock = dict(
        archive=str(cache),
        truth_sha256=lock["truth_sha256"],
        trace_sha256=sha(report / "development-traces.jsonl.gz"),
        ocr_sha256=sha(root / "ocr.jsonl"),
        models={name: sha(root / name / "predictions.jsonl") for name, _, _ in modes},
    )
    atomic_new(
        report / "diagnostics-lock.json",
        json.dumps(diagnostic_lock, sort_keys=True, indent=2).encode() + b"\n",
    )
    from recount_bbox_diagnostics import recount

    atomic_new(
        report / "diagnostic-controls.json",
        json.dumps(recount(report), sort_keys=True, indent=2).encode() + b"\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "report", "paddle_python", "paddle_dir"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.cache, args.report, args.paddle_python, args.paddle_dir)
