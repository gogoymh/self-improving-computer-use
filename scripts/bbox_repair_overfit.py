"""Count every original target on the eight real pilot screens after closing predictions."""

import json
import statistics
import subprocess

from replay_bbox_baseline import iou
from run_bbox_repair import CLI, DETECT, OUTPUT, PUBLIC, digest, rows


def audit(replay=False):
    data = json.loads((OUTPUT / "pilot-data.json").read_bytes())["images"]
    inputs = OUTPUT / "overfit-inputs.jsonl"
    content = "".join(
        json.dumps(dict(id=r["sha256"], image=r["image"])) + "\n" for r in data
    )
    if inputs.exists() and inputs.read_text() != content:
        raise ValueError("pilot images changed")
    if not inputs.exists():
        if not replay:
            raise ValueError("missing pilot input")
        inputs.write_text(content)
    truth = {r["sha256"]: [b["bbox"] for b in r["boxes"]] for r in data}
    result = {}
    for name, path in (
        ("initial-wide", OUTPUT / "initial-wide-42.safetensors"),
        ("wide-0.0003", OUTPUT / "wide-pilot-0.0003/model.safetensors"),
        ("wide-0.001", OUTPUT / "wide-pilot-0.001/model.safetensors"),
    ):
        predictions = OUTPUT / f"overfit-{name}.jsonl"
        if not predictions.exists():
            if not replay:
                raise ValueError("missing pilot predictions")
            subprocess.run(
                [
                    DETECT,
                    "--checkpoint",
                    path,
                    "--inputs",
                    inputs,
                    "--output",
                    predictions,
                    "--device",
                    "metal",
                ],
                check=True,
            )
        overlaps = []
        records = rows(predictions)
        if {r["id"] for r in records} != truth.keys() or len(records) != len(data):
            raise ValueError("pilot prediction denominator")
        for r in records:
            if r["checkpoint"] != digest(path) or r["image_sha256"] != r["id"]:
                raise ValueError("pilot prediction provenance")
            for target in truth[r["id"]]:
                overlaps.append(
                    max((iou(b["bbox"], target) for b in r["boxes"]), default=0)
                )
        result[name] = dict(
            screens=len(data),
            labels=len(overlaps),
            mean_best_iou=statistics.mean(overlaps),
            recall48=statistics.mean(v >= 0.5 for v in overlaps),
            weights=digest(path),
            predictions=digest(predictions),
        )
    return result


if __name__ == "__main__":
    for rate in (0.0003, 0.001):
        path = OUTPUT / f"wide-pilot-{rate}"
        if not path.exists():
            subprocess.run(
                [
                    CLI,
                    "screen_bbox",
                    "experiment-train",
                    "--wide",
                    "--device",
                    "auto",
                    "--seed",
                    "42",
                    "--threads",
                    "18",
                    "--accumulation",
                    "8",
                    "--exposures",
                    "128",
                    "--no-augmentation",
                    "--learning-rate",
                    str(rate),
                    "--dataset",
                    OUTPUT / "pilot-data.json",
                    "--output",
                    path,
                ],
                check=True,
            )
    (PUBLIC / "overfit.json").write_text(
        json.dumps(audit(replay=True), sort_keys=True, indent=2) + "\n"
    )
