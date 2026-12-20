"""Replay legacy 2K anchor conditions on the 300-screen development cohort."""

import json
import subprocess
from check_bbox_repair import dev_truth, verify_predictions
from finish_bbox_repair import LEGACY
from run_bbox_repair import CACHE, OUTPUT, PUBLIC, REPORT, digest, rows


def historical():
    truth = dev_truth()
    directory = OUTPUT / "historical"
    directory.mkdir(exist_ok=True)
    results = {}
    for condition in ("B", "C"):
        for seed in (17, 42, 87):
            arm = f"{condition}-{seed}"
            checkpoint = CACHE / "runs" / arm / "10000/model.safetensors"
            sealed = rows(REPORT / "development" / (arm + ".jsonl"))
            weight = digest(checkpoint)
            if any(r["detector"] != weight for r in sealed):
                raise ValueError("incorrect historical checkpoint")
            path = directory / (arm + ".jsonl")
            if not path.exists():
                subprocess.run(
                    [
                        LEGACY,
                        "--checkpoint",
                        checkpoint,
                        "--inputs",
                        OUTPUT / "dev-inputs.jsonl",
                        "--device",
                        "metal",
                        "--output",
                        path,
                    ],
                    check=True,
                )
            results[arm] = dict(
                weights=weight,
                sha256=digest(path),
                score=verify_predictions(path, truth, weight),
            )
    return results


if __name__ == "__main__":
    (PUBLIC / "historical.json").write_text(
        json.dumps(historical(), sort_keys=True, indent=2) + "\n"
    )
