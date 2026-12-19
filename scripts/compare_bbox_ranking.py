"""Evaluate the predeclared source quota on identical weights and development pixels."""

import json
import subprocess

from run_bbox_repair import CACHE, OUTPUT, PUBLIC, REPORT, digest, rows, score


def compare():
    binary = OUTPUT / "grouped-target/release/examples/bbox_standalone"
    checkpoints = {"frozen-C-87": CACHE / "runs/C-87/10000/model.safetensors"}
    for seed in (17, 42, 87):
        checkpoints[f"anchor-C-{seed}-epoch1"] = (
            OUTPUT / f"anchor-C-{seed}-epoch1/model.safetensors"
        )
    results = {}
    for name, weights in checkpoints.items():
        if not weights.exists():
            raise FileNotFoundError(weights)
        dst = OUTPUT / ("grouped-" + name + ".jsonl")
        if not dst.exists():
            subprocess.run(
                [
                    binary,
                    "--checkpoint",
                    weights,
                    "--inputs",
                    OUTPUT / "dev-inputs.jsonl",
                    "--output",
                    dst,
                    "--device",
                    "metal",
                ],
                check=True,
            )
        truth = rows(REPORT / "dev-truth.jsonl")
        after = score(rows(dst), truth)
        if name.startswith("frozen"):
            before = json.loads(
                (PUBLIC / "frozen-C-87-new-proposals-stages.json").read_bytes()
            )["counts"]["all"]["top48"] / len(truth)
        else:
            before = score(rows(weights.parent / "development-boxes.jsonl"), truth)[
                "recall48"
            ]
        results[name] = dict(
            weights=digest(weights),
            predictor=digest(binary),
            predictions=digest(dst),
            before_recall48=before,
            after=after,
        )
        print(name, before, after["recall48"], flush=True)
    (PUBLIC / "grouped-ranking.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    compare()
