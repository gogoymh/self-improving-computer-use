"""Train the single YOLOX-S experiment with augmentation and effective batch eight."""

import argparse
import json
import subprocess
from pathlib import Path

from run_bbox_repair import OUTPUT as o
from bbox_repair_paths import seal


def run(resume):
    directory = o / "yolox-mosaic-batched"
    directory.mkdir(parents=True, exist_ok=True)
    binary = Path(__file__).resolve().parents[1] / "target/release/sicu"
    cursor = 0
    if resume:
        state = json.loads((resume / "state.json").read_bytes())
        cursor = state["exposures"]
        if cursor % 8 or state["model_kind"] != "yolox-s-v1":
            raise ValueError(
                "mosaic transition requires a completed YOLOX-S optimizer batch"
            )
    origin = state["config"].get("mosaic_from", cursor) if resume else 0
    for epoch in range(cursor // 10000 + 1, 6):
        end = epoch * 10000
        while cursor < end:
            # Save the first real mixed-batch update, then checkpoint in blocks.
            target = min(
                cursor + 8 if cursor == origin else (cursor // 1024 + 1) * 1024, end
            )
            path = directory / str(target)
            command = [
                str(binary),
                "screen_bbox",
                "experiment-train",
                "--dataset",
                str(o / "D.json"),
                "--yolox-checkpoint",
                str(o / "yolox-s-42.safetensors"),
                "--output",
                str(path),
                "--device",
                "metal",
                "--threads",
                "4",
                "--concurrent-batch",
                "--accumulation",
                "8",
                "--seed",
                "42",
                "--learning-rate",
                "0.0003",
                "--exposures",
                str(target),
                "--schedule-exposures",
                "50000",
                "--warmup",
                "200",
                "--memory-mib",
                "4096",
                "--mosaic-from",
                str(origin),
            ]
            if resume:
                command += ["--resume", str(resume)]
            seal(directory / f"{target}-command.json", json.dumps(command).encode())
            if not path.exists():
                print(f"Training {cursor} to {target}", flush=True)
                with (directory / f"{target}.log").open("a") as log:
                    subprocess.run(command, stdout=log, stderr=log, check=True)
            resume, cursor = path, target
        print(f"Epoch {epoch} training complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args().resume)
