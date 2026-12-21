"""Train the single YOLOX-S experiment with augmentation and effective batch eight."""

import argparse
import json
import subprocess
from pathlib import Path

from check_bbox_repair import dev_truth, verify_predictions
from run_bbox_repair import OUTPUT as o, PROJECT, digest
from bbox_repair_paths import seal


def evaluate(path):
    binary = PROJECT / "target/release/examples/bbox_standalone"
    weights = path / "model.safetensors"
    state = json.loads((path / "state.json").read_bytes())
    if state["weights"] != digest(weights):
        raise ValueError("Checkpoint fingerprint differs from its training state")
    predictions = path / "development-boxes.jsonl"
    if not predictions.exists():
        subprocess.run(
            [binary, "--checkpoint", weights, "--inputs", o / "dev-inputs.jsonl",
             "--output", predictions, "--device", state["config"]["device"]],
            check=True,
        )
    result = dict(
        score=verify_predictions(predictions, dev_truth(), state["weights"]),
        predictions=digest(predictions), weights=state["weights"], predictor=digest(binary),
    )
    seal(path / "development.json", (json.dumps(result, sort_keys=True) + "\n").encode())


def expected_model_kind(activation):
    if activation == "squared-relu":
        return "yolox-s-relu2-v1"
    if activation == "silu":
        return "yolox-s-v1"
    raise ValueError(f"unsupported YOLOX activation: {activation}")


def within(path, root):
    """Whether `path` is `root` or lies beneath it, after links are resolved."""
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def frozen_records():
    """Directories that hold sealed records and must never be written again."""
    return [o / "yolox-mosaic-batched"]


def refuse_frozen(path):
    for root in frozen_records():
        if within(path, root):
            raise ValueError(f"refusing to write {path}: it lies in the frozen record {root}")


def check_activation(path, activation):
    """Refuse an existing checkpoint that was trained with another activation."""
    state_path = path / "state.json"
    state = json.loads(state_path.read_bytes()) if state_path.is_file() else {}
    saved = state.get("activation") or state.get("config", {}).get("activation")
    kind = state.get("model_kind")
    if saved != activation or kind != expected_model_kind(activation):
        raise ValueError(
            f"existing checkpoint {path} has activation {saved!r} ({kind!r}), "
            f"not {activation!r}; choose another --output-dir"
        )


def default_output_dir(activation):
    if activation == "squared-relu":
        return o / "yolox-relu2-batched"
    if activation == "silu":
        return o / "yolox-silu-batched"
    raise ValueError(f"unsupported YOLOX activation: {activation}")


def run(resume, activation="squared-relu", output_dir=None, micro_batch=None,
        dtype="f32", accumulation=8):
    if accumulation < 1 or (micro_batch is not None and not 1 <= micro_batch <= accumulation):
        raise ValueError("expected a positive accumulation and a micro-batch within it")
    model_kind = expected_model_kind(activation)
    directory = output_dir if output_dir is not None else default_output_dir(activation)
    refuse_frozen(directory)
    directory.mkdir(parents=True, exist_ok=True)
    binary = Path(__file__).resolve().parents[1] / "target/release/sicu"
    cursor = 0
    if resume:
        state = json.loads((resume / "state.json").read_bytes())
        cursor = state["exposures"]
        saved_act = state.get("activation") or state["config"].get("activation", "silu")
        transition = "mosaic_from" not in state["config"]
        if ((transition and cursor % accumulation) or state["model_kind"] != model_kind
                or saved_act != activation):
            raise ValueError(
                "mosaic transition requires a completed YOLOX-S optimizer batch with matching activation"
            )
    origin = state["config"].get("mosaic_from", cursor) if resume else 0
    for epoch in range(cursor // 10000 + 1, 6):
        end = epoch * 10000
        while cursor < end:
            # Save the first real mixed-batch update, then checkpoint in blocks.
            target = min(
                cursor + accumulation if cursor == origin else (cursor // 1024 + 1) * 1024, end
            )
            path = directory / str(target)
            for written in (path, directory / f"{target}-command.json", directory / f"{target}.log"):
                refuse_frozen(written)
            command = [
                str(binary),
                "screen_bbox",
                "experiment-train",
                "--dataset",
                str(o / "D.json"),
                "--yolox-checkpoint",
                str(o / "yolox-s-42.safetensors"),
                "--yolox-activation",
                activation,
                "--output",
                str(path),
                "--device",
                "metal",
                "--threads",
                "4",
                "--concurrent-batch",
                "--accumulation",
                str(accumulation),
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
            if micro_batch is not None:
                command += ["--micro-batch", str(micro_batch)]
            if dtype != "f32":
                command += ["--dtype", dtype]
            if resume:
                command += ["--resume", str(resume)]
            seal(directory / f"{target}-command.json", json.dumps(command).encode())
            if path.exists():
                check_activation(path, activation)
            else:
                print(f"Training {cursor} to {target}", flush=True)
                with (directory / f"{target}.log").open("a") as log:
                    subprocess.run(command, stdout=log, stderr=log, check=True)
            evaluate(path)
            resume, cursor = path, target
        print(f"Epoch {epoch} training complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--activation",
        choices=("squared-relu", "silu"),
        default="squared-relu",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--dtype", choices=("f32", "bf16"), default="f32")
    parsed = parser.parse_args()
    run(parsed.resume, activation=parsed.activation, output_dir=parsed.output_dir,
        micro_batch=parsed.micro_batch, dtype=parsed.dtype, accumulation=parsed.accumulation)
