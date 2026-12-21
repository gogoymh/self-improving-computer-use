"""Measure 8-image Metal first-batch training for YOLOX-S SiLU vs fused Squared ReLU (WCD-100)."""

import argparse
import hashlib
import json
import math
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from wcd90_paths import PROJECT, main_project

# Measurement runs live apart from training outputs (data/cache/wcd95/yolox-*-batched).
MEASURE_DIR = Path("data/cache/wcd100-measure")


def within(path: Path, root: Path) -> bool:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def refuse_shared(path: Path, data_root: Path) -> None:
    """Refuse a path inside a training output or a frozen record, after links are resolved."""
    for name in ("yolox-mosaic-batched", "yolox-relu2-batched", "yolox-silu-batched"):
        for base in {data_root, PROJECT / "data/cache/wcd95"}:
            if within(path, base / name):
                raise ValueError(f"refusing to write {path}: it lies in {base / name}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate_wcd95_data() -> Path:
    local = PROJECT / "data/cache/wcd95"
    if (local / "D.json").is_file() and (local / "yolox-s-42.safetensors").is_file():
        return local
    shared = main_project() / "data/cache/wcd95"
    if (shared / "D.json").is_file() and (shared / "yolox-s-42.safetensors").is_file():
        return shared
    raise FileNotFoundError("could not locate data/cache/wcd95/{D.json,yolox-s-42.safetensors}")


def load_safetensors_raw(path: Path):
    with path.open("rb") as stream:
        header_len = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_len))
        payload = stream.read()
    header.pop("__metadata__", None)
    return header, payload


def strip_yolox_prefix(key: str) -> str:
    for prefix in ("yolox_s_relu2_v1.", "yolox_s_v1."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    raise ValueError(f"unexpected YOLOX key prefix: {key}")


def check_safetensors_finite(path: Path) -> tuple[bool, int]:
    header, payload = load_safetensors_raw(path)
    scalars = 0
    for key, entry in header.items():
        dtype = entry["dtype"]
        start, end = entry["data_offsets"]
        raw = payload[start:end]
        if dtype == "F32":
            count = (end - start) // 4
            values = struct.unpack(f"<{count}f", raw)
            if not all(math.isfinite(v) for v in values):
                return True, scalars
            scalars += count
        elif dtype == "I64":
            count = (end - start) // 8
            struct.unpack(f"<{count}q", raw)
            scalars += count
        else:
            raise ValueError(f"unexpected dtype {dtype} in {path}:{key}")
    return False, scalars


def build_command(binary: Path, dataset: Path, init_weights: Path, output: Path, activation: str) -> list[str]:
    cmd = [
        str(binary),
        "screen_bbox",
        "experiment-train",
        "--dataset",
        str(dataset),
        "--yolox-checkpoint",
        str(init_weights),
        "--output",
        str(output),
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
        "8",
        "--schedule-exposures",
        "50000",
        "--warmup",
        "200",
        "--memory-mib",
        "4096",
        "--mosaic-from",
        "0",
    ]
    if activation != "default":
        cmd += ["--yolox-activation", activation]
    return cmd


def inspect_run(run_dir: Path, init_weights: Path, expected_prefix: str) -> dict:
    state = json.loads((run_dir / "state.json").read_bytes())
    log = [json.loads(line) for line in (run_dir / "training.jsonl").read_bytes().splitlines()]
    if len(log) != 8:
        raise ValueError(f"expected 8 exposure rows, got {len(log)}")

    init_header, init_payload = load_safetensors_raw(init_weights)
    out_header, out_payload = load_safetensors_raw(run_dir / "model.safetensors")

    if not all(k.startswith(expected_prefix) for k in out_header):
        raise ValueError(f"checkpoint keys did not all start with {expected_prefix}")

    before_conv = {
        strip_yolox_prefix(k): init_payload[slice(*v["data_offsets"])]
        for k, v in init_header.items()
        if k.endswith(".conv.weight")
    }
    after_conv = {
        strip_yolox_prefix(k): out_payload[slice(*v["data_offsets"])]
        for k, v in out_header.items()
        if k.endswith(".conv.weight")
    }
    if before_conv.keys() != after_conv.keys():
        raise ValueError("convolution weight key set changed")
    changed_conv = sum(before_conv[k] != after_conv[k] for k in before_conv)

    before_trainable = {
        strip_yolox_prefix(k): init_payload[slice(*v["data_offsets"])]
        for k, v in init_header.items()
        if not k.endswith(".running_mean") and not k.endswith(".running_var")
    }
    after_trainable = {
        strip_yolox_prefix(k): out_payload[slice(*v["data_offsets"])]
        for k, v in out_header.items()
        if not k.endswith(".running_mean") and not k.endswith(".running_var")
    }
    changed_trainable = sum(before_trainable[k] != after_trainable[k] for k in before_trainable)

    weights_nonfinite, weight_scalars = check_safetensors_finite(run_dir / "model.safetensors")
    opt_nonfinite, opt_scalars = check_safetensors_finite(run_dir / "optimizer.safetensors")

    losses = [row["loss"] for row in log]
    cls_losses = [row["classification"] for row in log]
    reg_losses = [row["regression"] for row in log]
    grad_norm = log[-1]["gradient_norm"]
    log_nonfinite = not (
        all(math.isfinite(x) for x in losses + cls_losses + reg_losses)
        and grad_norm is not None
        and math.isfinite(grad_norm)
    )

    return {
        "architecture": state["config"]["architecture"],
        "model_kind": state["model_kind"],
        "activation": state.get("activation", state["config"].get("activation")),
        "device": state["config"]["device"],
        "device_reason": state["config"]["device_reason"],
        "exposures": state["exposures"],
        "updates": state["updates"],
        "valid_samples": state["valid_samples"],
        "tensor_prefix": expected_prefix,
        "weights_sha256": state["weights"],
        "optimizer_sha256": state["optimizer"],
        "device_allocated_bytes": max(row["device_allocated_bytes"] for row in log),
        "peak_rss_bytes": max(row["peak_rss_bytes"] for row in log),
        "rss_bytes": max(row["rss_bytes"] for row in log),
        "elapsed_ms_per_image": log[-1]["elapsed_ms"],
        "elapsed_ms_batch_total": log[-1]["elapsed_ms"] * 8.0,
        "mean_loss": statistics.mean(losses),
        "mean_classification_loss": statistics.mean(cls_losses),
        "mean_regression_loss": statistics.mean(reg_losses),
        "last_exposure_loss": losses[-1],
        "per_exposure_loss": losses,
        "gradient_norm": grad_norm,
        "changed_convolutions": changed_conv,
        "total_convolutions": len(before_conv),
        "changed_trainable_tensors": changed_trainable,
        "total_trainable_tensors": len(before_trainable),
        "checked_weight_scalars": weight_scalars,
        "checked_optimizer_scalars": opt_scalars,
        "has_nan_or_inf": bool(weights_nonfinite or opt_nonfinite or log_nonfinite),
        "indices": [row["index"] for row in log],
        "mosaic_sources": [row["mosaic_sources"] for row in log],
        "positives": [row["positives"] for row in log],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT / "reports/wcd100/yolox-squared-relu-first-batch.json",
    )
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    data_root = locate_wcd95_data()
    dataset = data_root / "D.json"
    init_weights = data_root / "yolox-s-42.safetensors"
    binary = PROJECT / "target/release/sicu"
    if not binary.is_file():
        raise FileNotFoundError(f"missing release binary: {binary}")

    frozen_wcd95 = data_root / "yolox-mosaic-batched/8/state.json"
    frozen_before = sha256_file(frozen_wcd95) if frozen_wcd95.is_file() else None

    # A run of its own under a measurement-only directory: never the training output
    # (train_yolox_s.default_output_dir), never a frozen record, and nothing existing is removed.
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_root = PROJECT / MEASURE_DIR / stamp
    silu_out = run_root / "silu/8"
    relu2_out = run_root / "relu2/8"
    for target in (silu_out, relu2_out):
        refuse_shared(target, data_root)
        if target.exists():
            raise FileExistsError(f"measurement output already exists: {target}")
    print(f"Measurement checkpoints go to {run_root}", flush=True)

    # Wait for host available unified memory before each 21 GiB Metal subprocess and retry
    # cleanly if concurrent host builds cause transient memory pressure (SIGTERM).
    def wait_for_headroom(min_gib: float = 16.0, timeout_s: float = 30.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            vm = subprocess.check_output(["vm_stat"], text=True)
            pages = {
                m.group(1): int(m.group(2))
                for m in re.finditer(r"Pages (free|inactive|speculative):\s+(\d+)\.", vm)
            }
            avail_gib = sum(pages.values()) * 16384 / (1024**3)
            if avail_gib >= min_gib:
                return
            time.sleep(1.5)

    def run_checked(cmd: list[str], output_dir: Path):
        # Only partial runs inside the scratch directory are ever removed.
        if not within(output_dir, tmp_path):
            raise ValueError(f"refusing to train outside the scratch directory: {output_dir}")
        for attempt in range(4):
            if output_dir.exists():
                shutil.rmtree(output_dir)
            wait_for_headroom()
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL)
            time.sleep(2.5)
            if proc.returncode == 0:
                return
            if proc.returncode != -15 or attempt == 3:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
            time.sleep(4.0)

    def keep(cmd: list[str], scratch: Path, target: Path):
        """Train in the scratch directory, then copy the finished run to its own new place."""
        run_checked(build_command(binary, dataset, init_weights, scratch, cmd), scratch)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(scratch, target)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, act in enumerate(("silu", "default")):
            wdir = tmp_path / f"warm-{idx}"
            run_checked(build_command(binary, dataset, init_weights, wdir, act), wdir)

        # Canonical artifact runs (trial 1) + additional timed trials in tempdir.
        silu_times = []
        relu2_times = []
        silu_mem = []
        relu2_mem = []

        keep("silu", tmp_path / "canonical-silu", silu_out)
        keep("default", tmp_path / "canonical-relu2", relu2_out)

        silu_summary = inspect_run(silu_out, init_weights, "yolox_s_v1.")
        relu2_summary = inspect_run(relu2_out, init_weights, "yolox_s_relu2_v1.")
        silu_times.append(silu_summary["elapsed_ms_per_image"])
        relu2_times.append(relu2_summary["elapsed_ms_per_image"])
        silu_mem.append(silu_summary["device_allocated_bytes"])
        relu2_mem.append(relu2_summary["device_allocated_bytes"])

        for t in range(1, args.trials):
            # Alternate execution order across trials to eliminate ordering drift.
            order = ("default", "silu") if t % 2 == 1 else ("silu", "default")
            for act in order:
                out_dir = tmp_path / f"trial-{t}-{act}"
                run_checked(build_command(binary, dataset, init_weights, out_dir, act), out_dir)
                prefix = "yolox_s_v1." if act == "silu" else "yolox_s_relu2_v1."
                info = inspect_run(out_dir, init_weights, prefix)
                if act == "silu":
                    silu_times.append(info["elapsed_ms_per_image"])
                    silu_mem.append(info["device_allocated_bytes"])
                else:
                    relu2_times.append(info["elapsed_ms_per_image"])
                    relu2_mem.append(info["device_allocated_bytes"])

    if silu_summary["indices"] != relu2_summary["indices"] or (
        silu_summary["mosaic_sources"] != relu2_summary["mosaic_sources"]
    ):
        raise ValueError("batch ordering or mosaic composition differed between SiLU and Squared ReLU")
    if silu_summary["has_nan_or_inf"] or relu2_summary["has_nan_or_inf"]:
        raise ValueError("NaN or Inf detected in weights, optimizer moments, or losses")
    if frozen_before is not None and sha256_file(frozen_wcd95) != frozen_before:
        raise ValueError("frozen WCD-95 record changed")

    silu_summary["trials_elapsed_ms_per_image"] = silu_times
    silu_summary["median_elapsed_ms_per_image"] = statistics.median(silu_times)
    silu_summary["trials_device_allocated_bytes"] = silu_mem

    relu2_summary["trials_elapsed_ms_per_image"] = relu2_times
    relu2_summary["median_elapsed_ms_per_image"] = statistics.median(relu2_times)
    relu2_summary["trials_device_allocated_bytes"] = relu2_mem

    mem_diff = relu2_summary["device_allocated_bytes"] - silu_summary["device_allocated_bytes"]
    rss_diff = relu2_summary["peak_rss_bytes"] - silu_summary["peak_rss_bytes"]
    canonical_ms_diff = (
        relu2_summary["elapsed_ms_per_image"] - silu_summary["elapsed_ms_per_image"]
    )
    median_ms_diff = (
        relu2_summary["median_elapsed_ms_per_image"] - silu_summary["median_elapsed_ms_per_image"]
    )

    report = {
        "schema": "sicu-wcd100-yolox-activation-comparison/1",
        "ticket": "WCD-100",
        "protocol": {
            "seed": 42,
            "order_seed": 42,
            "exposures": 8,
            "effective_batch": 8,
            "concurrent_images": 8,
            "optimizer_steps": 1,
            "learning_rate_base": 0.0003,
            "learning_rate_step1": 0.000012,
            "schedule_exposures": 50000,
            "warmup": 200,
            "mosaic_from": 0,
            "threads": 4,
            "device": "metal",
            "dataset_sha256": sha256_file(dataset),
            "initial_yolox_sha256": sha256_file(init_weights),
            "binary_sha256": sha256_file(binary),
            "warmup_runs_per_arm": 1,
            "timed_trials_per_arm": args.trials,
        },
        "shared_batch": {
            "indices": silu_summary["indices"],
            "mosaic_sources": silu_summary["mosaic_sources"],
            "positives": silu_summary["positives"],
        },
        "silu": {
            k: v
            for k, v in silu_summary.items()
            if k not in ("indices", "mosaic_sources", "positives")
        },
        "fused_squared_relu": {
            k: v
            for k, v in relu2_summary.items()
            if k not in ("indices", "mosaic_sources", "positives")
        },
        "delta_relu2_minus_silu": {
            "device_allocated_bytes": mem_diff,
            "device_allocated_gib": mem_diff / (1024**3),
            "device_allocated_pct": (mem_diff / silu_summary["device_allocated_bytes"]) * 100.0,
            "peak_rss_bytes": rss_diff,
            "canonical_elapsed_ms_per_image": canonical_ms_diff,
            "canonical_elapsed_pct": (
                canonical_ms_diff / silu_summary["elapsed_ms_per_image"]
            )
            * 100.0,
            "median_elapsed_ms_per_image": median_ms_diff,
            "median_elapsed_pct": (
                median_ms_diff / silu_summary["median_elapsed_ms_per_image"]
            )
            * 100.0,
            "mean_loss": relu2_summary["mean_loss"] - silu_summary["mean_loss"],
            "last_exposure_loss": (
                relu2_summary["last_exposure_loss"] - silu_summary["last_exposure_loss"]
            ),
            "gradient_norm": relu2_summary["gradient_norm"] - silu_summary["gradient_norm"],
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["delta_relu2_minus_silu"], indent=2))


if __name__ == "__main__":
    main()
