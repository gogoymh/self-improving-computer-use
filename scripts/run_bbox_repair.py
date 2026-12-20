"""Run the locked WCD-95 development experiments, sealing every checkpoint's boxes."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from statistics import mean, median

from replay_bbox_baseline import CACHE, PROJECT, REPORT, inside, iou

from bbox_repair_paths import OUTPUT, seal

PUBLIC = PROJECT / "reports/wcd95"
PLAN = json.loads((PUBLIC / "protocol.json").read_bytes())
CLI = OUTPUT / "study-bin/sicu"
DETECT = OUTPUT / "study-bin/bbox_standalone"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def score(predictions, truths):
    truth = {r["id"]: r for r in truths}
    if (
        len(predictions) != len(truths)
        or {r["id"] for r in predictions} != truth.keys()
        or len(truth) != len(truths)
    ):
        raise ValueError("prediction set differs from truth")
    by_type = defaultdict(list)
    metrics = defaultdict(list)
    for row in predictions:
        t = truth[row["id"]]
        box = t["bbox"]
        proposals = row["boxes"]
        if len(proposals) > 48:
            raise ValueError("budget exceeded")
        overlaps = []
        centers = []
        clicks = []
        for proposal in proposals:
            a, b, c, d = proposal["bbox"]
            if not (
                0 <= a < c <= 1000
                and 0 <= b < d <= 1000
                and 0 <= proposal["confidence"] <= 1
            ):
                raise ValueError("invalid detection")
            overlaps.append(iou([v / 1000 for v in (a, b, c, d)], box))
            centers.append(inside((a + c) / 2000, (b + d) / 2000, box))
            pt = [
                math.floor(min(n - 1, math.floor(v + 0.5) * n / 1000) + 0.5)
                for n, v in zip((t["width"], t["height"]), ((a + c) / 2, (b + d) / 2))
            ]
            clicks.append(inside(*pt, t["bbox_px"]))
        best = max(overlaps, default=0)
        for k in (8, 16, 32, 48):
            metrics[f"recall{k}"].append(max(overlaps[:k], default=0) >= 0.5)
        metrics["mean_best_iou"].append(best)
        metrics["float_center_hit"].append(any(centers))
        metrics["rounded_pixel_hit"].append(any(clicks))
        by_type[t["visual_type"]].append(best)
    times = sorted(r["detector_ms"] for r in predictions)
    return dict(
        n=len(truths),
        **{k: mean(v) for k, v in metrics.items()},
        p50_ms=median(times),
        p95_ms=times[math.ceil(len(times) * 0.95) - 1],
        peak_rss_bytes=max(r["rss_bytes"] for r in predictions),
        types={
            k: dict(n=len(v), recall48=mean(i >= 0.5 for i in v))
            for k, v in by_type.items()
        },
    )


def predict(checkpoint, cohort, inputs):
    path = checkpoint.parent / (cohort + "-boxes.jsonl")
    if not path.exists():
        state = json.loads((checkpoint.parent / "state.json").read_bytes())
        subprocess.run(
            [
                DETECT,
                "--device",
                state["config"]["device"],
                "--checkpoint",
                checkpoint,
                "--inputs",
                inputs,
                "--output",
                path,
            ],
            check=True,
        )
    predictions = rows(path)
    fingerprint = digest(checkpoint)
    if any(r["checkpoint"] != fingerprint for r in predictions):
        raise ValueError("predictions belong to a different checkpoint")
    return predictions


def train(
    name,
    dataset,
    arch,
    seed,
    rate,
    exposures,
    schedule,
    resume=None,
    extra=(),
    batch=8,
    constant=False,
):
    path = OUTPUT / name
    cmd = [
        str(CLI),
        "screen_bbox",
        "experiment-train",
        "--dataset",
        str(dataset),
        "--output",
        str(path),
        "--device",
        "auto",
        "--accumulation",
        str(batch),
        "--threads",
        "4",
        "--exposures",
        str(exposures),
        "--schedule-exposures",
        str(schedule),
        "--warmup",
        str(min(200, schedule // 10)),
        "--seed",
        str(seed),
        "--learning-rate",
        str(rate),
        "--memory-mib",
        "4096",
    ]
    if constant:
        start = cmd.index("--schedule-exposures")
        del cmd[start : start + 4]
    if arch in ("wide", "compact"):
        cmd += ["--" + arch]
    else:
        cmd += [
            "--anchor-checkpoint",
            str(next((CACHE / "reference/initial").glob("*.safetensors"))),
        ]
    if resume:
        cmd += ["--resume", str(resume)]
    cmd += extra
    if not path.exists():
        (OUTPUT / (name + "-command.json")).write_text(json.dumps(cmd))
        with (OUTPUT / (name + ".log")).open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    weight = path / "model.safetensors"
    predictions = predict(weight, "development", OUTPUT / "dev-inputs.jsonl")
    result = score(predictions, rows(REPORT / "dev-truth.jsonl"))
    print(name, result["recall48"], result["mean_best_iou"], flush=True)
    evidence = dict(
        score=result,
        weights=digest(weight),
        state=digest(path / "state.json"),
        log=digest(path / "training.jsonl"),
        predictions=digest(path / "development-boxes.jsonl"),
    )
    seal(
        path / "development.json",
        (json.dumps(evidence, sort_keys=True) + "\n").encode(),
    )
    return result, path


def run(arch):
    probes = []
    for rate in PLAN["pilot_learning_rates"]:
        result, _ = train(
            f"{arch}-probe-{rate}", OUTPUT / "C.json", arch, 42, rate, 128, 128
        )
        probes.append(
            (result["recall48"], result["mean_best_iou"], -result["p95_ms"], rate)
        )
    rate = max(probes)[-1]
    for cohort, size in (("C", 2000), ("D", 10000)):
        for seed in PLAN["seeds"]:
            best = -1
            stale = 0
            resume = None
            for epoch in range(1, 6):
                score_row, resume = train(
                    f"{arch}-{cohort}-{seed}-epoch{epoch}",
                    OUTPUT / (cohort + ".json"),
                    arch,
                    seed,
                    rate,
                    size * epoch,
                    size * 5,
                    resume,
                )
                if score_row["recall48"] >= best + PLAN["minimum_improvement"] - 1e-12:
                    best = score_row["recall48"]
                    stale = 0
                else:
                    stale += 1
                if stale >= PLAN["patience_epochs"]:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=("wide", "anchor"))
    run(parser.parse_args().architecture)
