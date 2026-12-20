"""Run all predeclared conditions; checkpoint at exposure boundaries and evaluate reloads."""

import argparse
from pathlib import Path
import json
import subprocess
import time
import uuid

from bbox_development import predict
from bbox_interval import evaluate
from bbox_training_summary import summarize, development
from check_bbox_runs import choose_representatives
from run_bbox_blind import sha, atomic_new


def reproduce_wcd90(cache, report):
    if not (report / "diagnostics-lock.json").is_file():
        raise ValueError("pretraining development diagnostics are missing")
    for name in ["data", "diagnostics"]:
        subprocess.run(["python3", "scripts/check_bbox_experiment.py", name], check=True)
    for name in ("plan.json", "data-lock.json", "development-lock.json", "diagnostics-lock.json"):
        path = report / name
        rel = path.resolve().relative_to(Path.cwd().resolve())
        if subprocess.check_output(["git", "show", f"HEAD:{rel}"]) != path.read_bytes():
            raise ValueError(f"pretraining lock not committed: {name}")
    initialized = Path("target/wcd87/initial.safetensors")
    plan = json.loads((report / "plan.json").read_bytes())
    settings = plan["primary_training_settings"]
    runs = []
    binary = Path("target/release/sicu").resolve()
    from shutil import copy2

    pinned = cache / "runs" / ("sicu-primary-" + sha(binary))
    if not pinned.exists():
        copy2(binary, pinned)
    if sha(pinned) != sha(binary):
        raise ValueError("training executable changed")
    binary = pinned
    secondary = plan["secondary_budget"]
    primary = [
        (condition, seed, 10000, True) for seed in plan["training_seeds"] for condition in "ABCDE"
    ]
    budget_control = (secondary["condition"], secondary["seed"], secondary["exposures"], False)
    for condition, seed, target, eligible in [*primary, budget_control]:
        dataset = cache / "training" / f"{'D' if condition == 'E' else condition}.json"
        segments = []
        previous = None
        best_recall = None
        label = f"{condition}-{seed}" if eligible else f"{condition}-{seed}-2x"
        run_dir = cache / "runs" / label
        run_dir.mkdir(exist_ok=True)
        for exposure in range(2000, target + 1, 2000):
            dest = run_dir / str(exposure)
            if not dest.is_dir():
                cmd = [
                    str(binary),
                    "--threads",
                    "4",
                    "screen_bbox",
                    "experiment-train",
                    "--dataset",
                    str(dataset),
                    "--device",
                    "cpu",
                    "--accumulation",
                    "1",
                    "--no-augmentation",
                    "--seed",
                    str(seed),
                    "--schedule-exposures",
                    str(target),
                    "--warmup",
                    str(settings["warmup"]),
                    "--memory-mib",
                    str(settings["memory_mib"]),
                    "--learning-rate",
                    str(settings["learning_rate"]),
                    "--exposures",
                    str(exposure),
                    "--output",
                    str(dest),
                ]
                if condition != "E":
                    cmd += ["--anchor-checkpoint", str(initialized)]
                if previous:
                    cmd += ["--resume", str(previous)]
                attempt = uuid.uuid4().hex
                attempts = run_dir / "attempts.jsonl"

                def record(event):
                    with attempts.open("a") as stream:
                        stream.write(
                            json.dumps(dict(id=attempt, exposures=exposure, **event), sort_keys=True)
                            + "\n"
                        )

                record(dict(event="start", command=cmd, unix_time=time.time()))
                started = time.monotonic()
                with (run_dir / "attempts.log").open("a") as log:
                    result = subprocess.run(cmd, stdout=log, stderr=log)
                    log.write(f"exposures={exposure} exit={result.returncode}\n")
                    record(
                        dict(
                            event="exit", wall_seconds=time.monotonic() - started, code=result.returncode
                        )
                    )
                    result.check_returncode()
            state = json.loads((dest / "state.json").read_bytes())
            if (
                state["exposures"] != exposure
                or state["config"]["dataset"] != sha(dataset)
                or state["weights"] != sha(dest / "model.safetensors")
            ):
                raise ValueError("incompatible existing segment")
            previous = dest
            # Measure every checkpoint after reloading. Only the terminal checkpoint
            # can enter the primary selection, regardless of intermediate scores.
            evaluation = run_dir / f"dev-{exposure}"
            if exposure == target:
                metrics = predict(cache, report, "bbox", dest / "model.safetensors", evaluation)
                measured = dict(development_hits=metrics["hits"], development_p95_ms=metrics["p95_ms"])
            else:
                measured = evaluate(cache, report, binary, dest / "model.safetensors", evaluation, device="cpu")
            if "center_hits" in measured and (
                best_recall is None or measured["center_hits"] > best_recall["center_hits"]
            ):
                best_recall = dict(
                    exposure=exposure, center_hits=measured["center_hits"], weights=state["weights"]
                )
            validation = dict(
                state_sha256=sha(dest / "state.json"),
                exposure=exposure,
                measurement=measured,
                best_intermediate_recall=best_recall,
                rows_sha256=sha(evaluation / "predictions.jsonl"),
            )
            atomic_new(dest / "validation.json", json.dumps(validation, sort_keys=True).encode() + b"\n")
            segments.append(
                dict(
                    validation_sha256=sha(dest / "validation.json"),
                    path=str(dest.relative_to(cache)),
                    state_sha256=sha(dest / "state.json"),
                    log_sha256=sha(dest / "training.jsonl"),
                    development_sha256=sha(evaluation / "predictions.jsonl"),
                    **measured,
                )
            )
        recorded = report / "development"
        recorded.mkdir(exist_ok=True)
        out = recorded / f"{label}.jsonl"
        out.write_bytes((evaluation / "predictions.jsonl").read_bytes())
        observed = dict(
            condition=condition,
            seed=seed,
            config=state["config"],
            dataset_path=str(dataset.relative_to(cache)),
            segments=segments,
            development_path=str(out.relative_to(report)),
            development_sha256=sha(out),
            hits=metrics["hits"],
            p95_ms=metrics["p95_ms"],
        )
        observed["attempts_path"] = str((run_dir / "attempts.jsonl").relative_to(cache))
        observed["attempts_sha256"] = sha(run_dir / "attempts.jsonl")
        observed["process_log_sha256"] = sha(run_dir / "attempts.log")
        observed["log_summary"] = summarize(cache, observed)
        if eligible:
            runs.append(observed)
        else:
            budget_result = observed
    reps, winner = choose_representatives(runs)
    (report / "training.json").write_text(
        json.dumps(
            dict(
                archive=str(cache),
                binary_sha256=sha(binary),
                binary_path=str(binary.relative_to(cache)),
                secondary=budget_result,
                runs=runs,
                development=development(runs),
                representatives=reps,
                winner=winner,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def main():
    import platform
    import shutil
    import sys

    if sys.argv[1:2] == ["repair"]:
        from run_bbox_repair import run

        parser = argparse.ArgumentParser(description="Run the screenshot-only detector comparison")
        parser.add_argument("architecture",choices=("anchor","wide"))
        run(parser.parse_args(sys.argv[2:]).architecture)
        return
    if sys.argv[1:2] == ["reproduce-wcd90"]:
        parser = argparse.ArgumentParser(description="Replay the frozen WCD-90 conditions")
        parser.add_argument("cache", type=Path)
        parser.add_argument("report", type=Path)
        args = parser.parse_args(sys.argv[2:] if sys.argv[1] == "reproduce-wcd90" else None)
        reproduce_wcd90(args.cache, args.report)
        return
    command = ["cargo", "run", "--locked", "--release", "-p", "sicu-cli"]
    if platform.system() == "Darwin":
        command += ["--features", "metal"]
    elif shutil.which("nvcc") or shutil.which("nvidia-smi"):
        command += ["--features", "cuda"]
    subprocess.run(command + ["--", "screen_bbox", "experiment-train", *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()
