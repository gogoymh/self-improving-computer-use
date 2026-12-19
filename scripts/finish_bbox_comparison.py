"""Before inference lock one representative model, then seal every arm before scoring."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
import subprocess

from bbox_frozen import ARMS, checked_bytes, indexed, paired_endpoint
from bbox_metrics import score
from freeze_bbox_data import fix_test_size
from check_bbox_runs import verify_training
from check_bbox_splits import verify_data
from run_bbox_blind import atomic_new, run, sha


def archive_reference(source, destination, expected):
    """Keep independently copied reference bytes after the mission worktree is recycled."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            candidate = Path(staging) / source.name
            shutil.copyfile(source, candidate)
            if sha(candidate) != expected:
                raise ValueError("reference payload changed before archival")
            try:
                os.link(candidate, destination)
            except FileExistsError:
                pass
    if sha(destination) != expected:
        raise ValueError("archived reference differs from the frozen payload")
    return destination.resolve()


def lock_test(cache, report):
    verify_data(report)
    selected = verify_training(report)["winner"]
    spec = json.loads((report / "development-lock.json").read_bytes())
    data = fix_test_size(cache, report, selected)
    reference = cache / "reference"
    selector = reference / ("selector-" + spec["selector_fingerprint"])
    for name, digest in spec["selector_files"].items():
        archive_reference(Path(spec["selector_dir"]) / name, selector / name, digest)
    spec["selector_dir"] = str(selector.resolve())
    arms = {}
    for arm, path in [
        (
            "selected_detector",
            cache / "runs" / f"{selected[0]}-{selected[1]}" / "10000/model.safetensors",
        ),
        ("initial", Path("target/wcd87/initial.safetensors")),
        ("tuned", Path("artifacts/screen-bbox-v1/model.safetensors")),
    ]:
        digest = sha(path)
        if arm != "selected_detector":
            path = archive_reference(path, reference / arm / (digest + ".safetensors"), digest)
        arms[arm] = dict(source="bbox", checkpoint=str(path.resolve()), sha256=digest)
    arms.update(tile=dict(source="tile"), screen=dict(source="screen"))
    keys = (
        "binary",
        "binary_sha256",
        "selector_dir",
        "selector_files",
        "selector_fingerprint",
        "warmup",
        "warmup_sha256",
        "environment",
        "extraction_sha256",
    )
    spec = {k: spec[k] for k in keys}
    spec["extraction_sha256"]["extend_bbox_power_reserve.py"] = sha(
        Path("scripts/extend_bbox_power_reserve.py")
    )
    spec.update(
        arms=arms,
        winner=selected,
        inputs_sha256=data["inputs_sha256"],
        truth_sha256=data["truth_sha256"],
        private_inputs_sha256=data["private_inputs_sha256"],
        power=data["power"],
        powered=data["power"]["powered"],
        measurement_order=["initial", "tile", "screen", "tuned", "selected_detector"],
        threads=4,
        candidate_limit=48,
        shortlist_limit=8,
        bootstrap_seed=87,
        repetitions=10000,
        plan_sha256=sha(report / "plan.json"),
        training_sha256=sha(report / "training.json"),
        scorer_hashes={
            p: sha(Path("scripts") / p)
            for p in [
                "bbox_metrics.py",
                "bbox_paired.py",
                "bbox_frozen.py",
                "run_bbox_blind.py",
                "bbox_isolation.py",
            ]
        },
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    atomic_new(report / "test-lock.json", json.dumps(spec, indent=2, sort_keys=True).encode() + b"\n")


def execute(cache, report):
    # Require a committed pre-inference lock. This entry point never commits or publishes.
    rel = (report / "test-lock.json").resolve().relative_to(Path.cwd().resolve())
    locked = subprocess.check_output(["git", "show", f"HEAD:{rel}"])
    if locked != (report / "test-lock.json").read_bytes():
        raise ValueError("test lock differs from committed bytes")
    spec = json.loads(locked)
    from bbox_development import measurement_environment

    if measurement_environment() != spec["environment"]:
        raise ValueError("final measurement environment changed")
    for name, digest in {**spec["scorer_hashes"], **spec["extraction_sha256"]}.items():
        checked_bytes(Path("scripts") / name, digest)
    checked_bytes(report / "plan.json", spec["plan_sha256"])
    checked_bytes(report / "training.json", spec["training_sha256"])
    for arm in spec["measurement_order"]:
        run(report, cache / "evaluation-pool", arm)
    seal = {arm: sha(report / (arm + ".jsonl")) for arm in ARMS}
    sealed = report / "prediction-hashes.json"
    if sealed.exists():
        if json.loads(sealed.read_bytes()) != seal:
            raise ValueError("sealed rows changed")
    else:
        atomic_new(sealed, json.dumps(seal, indent=2, sort_keys=True).encode() + b"\n")
    truth = indexed(checked_bytes(report / "truth.jsonl", spec["truth_sha256"]))
    metrics = {
        arm: score(indexed(checked_bytes(report / (arm + ".jsonl"), seal[arm])), truth) for arm in ARMS
    }
    for name, data in [("arm-results", metrics), ("primary-result", paired_endpoint(report))]:
        (report / (name + ".json")).write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "execute"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    (lock_test if args.mode == "lock" else execute)(args.cache, args.report)
