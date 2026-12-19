"""Verify the relocated private WCD-90 dataset and training checkpoints."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from bbox_frozen import ROOT, checked_bytes
from wcd90_paths import LEGACY, PROJECT, STORAGE, main_project, recorded_path, verify_frozen_script


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    root = main_project() / STORAGE
    require(root.is_dir() and not root.is_symlink(), "missing permanent WCD-90 directory")
    require(not os.path.lexists(LEGACY), "legacy storage still exists")
    lock = json.loads((ROOT / "data-lock.json").read_bytes())
    training = root / "training"
    catalog = checked_bytes(ROOT / "train-identities.jsonl", lock["identity_sha256"]["train"])
    images = {p.name for p in training.glob("*.image")}
    require(len(images) == 10000, "unexpected training image count")
    for line in catalog.splitlines():
        row = json.loads(line)
        filename = row["rgb_sha256"] + ".image"
        images.remove(filename)
        checked_bytes(training / filename, row["source_sha256"])
    require(not images, "uncatalogued training images")
    cohort = json.loads(checked_bytes(training / "C.json", lock["training_inputs"]["C"]))["images"]
    require(len(cohort) == 2000 and sum(len(r["boxes"]) for r in cohort) == 17876, "wrong C cohort")
    final = json.loads((ROOT / "test-lock.json").read_bytes())
    runs = json.loads(checked_bytes(ROOT / "training.json", final["training_sha256"]))["runs"]
    directories = set()
    for run in runs:
        segment = run["segments"][-1]
        directory = root / segment["path"]
        directories.add(directory)
        digest = segment["state_sha256"]
        state = json.loads(checked_bytes(directory / "state.json", digest))
        require((directory / "state.sha256").read_text().strip() == digest, "wrong resume checksum")
        checked_bytes(directory / "model.safetensors", state["weights"])
        checked_bytes(directory / "optimizer.safetensors", state["optimizer"])
        checked_bytes(directory / "training.jsonl", segment["log_sha256"])
    require(len(directories) == len(runs) == 15, "wrong terminal checkpoint count")
    print("Verified 10000 images, 2000 C screens, 17876 boxes and 15 terminal checkpoints.")


def git_ignore():
    main = main_project()
    listing = subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=PROJECT, text=True)
    integration = next(
        Path(block.splitlines()[0].removeprefix("worktree "))
        for block in listing.strip().split("\n\n")
        if "branch refs/heads/preconquer-gogoymh" in block.splitlines()
    )
    for checkout in (main, integration, PROJECT):
        cache = checkout / STORAGE
        require(cache.samefile(main / STORAGE), f"wrong storage directory in {checkout}")
        for sample in (STORAGE / "training/C.json", STORAGE / "runs/B-87/10000/model.safetensors"):
            require((checkout / sample).samefile(main / sample), f"different file in {checkout}")
            # Git will not traverse a directory symlink when matching ignore rules.
            probe = STORAGE if cache.is_symlink() else sample
            subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=checkout, check=True)
        tracked = subprocess.check_output(["git", "ls-files", "--", str(STORAGE)], cwd=checkout)
        require(not tracked, f"tracked WCD-90 storage in {checkout}")
    print("Verified shared files and Git exclusions in all three checkouts.")


def test_paths():
    cache = main_project() / STORAGE
    for path in (LEGACY, STORAGE):
        require(recorded_path(path).samefile(cache), "wrong archive")
        require(recorded_path(path / "training/C.json").samefile(cache / "training/C.json"), "wrong file")
    for path in (LEGACY.with_name("wcd90-sources-backup"), LEGACY.parent / "other/data"):
        require(recorded_path(path) == path, "unrelated archive redirected")
    lock = json.loads((ROOT / "test-lock.json").read_bytes())
    for name, digest in {**lock["scorer_hashes"], **lock["extraction_sha256"]}.items():
        verify_frozen_script(PROJECT / "scripts" / name, digest, lock["git_head"])
    checked_bytes(recorded_path(lock["binary"]), lock["binary_sha256"])
    for arm in lock["arms"].values():
        if arm["source"] == "bbox":
            checked_bytes(recorded_path(arm["checkpoint"]), arm["sha256"])
    try:
        checked_bytes(recorded_path(LEGACY / "training/C.json"), "0" * 64)
    except ValueError:
        pass
    else:
        raise ValueError("incorrect hash accepted")
    print("Verified legacy paths, unrelated archives and digest rejection.")


if __name__ == "__main__":
    commands = {"verify": verify, "git-ignore": git_ignore, "test-paths": test_paths}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
