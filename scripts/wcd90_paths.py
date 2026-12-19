"""Locate WCD-90 storage without changing paths in historical receipts."""

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
STORAGE = Path("data/cache/wcd90-sources")
LEGACY = Path.home() / "Preconquer/archive/wcd90-sources"


@lru_cache(maxsize=1)
def main_project():
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=PROJECT, text=True
    )
    return Path(common.strip()).parent


@lru_cache(maxsize=1)
def historical_archive():
    lock = PROJECT / "reports/wcd90/data-lock.json"
    return Path(json.loads(lock.read_bytes())["archive"]).expanduser()


def recorded_path(value):
    path = Path(value).expanduser()
    for prefix in (LEGACY, STORAGE, historical_archive()):
        if path.is_relative_to(prefix) and ".." not in path.parts:
            local = PROJECT / STORAGE
            root = local if local.is_dir() else main_project() / STORAGE
            return root / path.relative_to(prefix)
    return path


def verify_frozen_script(path, digest, revision):
    """Check both revisions when auditing a receipt predating the storage adapter."""
    from bbox_frozen import checked_bytes

    original_digest = "dfb92780e671eee157793730532b36f1d269046f4fc8ed1c645b540ea8f9caec"
    if path.name == "bbox_frozen.py" and digest == original_digest:
        original = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/bbox_frozen.py"], cwd=PROJECT
        )
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError("frozen scorer differs from its recorded revision")
        digest = "a7c4121621c09043590105740e567d8e976138cb3e0fe8ce75091fe65395286e"
    checked_bytes(path, digest)
