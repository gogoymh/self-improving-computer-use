"""Locate private repair evidence and publish completed receipts without replacement."""

import os
import tempfile
from pathlib import Path
from wcd90_paths import PROJECT, main_project

RELATIVE = Path("data/cache/wcd95")
OUTPUT = PROJECT / RELATIVE
if not OUTPUT.exists() and (main_project() / RELATIVE).exists():
    OUTPUT = main_project() / RELATIVE


def seal(path, body):
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"sealed contents differ: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        stage.write(body)
        stage.flush()
        os.fsync(stage.fileno())
    try:
        try:
            os.link(stage.name, path)
        except FileExistsError:
            if path.read_bytes() != body:
                raise ValueError(f"sealed contents differ: {path}")
    finally:
        os.unlink(stage.name)
