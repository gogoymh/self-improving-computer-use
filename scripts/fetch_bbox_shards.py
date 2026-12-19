"""Fetch pinned ScreenParse shards into a persistent external cache, verifying upstream SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "bc0113f94e262ac39bf881c60547a09b5b4e4462"
REPO = "docling-project/screenparse"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(directory, count):
    with urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/train?limit={count}") as r:
        shards = json.load(r)
    if len(shards) != count:
        raise ValueError("incomplete upstream shard listing")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "shards.json").write_text(json.dumps(shards, sort_keys=True) + "\n")
    for i, entry in enumerate(shards):
        name = f"{i:06d}.parquet"
        if entry["path"] != "train/" + name:
            raise ValueError("unexpected shard order")
        expected = entry["lfs"]["oid"]
        dest = directory / ("screenparse-" + name)
        if dest.is_file() and digest(dest) == expected:
            continue
        temp = dest.with_suffix(".part")
        with (
            urlopen(
                f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/train/{name}?download=true",
                timeout=120,
            ) as r,
            temp.open("wb") as out,
        ):
            for block in iter(lambda: r.read(2**20), b""):
                out.write(block)
        if temp.stat().st_size != entry["size"] or digest(temp) != expected:
            raise ValueError(f"corrupt shard {name}")
        temp.replace(dest)
        print(f"{name} {expected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    fetch(args.directory, args.count)
