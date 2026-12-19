"""Resume the ShowUI archive from verified HTTP ranges and validate its LFS payload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

SIZE = 43668505582
SHA = "c1b311385982b038bc08fa9fa81f75df38487388f10671b3134a691a6b7360d9"
URL = "https://huggingface.co/datasets/showlab/ShowUI-web/resolve/bee5990bfb31515ba3492fe74e85569448fea03c/images.tar.gz"


def fetch_metadata(cache):
    from fetch_bbox_shards import digest

    destination = cache / "showui.parquet"
    expected = "f1fb300ef9a46a10f4adf7d160b014bfb90c9544d888b24ef0d16513aede13b0"
    if destination.is_file() and digest(destination) == expected:
        return
    stage = destination.with_suffix(".pending")
    with (
        urlopen(URL.rsplit("/", 1)[0] + "/data/train-00000-of-00001.parquet", timeout=120) as source,
        stage.open("wb") as out,
    ):
        shutil.copyfileobj(source, out)
    if digest(stage) != expected:
        raise ValueError("ShowUI metadata differs from pinned revision")
    stage.replace(destination)


def fetch(cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    fetch_metadata(cache)
    prefix = cache / "showui-images.tar.gz.part"
    final = cache / "showui-images.tar.gz"
    if final.exists():
        from fetch_bbox_shards import digest

        if final.stat().st_size != SIZE or digest(final) != SHA:
            raise ValueError("cached archive differs from pinned upstream")
        return
    parts = cache / "showui-ranges"
    parts.mkdir(exist_ok=True)
    prefix.touch(exist_ok=True)
    first = prefix.stat().st_size

    def one(start):
        end = min(start + 32 * 1024 * 1024, SIZE) - 1
        dest = parts / f"{start}-{end}"
        if dest.is_file() and dest.stat().st_size == end - start + 1:
            return dest
        for attempt in range(4):
            try:
                request = Request(URL + f"?offset={start}", headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=120) as res, dest.with_suffix(".part").open("wb") as out:
                    if (
                        res.status != 206
                        or res.headers["Content-Range"] != f"bytes {start}-{end}/{SIZE}"
                    ):
                        raise ValueError("server returned unexpected range")
                    shutil.copyfileobj(res, out, 1024 * 1024)
                if dest.with_suffix(".part").stat().st_size != end - start + 1:
                    raise ValueError("truncated range")
                dest.with_suffix(".part").replace(dest)
                return dest
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(one, range(first, SIZE, 32 * 1024 * 1024)))
    if prefix.stat().st_size != first:
        raise ValueError("concurrent prefix writer")
    assembled = cache / "showui-images.assembling"
    h = hashlib.sha256()
    with assembled.open("wb") as out:
        for p in [prefix, *chunks]:
            with p.open("rb") as inp:
                for block in iter(lambda: inp.read(8 * 1024 * 1024), b""):
                    h.update(block)
                    out.write(block)
        out.flush()
        os.fsync(out.fileno())
    if h.hexdigest() != SHA:
        raise ValueError("assembled archive does not match upstream")
    assembled.replace(final)
    prefix.unlink()
    for p in chunks:
        p.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    fetch(args.cache, args.workers)
