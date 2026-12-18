"""Build a private screen pool from source-provided prompts before partitioning it."""

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
import argparse

import pyarrow.parquet as pq
from PIL import Image

from prepare_wcd87 import signature
from audit_bbox_sources import digest


def rank(value):
    return hashlib.sha256(("wcd90/showui/" + value).encode()).hexdigest()


def prompts(cache):
    candidates = defaultdict(list)
    counts = Counter()
    for batch in pq.ParquetFile(cache / "showui.parquet").iter_batches(batch_size=128):
        for row in batch.to_pylist():
            path = row["image_url"]
            site = path.split("/")[0].split("_Edge_")[-1].lower().removeprefix("www.")
            texts = row["instruction"]
            repeated = Counter(" ".join(text.lower().split()) for text in texts)
            eligible = []
            if not len(texts) == len(row["bbox"]) == len(row["type"]):
                counts["unaligned"] += 1
                continue
            for text, box, role in zip(texts, row["bbox"], row["type"]):
                normalized = " ".join(text.lower().split())
                # Preserve the source wording. Restrict the pool to Latin text with
                # an English UI/function word, excluding URLs and duplicate labels.
                if (
                    repeated[normalized] > 1
                    or not text.isascii()
                    or not re.search(
                        r"\b(the|for|to|of|in|and|your|my|more|all|search|view|show|next|save|open|add|select|sign|account|home|menu|new|back|buy|about|contact)\b",
                        normalized,
                    )
                ):
                    continue
                if "://" in text or len(box) != 4:
                    continue
                x, y, r, b = box
                if not 0 <= x < r <= 1 or not 0 <= y < b <= 1:
                    continue
                eligible.append((rank(path + "/" + text), text, box, role))
            if eligible:
                _, text, box, role = min(eligible)
                candidates[site].append(
                    (rank(path), path, dict(site=site, instruction=text, bbox=box, role=role))
                )
            else:
                counts["no_eligible_instruction"] += 1
    return {path: row for group in candidates.values() for _, path, row in sorted(group)[:240]}, counts


def extract(cache):
    if (
        digest(cache / "showui-images.tar.gz")
        != "c1b311385982b038bc08fa9fa81f75df38487388f10671b3134a691a6b7360d9"
    ):
        raise ValueError("ShowUI archive differs from pinned LFS payload")
    if (
        digest(cache / "showui.parquet")
        != "f1fb300ef9a46a10f4adf7d160b014bfb90c9544d888b24ef0d16513aede13b0"
    ):
        raise ValueError("ShowUI metadata changed")
    selected, excluded = prompts(cache)
    dest = cache / "evaluation-pool"
    dest.mkdir(exist_ok=True)
    records = []

    def convert(key, raw, row):
        with Image.open(io.BytesIO(raw)) as src:
            if "A" in src.getbands() and src.getchannel("A").getextrema() != (255, 255):
                return None
            image = src.convert("RGB")
        pixels, (aspect, bits) = signature(image)
        ident = rank("anonymous/" + key)[:24]
        # A freshly allocated RGB raster carries no text, ICC or filename fields.
        clean = Image.frombytes("RGB", image.size, image.tobytes())
        clean.save(dest / (ident + ".png"), compress_level=2)
        return dict(
            row,
            id=ident,
            source_id=key,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            rgb_sha256=pixels,
            width=image.width,
            height=image.height,
            aspect=aspect,
            dhash=f"{bits:016x}",
            png_sha256=digest(dest / (ident + ".png")),
        )

    def collect(future):
        row = future.result()
        if row is None:
            excluded["ambiguous_transparency"] += 1
        else:
            records.append(row)

    # Buffer only a handful of compressed members while workers decode independent screens.
    with (
        ThreadPoolExecutor(max_workers=3) as workers,
        tarfile.open(cache / "showui-images.tar.gz", "r|gz") as archive,
    ):
        pending = deque()
        for member in archive:
            key = member.name.removeprefix("images/")
            if key not in selected or not member.isfile():
                continue
            pending.append(
                workers.submit(convert, key, archive.extractfile(member).read(), selected.pop(key))
            )
            if len(pending) >= 6:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
    excluded["missing_archive_member"] = len(selected)
    (dest / "pool.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r["id"]))
    )
    (dest / "exclusions.json").write_text(json.dumps(excluded, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    extract(parser.parse_args().cache)
