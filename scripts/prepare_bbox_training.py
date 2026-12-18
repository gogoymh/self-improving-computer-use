"""Freeze the nested 2K/10K cohorts without evaluating a detector."""

import argparse
from collections import Counter
import hashlib
import io
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq
from PIL import Image

from audit_bbox_sources import digest
from prepare_wcd87 import signature


def stable(value):
    return hashlib.sha256(("wcd90/" + value).encode()).hexdigest()


def prepare(cache, wait_for_shards=False):
    directory = cache / "training"
    directory.mkdir(exist_ok=True)
    pilot = {r["id"] for r in map(json.loads, (cache / "pilot/sources.jsonl").read_bytes().splitlines())}
    sites = Counter()
    excluded = Counter()
    hashes = set()
    images = {}
    provenance = {}
    eval_meta = pq.read_table(cache / "showui.parquet", columns=["image_url"]).column(0).to_pylist()
    eval_sites = {p.split("/")[0].split("_Edge_")[-1].lower().removeprefix("www.") for p in eval_meta}
    shards = json.loads((cache / "shards.json").read_bytes())
    for entry in shards:
        path = cache / ("screenparse-" + Path(entry["path"]).name)
        if wait_for_shards:
            deadline = time.monotonic() + 900
            while not path.is_file() and time.monotonic() < deadline:
                time.sleep(5)
        if digest(path) != entry["lfs"]["oid"]:
            raise ValueError(f"incorrect source shard {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            key = row["id"]
            site = (urlparse(row["url"]).hostname or "").lower().removeprefix("www.")
            if not site or site in eval_sites or sites[site] >= 3 or key in images:
                excluded["site_or_id"] += 1
                continue
            w, h = row["width"], row["height"]
            positive = {}
            for flag, role, (x, y, bw, bh) in zip(row["interactable"], row["labels"], row["bboxes"]):
                if not 0 <= x < x + bw <= w or not 0 <= y < y + bh <= h:
                    excluded["invalid_box"] += 1
                    continue
                box = (1000 * x / w, 1000 * y / h, 1000 * (x + bw) / w, 1000 * (y + bh) / h)
                if flag:
                    positive[box] = str(role)
            if not positive:
                excluded["no_positive"] += 1
                continue
            raw = row["image"]["bytes"]
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (w, h):
                    raise ValueError("incorrect viewport")
                pixels, (ratio, bits) = signature(im.convert("RGB"))
            if pixels in hashes:
                excluded["duplicate_rgb"] += 1
                continue
            hashes.add(pixels)
            image_path = directory / (pixels + ".image")
            if not image_path.exists():
                image_path.write_bytes(raw)
            sites[site] += 1
            boxes = [dict(bbox=box, role=role) for box, role in sorted(positive.items())]
            images[key] = dict(
                image=image_path.name,
                coverage="partial",
                boxes=boxes,
                review=dict(background=[], ignore=[]),
                sha256=hashlib.sha256(raw).hexdigest(),
                dimensions=[w, h],
            )
            provenance[key] = dict(
                id=key,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                rgb_sha256=pixels,
                width=w,
                height=h,
                aspect=ratio,
                dhash=f"{bits:016x}",
                site=site,
                template=None,
                split="train",
                shard=entry["path"],
                source_revision="bc0113f94e262ac39bf881c60547a09b5b4e4462",
            )
            if len(images) == 10000:
                break
        if len(images) == 10000:
            break
    if len(images) != 10000:
        raise ValueError(f"only {len(images)} eligible training screens")
    keys = sorted(images, key=lambda k: (k not in pilot, stable(k)))

    def write(name, value):
        (directory / name).write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")

    write("all.json", dict(schema="sicu-screen-bbox/2", images=[images[k] for k in keys]))
    write("B.json", dict(schema="sicu-screen-bbox/2", images=[images[k] for k in keys[:2000]]))
    single = []
    for key in keys[:2000]:
        row = dict(images[key])
        boxes = row["boxes"]
        single.append(
            dict(row, boxes=[min(boxes, key=lambda b: stable(key + json.dumps(b, sort_keys=True)))])
        )
    write("A.json", dict(schema="sicu-screen-bbox/2", images=single))
    write("exclusions.json", excluded)
    write("review-sample.json", sorted(keys, key=lambda k: stable("review/" + k))[:200])
    (directory / "identities.jsonl").write_text(
        "".join(json.dumps(provenance[k], sort_keys=True) + "\n" for k in keys)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--wait-for-shards", action="store_true")
    args = parser.parse_args()
    prepare(args.cache, args.wait_for_shards)
