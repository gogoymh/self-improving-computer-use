#!/usr/bin/env python3
"""Prepare the WebClick holdout without running either model."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
import pyarrow.parquet as pq

REVISION = "9482a7d5aaa8f4cd5d28d9ed0c8e0c48d20b1e4a"
SHARDS = [
    "7dcb01cb8e9b58a4b49663f817c46aa40a7c2343ce52ffa3708a21af89cc12f2",
    "d816831a0e7f2f152731f21e368e5167d890f5c576ace19b0110d34cdcc0e0d7",
    "322f862d90d1750fdb7d93a9e185cc32b2332148211a8912f7607fa1ddbcf3e0",
    "69fc523c07633a6b31fd5be50538293181d4e51913eee7b4d9deb0edaadcf24d",
]
BUCKETS = ("agentbrowse", "calendars", "humanbrowse")


def signature(image):
    pixels = sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    difference = sum(
        (gray[y * 9 + x] > gray[y * 9 + x + 1]) << (y * 8 + x)
        for y in range(8) for x in range(8)
    )
    return pixels, (image.width / image.height, difference)


def near(sig, others):
    aspect, bits = sig
    return any(0.9 <= aspect / ratio <= 1 / 0.9 and (bits ^ dhash).bit_count() <= 6
               for ratio, dhash in others)


def jsonl(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def historic():
    manifest = json.loads(Path("reports/split-manifest-v2.json").read_text())
    old = manifest["tuning"] + manifest["confirm"]
    ids = {row["sample_id"] for row in old}
    raw = defaultdict(list)
    pixels = {}
    rgb_by_file = {}
    paths = sorted({p for root in ("data/benchmarks", "data/benchmarks_v2")
                    for p in Path(root).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")})
    if not paths:
        raise ValueError("historical benchmark images are missing")
    for path in paths:
        digest = sha256(path.read_bytes()).hexdigest()
        if not raw[digest]:
            with Image.open(path) as img:
                px, sig = signature(img.convert("RGB"))
            pixels[px] = sig
            rgb_by_file[digest] = px
        raw[digest].append(str(path))
    for path in sorted(Path("reports/locate").glob("*.jsonl")):
        for row in jsonl(path):
            if "sample_id" in row:
                ids.add(row["sample_id"])
    # The cached archive covers the exact historical ScreenSpot-v2 files even when
    # a worktree only has the subset materialized by its benchmark converter.
    with ZipFile("data/cache/screenspotv2_image.zip") as archive:
        members = {Path(name).name: name for name in archive.namelist() if name.endswith(".png")}
        for key in ("mobile", "val"):
            for row in jsonl(Path(f"reports/locate/{key}.jsonl")):
                path = Path(row["image_path"])
                if path.is_file():
                    continue
                data = archive.read(members[path.name])
                digest = sha256(data).hexdigest()
                if not raw[digest]:
                    px, sig = signature(Image.open(BytesIO(data)).convert("RGB"))
                    pixels[px] = sig
                    rgb_by_file[digest] = px
                raw[digest].append(f"ScreenSpot-v2 archive:{path.name}")
    missing = [row["sample_id"] for row in old if row["image_sha256"] not in raw]
    audit = {
        "historical_files": sum(map(len, raw.values())), "historical_file_hashes": len(raw),
        "historical_distinct_rgb_screens": len(pixels),
        "historical_known_ids": len(ids), "historical_manifest_rows": len(old),
        "historical_manifest_missing": missing,
    }
    # Use actual screen pixels to audit historical split overlap alongside manifest IDs.
    groups = {key: set() for key in ("fit", "select", "gate", "confirm")}
    for split, rows in manifest.items():
        if split not in ("tuning", "confirm"):
            continue
        for row in rows:
            groups[split if split == "confirm" else row["role"]].add(row["image_sha256"])
    from itertools import combinations
    pairs = {}
    for a, b in combinations(groups, 2):
        left = {rgb_by_file[h] for h in groups[a] if h in rgb_by_file}
        right = {rgb_by_file[h] for h in groups[b] if h in rgb_by_file}
        references = [pixels[h] for h in right]
        pairs[f"{a}/{b}"] = {
            "file_sha": len(groups[a] & groups[b]),
            "rgb_sha": len(left & right),
            "near_left_screens_excluding_exact": sum(near(pixels[h], references) for h in left - right),
        }
    audit["historic_overlap"] = pairs
    return ids, raw, pixels, audit


def main(work, report):
    ids, historic_raw, historic_pixels, audit = historic()
    counts = Counter()
    pool = []
    for shard, expected in enumerate(SHARDS):
        path = work / "source" / f"{shard}.parquet"
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"shard {shard} digest mismatch")
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                key = f"{shard}:{index}"
                index += 1
                counts["source"] += 1
                box, blob = row["bbox"], row["image"]
                if not (len(box) == 4 and 0 <= box[0] < box[2] <= 1
                        and 0 <= box[1] < box[3] <= 1 and row["instruction"].strip()):
                    counts["invalid_annotation"] += 1
                    continue
                digest = sha256(blob).hexdigest()
                image = Image.open(BytesIO(blob)).convert("RGB")
                pixels, sim = signature(image)
                if key in ids:
                    counts["historic_id"] += 1
                elif digest in historic_raw:
                    counts["historic_file_sha"] += 1
                elif pixels in historic_pixels:
                    counts["historic_rgb_sha"] += 1
                elif near(sim, historic_pixels.values()):
                    counts["historic_near"] += 1
                else:
                    order = sha256(f"WCD-87/WebClick/{key}".encode()).hexdigest()
                    pool.append((order, key, row, pixels, sim, digest))
    screens = {}
    splits = {"dev": [], "test": []}
    per_bucket = Counter()
    for order, key, row, pixels, sim, digest in sorted(pool):
        bucket = row["bucket"]
        if pixels in screens:
            counts["within_rgb_duplicate"] += 1
            continue
        if near(sim, screens.values()):
            counts["within_near_duplicate"] += 1
            continue
        screens[pixels] = sim
        per_bucket[bucket] += 1
        rank = per_bucket[bucket]
        if rank > 40:
            counts["beyond_quota"] += 1
            continue
        split = "dev" if rank <= 8 else "test"
        sample = {"id": order[:20], "source_row": key, "bucket": bucket,
                  "source_sha256": digest, "rgb_sha256": pixels,
                  "instruction": row["instruction"], "bbox": row["bbox"],
                  "dhash": f"{sim[1]:016x}", "aspect": sim[0]}
        splits[split].append(sample)
        directory = work / split
        directory.mkdir(parents=True, exist_ok=True)
        image = Image.open(BytesIO(row["image"])).convert("RGB")
        image.info.clear()
        image.save(directory / f"{sample['id']}.png")
    for split, samples in splits.items():
        assert Counter(row["bucket"] for row in samples) == dict.fromkeys(
            BUCKETS, 8 if split == "dev" else 32
        )
        write_rows(report / f"{split}.jsonl", samples)
        write_rows(work / f"{split}-blind.jsonl", [
            {"id": row["id"], "image": str(work / split / f"{row['id']}.png"),
             "instruction": row["instruction"]} for row in samples
        ])
    audit.update({"webclick": dict(counts), "eligible_distinct_by_bucket": dict(per_bucket)})
    (report / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
