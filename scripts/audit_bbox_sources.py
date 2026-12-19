"""Inspect pinned Parquet sources without running either model."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def training(path):
    counts = Counter()
    sites = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"image size mismatch: {row['id']}")
        if len(row["bboxes"]) != len(row["interactable"]):
            raise ValueError("unaligned training annotations")
        counts["screens"] += 1
        sites.add(row["url"])
        for (x, y, w, h), flag in zip(row["bboxes"], row["interactable"]):
            counts["boxes"] += 1
            if flag:
                counts["interactable"] += 1
                if not (0 <= x < x + w <= row["width"] and 0 <= y < y + h <= row["height"]):
                    counts["out_of_bounds_interactable"] += 1
    return dict(counts, distinct_urls=len(sites), sha256=digest(path))


def evaluation(path):
    counts = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            counts["screens"] += 1
            fields = ("bbox", "instruction", "point", "type")
            if len({len(row[k]) for k in fields}) != 1:
                counts["unaligned_rows"] += 1
                continue
            for box, instruction in zip(row["bbox"], row["instruction"]):
                if len(box) != 4 or not instruction.strip():
                    counts["missing_box_or_instruction"] += 1
                    continue
                x1, y1, x2, y2 = box
                if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                    counts["normalized_box_instruction_pairs"] += 1
                else:
                    counts["invalid_box"] += 1
    return dict(counts, sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "screenparse_first_shard": training(args.directory / "screenparse-000000.parquet"),
                "showui_web_metadata": evaluation(args.directory / "showui.parquet"),
            },
            indent=2,
            sort_keys=True,
        )
    )
