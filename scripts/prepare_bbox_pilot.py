"""Extract the first 512 eligible, distinct-site screens from the pinned first shard."""

from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
import argparse
import hashlib
import json

import pyarrow.parquet as pq
from PIL import Image

from audit_bbox_sources import digest
from prepare_wcd87 import near, signature


def prepare(shard, output):
    if digest(shard) != "feee2590a33362497f8100c8ff9d49acc45a60a2f656b30276f96c52952216cc":
        raise ValueError("incorrect pilot source")
    output.mkdir(parents=True, exist_ok=True)
    images, audit, sites, signatures = [], [], set(), []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        site = urlparse(row["url"]).hostname
        if not site or site in sites:
            continue
        raw = row["image"]["bytes"]
        with Image.open(BytesIO(raw)) as src:
            image = src.convert("RGB")
        width, height = image.size
        boxes = []
        for (x, y, w, h), active, role in zip(row["bboxes"], row["interactable"], row["labels"]):
            if active and 0 <= x < x + w <= width and 0 <= y < y + h <= height:
                bbox = [
                    1000 * x / width,
                    1000 * y / height,
                    1000 * (x + w) / width,
                    1000 * (y + h) / height,
                ]
                if all(b["bbox"] != bbox for b in boxes):
                    boxes.append(dict(bbox=bbox, role=role))
        if not boxes:
            continue
        pixels, sig = signature(image)
        if near(sig, signatures):
            continue
        name = pixels + ".png"
        image.save(output / name)
        images.append(
            dict(image=name, coverage="partial", boxes=boxes, review=dict(background=[], ignore=[]))
        )
        audit.append(
            dict(
                id=row["id"],
                site=site,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                rgb_sha256=pixels,
                png_sha256=digest(output / name),
                aspect=sig[0],
                dhash=f"{sig[1]:016x}",
                positives=len(boxes),
            )
        )
        signatures.append(sig)
        sites.add(site)
        if len(images) == 512:
            break
    if len(images) != 512:
        raise ValueError(f"only {len(images)} eligible pilot screens")
    (output / "dataset.json").write_text(json.dumps(dict(schema="sicu-screen-bbox/2", images=images)))
    (output / "sources.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in audit)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.shard, args.output)
