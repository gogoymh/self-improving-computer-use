"""Check the fixed supervision against native ScreenParse labels in pixel coordinates."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def verify(cache):
    root = cache / "training"
    catalog = [json.loads(line) for line in (root / "identities.jsonl").read_bytes().splitlines()]
    images = json.loads((root / "D.json").read_bytes())["images"]
    if len(images) != len(catalog) or len(images) != 10000:
        raise ValueError("incomplete label audit")
    by_id = {item["id"]: (item, row) for item, row in zip(catalog, images)}
    audited = set()
    roles = Counter()
    for shard in sorted({row["shard"] for row in catalog}):
        file = pq.ParquetFile(cache / ("screenparse-" + Path(shard).name))
        fields = ["id", "width", "height", "bboxes", "labels", "interactable"]
        for batch in file.iter_batches(columns=fields, batch_size=128):
            for source in batch.to_pylist():
                ident = source["id"]
                if ident not in by_id:
                    continue
                record, row = by_id[ident]
                if record["shard"] != shard or ident in audited:
                    raise ValueError("ambiguous upstream screen ID")
                audited.add(ident)
                w, h = source["width"], source["height"]
                if [w, h] != row["dimensions"] or row["image"] != record["rgb_sha256"] + ".image":
                    raise ValueError("source screen differs from labelled image")
                if len({len(source[k]) for k in ("bboxes", "labels", "interactable")}) != 1:
                    raise ValueError("misaligned source targets")
                expected = {}
                for box, role, active in zip(source["bboxes"], source["labels"], source["interactable"]):
                    x, y, dw, dh = box
                    if (
                        active
                        and dw > 0
                        and dh > 0
                        and x >= 0
                        and y >= 0
                        and x + dw <= w
                        and y + dh <= h
                    ):
                        expected[x, y, x + dw, y + dh] = role
                if len(expected) != len(row["boxes"]):
                    raise ValueError("lost or added supervised box")
                for saved in row["boxes"]:
                    pixels = tuple(v * extent / 1000 for v, extent in zip(saved["bbox"], (w, h, w, h)))
                    # Keep source fractions when present. Differences under one billionth of a
                    # source pixel arise from the normalized floating-point representation.
                    matches = [
                        key for key in expected if all(abs(a - b) < 1e-9 for a, b in zip(pixels, key))
                    ]
                    if len(matches) != 1 or expected.pop(matches[0]) != saved["role"]:
                        raise ValueError("label geometry or source role changed")
                    roles[saved["role"]] += 1
    if audited != set(by_id):
        raise ValueError("source screen not found")
    return dict(screens=len(audited), positive_boxes=sum(roles.values()), roles=dict(roles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(verify(parser.parse_args().cache), sort_keys=True, indent=2))
