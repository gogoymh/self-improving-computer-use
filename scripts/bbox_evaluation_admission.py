"""Measure source-page language and visible target content before allocating any split."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import langid
from PIL import Image
import pyarrow.parquet as pq

from partition_bbox_screens import lines


def english_page(labels):
    seen = set()
    for label in labels:
        clean = " ".join(label.lower().split())
        if (
            not clean
            or len(clean) > 600
            or "://" in clean
            or re.search(r"ctrl\+|pdp_ext_f=|browser essentials|edge://|copilot", clean)
        ):
            continue
        seen.add(clean)
    words = re.findall(r"[^\W\d_]+", " ".join(sorted(seen)), re.UNICODE)
    sample = " ".join(words)[:4500]
    if len(words) < 12 or len(sample) < 50:
        return "insufficient_page_text"
    if sum(ord(c) > 255 for c in sample) > 0.05 * len(sample):
        return "non_latin_page"
    return "en" if langid.classify(sample)[0] == "en" else "other_page_language"


def crop_visibility(path, box):
    with Image.open(path) as im:
        rect = [round(v * n) for v, n in zip(box, (im.width, im.height) * 2)]
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if min(w, h) < 8:
            return "thin_or_clipped_target"
        hist = im.crop((rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2)).convert("L").histogram()
    n = sum(hist)
    cumulative = 0
    low = high = None
    for value, count in enumerate(hist):
        cumulative += count
        if low is None and cumulative >= n * 0.025:
            low = value
        if cumulative >= n * 0.975:
            high = value
            break
    return "visible" if high - low >= 16 else "low_contrast_target"


def main(cache):
    pool = cache / "evaluation-pool"
    all_rows = lines(pool / "pool.jsonl") + lines(pool / "guiact.jsonl")
    by_key = {r["source_id"]: r for r in all_rows}
    languages = {}
    for batch in pq.ParquetFile(cache / "showui.parquet").iter_batches(
        columns=["image_url", "instruction"], batch_size=128
    ):
        for r in batch.to_pylist():
            if r["image_url"] in by_key:
                languages[r["image_url"]] = english_page(r["instruction"])
    for split in ("train", "test"):
        for batch in pq.ParquetFile(cache / "guiact" / (split + "_images.parquet")).iter_batches(
            columns=["__index_level_0__", "elements"], batch_size=32
        ):
            for r in batch.to_pylist():
                key = r["__index_level_0__"]
                if key in by_key:
                    target = by_key[key]
                    labels = [
                        e["text"]
                        for e in r["elements"]
                        if e["rect"]["bottom"] > 0 and e["rect"]["top"] < target["height"] and e["text"]
                    ]
                    languages[key] = english_page(labels)
    admission = {}
    for r in all_rows:
        reason = languages[r["source_id"]]
        if reason == "en":
            reason = crop_visibility(pool / (r["id"] + ".png"), r["bbox"])
        admission[r["id"]] = reason
    (pool / "admission.json").write_text(json.dumps(admission, sort_keys=True) + "\n")
    print(json.dumps(Counter(admission.values()), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
