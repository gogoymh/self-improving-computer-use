"""Rebuild the private prior-experiment inventory, including known website aliases."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from fetch_bbox_shards import digest
from prepare_wcd87 import SHARDS, historic, signature


def prepare(cache):
    ids, raw, pixels, audit = historic()
    raw = set(raw)
    sites = Counter()
    samples = {}
    for path in sorted(Path("data").glob("benchmarks*/*/samples.jsonl")):
        samples[str(path)] = digest(path)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                ids.add(row["sample_id"])
                site = row.get("metadata", {}).get("website")
                if site:
                    sites[site.lower().removeprefix("www.")] += 1
    prior_count = 0
    for number, expected in enumerate(SHARDS):
        path = Path("target/wcd87/source") / f"{number}.parquet"
        if digest(path) != expected:
            raise ValueError("historical WebClick source changed")
        for batch in pq.ParquetFile(path).iter_batches(columns=["image"], batch_size=8):
            for raw_image in batch.column(0).to_pylist():
                h = sha256(raw_image).hexdigest()
                if h not in raw:
                    with Image.open(BytesIO(raw_image)) as im:
                        key, sim = signature(im.convert("RGB"))
                    raw.add(h)
                    pixels[key] = sim
                prior_count += 1
    audit.update(
        historic_webclick_source_rows=prior_count,
        converted_manifests=samples,
        known_website_rows=dict(sites),
        prior_webclick_shards=SHARDS,
    )
    final = dict(ids=sorted(ids), raw=sorted(raw), pixels=pixels, sites=sorted(sites), audit=audit)
    (cache / "history.json").write_text(json.dumps(final, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
