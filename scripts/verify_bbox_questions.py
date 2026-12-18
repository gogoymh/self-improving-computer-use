"""Match each evaluation instruction and target to aligned native source annotations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def verify(cache):
    by_source = defaultdict(list)
    for split in ("dev-private", "test-pool-private"):
        with (cache / (split + ".jsonl")).open() as source:
            for line in source:
                row = json.loads(line)
                by_source[row.get("dataset", "showui")].append(row)
    if by_source.keys() != {"showui"}:
        raise ValueError("unsupported evaluation source in frozen data")
    selected = {row["source_id"]: row for row in by_source["showui"]}
    if len(selected) != len(by_source["showui"]):
        raise ValueError("duplicate evaluation source screen")
    count = 0
    for batch in pq.ParquetFile(cache / "showui.parquet").iter_batches(
        columns=["image_url", "instruction", "bbox", "type"], batch_size=128
    ):
        for source in batch.to_pylist():
            row = selected.pop(source["image_url"], None)
            if row is None:
                continue
            texts = source["instruction"]
            normalized = [" ".join(t.lower().split()) for t in texts]
            target = row["instruction"]
            if Counter(normalized)[" ".join(target.lower().split())] != 1 or target not in texts:
                raise ValueError("instruction is missing or ambiguous in the upstream screen")
            index = texts.index(target)
            if row["bbox"] != source["bbox"][index] or row["role"] != source["type"][index]:
                raise ValueError("target box or role differs from the source instruction")
            count += 1
    if selected:
        raise ValueError("missing upstream evaluation screens")
    return {"showui_verified": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(verify(parser.parse_args().cache), sort_keys=True))
