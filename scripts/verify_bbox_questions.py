"""Match each evaluation instruction and target to aligned native source annotations."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def verify_guiact(cache, records):
    from fetch_bbox_shards import digest

    groups = defaultdict(dict)
    for row in records:
        groups[row["source_split"]][row["source_id"]] = row
    if sum(map(len, groups.values())) != len(records):
        raise ValueError("duplicate supplemental source screen")
    # Keep the upstream file digests independent of generated private manifests.
    pins = {
        "test": (
            "cf5db9ced9f76fa99ee3709153d88d1e58ab4b4ce5c08abdb51353a6cda436e4",
            "d8f51702a7afb004ebc9b15a14180bc9ced11e131d020fc98f85efc9b7d679e3",
        ),
        "train": (
            "ec435a8f62e6bd9633a8a989239a9c7fb70a25202f76e713534d413ddfe1c3a2",
            "56fb63c216d155fa4f7d2f6be7c135d8b7aeb1413cf48bca9df4e4fa80e1e617",
        ),
    }
    for split, selected in groups.items():
        questions = cache / "guiact" / (split + "_data.json")
        images = cache / "guiact" / (split + "_images.parquet")
        if (digest(questions), digest(images)) != pins.get(split):
            raise ValueError("supplemental source changed")
        matches = Counter()
        for src in json.loads(questions.read_bytes()):
            key = src["image_id"]
            row = selected.get(key)
            if not row or src["question"] != row["instruction"]:
                continue
            matches[key] += 1
            if len(src["actions_label"]) != 1 or src["actions_label"][0]["name"] != "click":
                raise ValueError("unsupported target action")
            element = src["actions_label"][0]["element"]
            w, h = src["image_size"]["width"], src["image_size"]["height"]
            box = [int(v) for v in re.findall(r"\d+", element["absolute"])]
            native_ratio = [float(v) for v in element["related"][5:-6].split(",")]
            if (
                (row["width"], row["height"]) != (w, h)
                or len(box) != 4
                or len(native_ratio) != 4
                or any(
                    abs(r * n - absolute) > 1e-7 or abs(r - other) > 0.002 + 1 / n
                    for r, n, absolute, other in zip(row["bbox"], (w, h, w, h), box, native_ratio)
                )
            ):
                raise ValueError("supplemental source coordinate mismatch")
        if matches != Counter({key: 1 for key in selected}):
            raise ValueError("supplemental question missing or ambiguous")
    return len(records)


def verify_extra(cache, records):
    # Only the unmarked raw_image byte identity is eligible, never the multiple-choice image.
    selected = {r["source_id"]: r for r in records}
    if len(selected) != len(records):
        raise ValueError("duplicate VisualWebBench native ID")
    parquet = pq.ParquetFile(cache / "visualwebbench/action.parquet")
    for batch in parquet.iter_batches(
        batch_size=1,
        columns=["id", "instruction", "options", "answer", "website", "image_size", "raw_image"],
    ):
        native = batch.to_pylist()[0]
        row = selected.pop(native["id"], None)
        if row is None:
            continue
        if (
            native["instruction"] != row["instruction"]
            or native["website"].lower().removeprefix("www.") != row["site"]
            or native["image_size"] != [row["width"], row["height"]]
            or native["options"][native["answer"]] != row["bbox"]
            or hashlib.sha256(native["raw_image"]["bytes"]).hexdigest() != row["source_sha256"]
        ):
            raise ValueError("wrong independent-site question, answer or raster")
    if selected:
        raise ValueError("missing upstream VisualWebBench action")
    return len(records)


def verify(cache):
    by_source = defaultdict(list)
    for split in ("dev-private", "test-pool-private"):
        with (cache / (split + ".jsonl")).open() as source:
            for line in source:
                row = json.loads(line)
                by_source[row.get("dataset", "showui")].append(row)
    if not by_source or by_source.keys() - {"showui", "guiact", "visualwebbench"}:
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
    result = {"showui_verified": count}
    if by_source["guiact"]:
        result["guiact_verified"] = verify_guiact(cache, by_source["guiact"])
    if by_source["visualwebbench"]:
        result["visualwebbench_verified"] = verify_extra(cache, by_source["visualwebbench"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(verify(parser.parse_args().cache), sort_keys=True))
