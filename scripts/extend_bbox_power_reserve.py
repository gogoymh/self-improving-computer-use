"""Screen every VisualWebBench action page against the preregistered reserve criteria."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageChops
import pyarrow.parquet as pq

from bbox_evaluation_admission import crop_visibility, english_page
from partition_bbox_screens import balanced, lines, partition, write
from prepare_bbox_reserve import COORDINATES, ENGLISH
from prepare_wcd87 import signature
from run_bbox_blind import atomic_new, sha

FILES = {
    "action": "da7ca77c39d54ac85064493f9a1549cb7a20c5a935b8c1cc3b1d3040702d127e",
    "element_ground": "0b7de1676ddab78e61c09ce75b41e8dd189ae4aa0e81aff1675af0220a2c4605",
    "element_ocr": "d57d0e2484add92bbfb1a9f56427b70c056986d9e33032c4156220eef76feeb4",
    "heading_ocr": "556189159c578370ee002a033940ce83747c9f0c834c04a5917c1619c21b2d6c",
}


def records(directory, name):
    path = directory / (name + ".parquet")
    if sha(path) != FILES[name]:
        raise ValueError("VisualWebBench source changed")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        yield batch.to_pylist()[0]


def matched_labels(directory, screens):
    labels = defaultdict(list)
    for name in ("element_ground", "element_ocr", "heading_ocr"):
        for row in records(directory, name):
            site = row["website"].lower().removeprefix("www.")
            if site not in screens:
                continue
            with Image.open(screens[site]) as original:
                src = row.get("raw_image", row["image"])
                with Image.open(BytesIO(src["bytes"])) as im:
                    if im.size != original.size:
                        continue
                    diff = ImageChops.difference(im.convert("RGB"), original).getbbox()
                if diff:
                    if name == "element_ground":
                        continue
                    box = [round(v * n) for v, n in zip(row["bbox"], original.size * 2)]
                    if not (
                        box[0] - 16 <= diff[0]
                        and box[1] - 16 <= diff[1]
                        and diff[2] <= box[2] + 16
                        and diff[3] <= box[3] + 16
                    ):
                        continue
            labels[site].append(row["elem_desc"] if name == "element_ground" else row["answer"])
    return labels


def main(cache, report):
    source = cache / "visualwebbench"
    spec = json.loads((report / "power-supplement.json").read_bytes())
    reserve = cache / "test-pool-private.jsonl"
    original = source / "original-reserve.jsonl"
    old_partition = source / "original-partition.json"
    if not original.exists():
        atomic_new(original, reserve.read_bytes())
        atomic_new(old_partition, (cache / "partition-audit.json").read_bytes())
    if (
        sha(original) != spec["original_reserve_sha256"]
        or sha(old_partition) != spec["original_partition_sha256"]
        or sha(cache / "dev-private.jsonl") != spec["dev_private_sha256"]
    ):
        raise ValueError("development or original reserve changed")
    screens = {}
    data = []
    reasons = Counter()
    for native in records(source, "action"):
        key = native["id"]
        site = native["website"].lower().removeprefix("www.")
        if not site or site in screens:
            raise ValueError("unexpected source website identity")
        question = native["instruction"]
        box = native["options"][native["answer"]]
        if (
            not question.isascii()
            or not ENGLISH.search(question)
            or COORDINATES.search(question)
            or "://" in question
            or len(box) != 4
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        ):
            reasons["invalid_instruction_or_coordinates"] += 1
            continue
        ident = sha256(("wcd90/visualwebbench/anonymous/" + key).encode()).hexdigest()[:24]
        dst = cache / "evaluation-pool" / (ident + ".png")
        raw = native["raw_image"]["bytes"]
        with Image.open(BytesIO(raw)) as src:
            if list(src.size) != native["image_size"] or (
                "A" in src.getbands() and src.getchannel("A").getextrema() != (255, 255)
            ):
                reasons["viewport_or_alpha"] += 1
                continue
            image = src.convert("RGB")
        pixels, (aspect, bits) = signature(image)
        Image.frombytes("RGB", image.size, image.tobytes()).save(dst, compress_level=2)
        screens[site] = dst
        data.append(
            dict(
                id=ident,
                site=site,
                source_id=key,
                dataset="visualwebbench",
                instruction=question,
                bbox=box,
                role="action_target",
                width=image.width,
                height=image.height,
                aspect=aspect,
                dhash=f"{bits:016x}",
                png_sha256=sha(dst),
                source_sha256=sha256(raw).hexdigest(),
                rgb_sha256=pixels,
            )
        )
    labels = matched_labels(source, screens)
    visual_review = json.loads((source / "reviewed-page-language.json").read_bytes())
    if visual_review.keys() != {r["id"] for r in data}:
        raise ValueError("incomplete visual review of native page language")
    admission = {}
    for row in data:
        site = row["site"]
        evidence = visual_review[row["id"]]
        if evidence["source_id"] != row["source_id"] or evidence["png_sha256"] != row["png_sha256"]:
            raise ValueError("language review belongs to a different native raster")
        verdict = (
            english_page([*labels[site], evidence["transcribed"]])
            if evidence["type"] == "english"
            else "visually_multilingual"
        )
        if verdict == "en":
            verdict = crop_visibility(screens[site], row["bbox"])
        admission[row["id"]] = verdict
    old = lines(cache / "training/identities.jsonl")
    for file in ("pool.jsonl", "guiact.jsonl"):
        old.extend(lines(cache / "evaluation-pool" / file))
    history = json.loads((cache / "history.json").read_bytes())
    history["ids"].extend(r["source_id"] for r in old if "source_id" in r)
    for split in ("dev", "test"):
        for row in lines(Path("reports/wcd87") / (split + ".jsonl")):
            history["ids"].append(row["id"])
            history["raw"].append(row["source_sha256"])
            history["pixels"][row["rgb_sha256"]] = [row["aspect"], int(row["dhash"], 16)]
    fresh, remaining, audit = partition(data, old, history, admission)
    if remaining or len(data) > 103:
        raise ValueError("unexpected extra supply")
    groups = defaultdict(list)
    for row in lines(original) + fresh:
        groups[row["cluster"]].append(row)
    extended = balanced([groups[k] for k in sorted(groups)], sum(map(len, groups.values())))
    write(source / "qualified.jsonl", fresh)
    (source / "admission.json").write_text(json.dumps(admission, sort_keys=True) + "\n")
    audit.update(
        candidate_rows=103,
        visual_review_sha256=sha(source / "reviewed-page-language.json"),
        instruction_exclusions=dict(reasons),
        page_review=dict(Counter(admission.values())),
        accepted=len(fresh),
        new_reserve=len(extended),
        reserve_clusters=len(groups),
        files=FILES,
        original_reserve_sha256=sha(original),
        accepted_sha256=sha(source / "qualified.jsonl"),
        admission_sha256=sha(source / "admission.json"),
    )
    write(reserve, extended)
    old_audit = json.loads(old_partition.read_bytes())
    old_audit["supplemental_power_audit"] = audit
    old_audit["test_pool"] = len(extended)
    old_audit["sources"]["test_pool"] = dict(Counter(r.get("dataset", "showui") for r in extended))
    (cache / "partition-audit.json").write_text(json.dumps(old_audit, sort_keys=True, indent=2) + "\n")
    atomic_new(
        report / "power-supply-audit.json", json.dumps(audit, sort_keys=True, indent=2).encode() + b"\n"
    )
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    main(args.cache, args.report)
