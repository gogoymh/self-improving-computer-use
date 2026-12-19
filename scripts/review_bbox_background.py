"""Prepare visual review sheets, then apply explicit decisions to nested C/D labels."""

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw
import pyarrow.parquet as pq


def read(path):
    return json.loads(path.read_bytes())


def overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def prepare(cache):
    root = cache / "training"
    review = cache / "review"
    review.mkdir(exist_ok=True)
    identities = [json.loads(line) for line in (root / "identities.jsonl").read_bytes().splitlines()]
    by_id = {r["id"]: r for r in identities}
    sample = read(root / "review-sample.json")
    # Also review a harder, text-dense subset of the 2K cohort so C has reviewed backgrounds.
    all_rows = read(root / "all.json")["images"]
    extra = sorted(range(2000), key=lambda i: (-len(all_rows[i]["boxes"]), identities[i]["id"]))[:40]
    sample += [identities[i]["id"] for i in extra if identities[i]["id"] not in sample]
    samples = set(sample)
    annotations = {}
    for shard in sorted({by_id[k]["shard"] for k in samples}):
        cols = ["id", "width", "height", "labels", "texts", "interactable", "bboxes"]
        pf = pq.ParquetFile(cache / ("screenparse-" + Path(shard).name))
        for batch in pf.iter_batches(columns=cols, batch_size=128):
            for row in batch.to_pylist():
                if row["id"] in samples:
                    annotations[row["id"]] = row
    candidates = []
    for i, key in enumerate(sample):
        row = annotations[key]
        w, h = row["width"], row["height"]
        elements = []
        buttons = []
        for j, (role, text, active, box) in enumerate(
            zip(row["labels"], row["texts"], row["interactable"], row["bboxes"])
        ):
            x, y, bw, bh = box
            if active:
                buttons.append([x, y, x + bw, y + bh])
            elif role in ("Text", "Heading") and text and 0 <= x < x + bw <= w and 0 <= y < y + bh <= h:
                elements.append((len(text), j, [x, y, x + bw, y + bh], role, text))
        choices = [e for e in elements if not any(overlap(e[2], b) for b in buttons)]
        chosen = max(choices, default=None)
        identity = by_id[key]
        with Image.open(root / (identity["rgb_sha256"] + ".image")) as original:
            shot = original.convert("RGB")
        panel = Image.new("RGB", (420, 238), "white")
        draw = ImageDraw.Draw(panel)
        candidate = dict(
            index=i,
            id=key,
            source=identity["shard"],
            annotation=None,
            section="random" if i < 200 else "dense",
        )
        if chosen:
            _, j, box, role, text = chosen
            candidate.update(
                annotation=j, role=role, bbox=[1000 * v / n for v, n in zip(box, [w, h, w, h])]
            )
            crop = shot.crop(tuple(box))
            crop.thumbnail((204, 110))
            panel.paste(crop, (213, 27))
            draw.multiline_text((213, 140), "\n".join(textwrap.wrap(text[:115], 28))[:135], fill="black")
            ImageDraw.Draw(shot).rectangle(box, outline="red", width=max(2, w // 250))
        shot.thumbnail((207, 195))
        panel.paste(shot, (0, 28))
        draw.text((4, 4), f"{i}  {identity['site']}"[:62], fill="black")
        if i % 8 == 0:
            sheet = Image.new("RGB", (840, 952), "white")
        sheet.paste(panel, ((i % 2) * 420, (i % 8 // 2) * 238))
        if i % 8 == 7 or i + 1 == len(sample):
            sheet.save(review / f"sheet-{i // 8:02}.jpg", quality=90)
        candidates.append(candidate)
    (review / "candidates.json").write_text(json.dumps(candidates, sort_keys=True) + "\n")


def apply(cache, decisions):
    root = cache / "training"
    review = cache / "review"
    candidates = read(review / "candidates.json")
    verdict = read(decisions)
    if set(verdict) != {str(r["index"]) for r in candidates}:
        raise ValueError("incomplete visual review")
    chosen = {}
    for item in candidates:
        approval = verdict[str(item["index"])]
        if approval["decision"] not in ("background", "ignore") or not approval["reason"].strip():
            raise ValueError("missing review decision or rationale")
        if item["annotation"] is None:
            if approval["decision"] == "background":
                raise ValueError("missing source region")
            continue
        chosen[item["id"]] = (item, approval)
    dataset = read(root / "all.json")
    identities = [json.loads(line) for line in (root / "identities.jsonl").read_bytes().splitlines()]
    for row, identity in zip(dataset["images"], identities):
        if identity["id"] not in chosen:
            continue
        item, approval = chosen[identity["id"]]
        if approval["decision"] == "background":
            row["review"]["background"].append(
                dict(
                    bbox=item["bbox"],
                    reason=approval["reason"],
                    source=f"{item['source']}:{item['id']}:{item['annotation']}:{identity['source_sha256']}",
                )
            )
        else:
            row["review"]["ignore"].append(item["bbox"])
    for name in ("A", "B"):
        path = root / (name + ".json")
        cohort = read(path)
        for row, full in zip(cohort["images"], dataset["images"]):
            if row["image"] != full["image"]:
                raise ValueError("misaligned partial cohort")
            row["review"]["ignore"] = full["review"]["ignore"]
        path.write_text(json.dumps(cohort, sort_keys=True, separators=(",", ":")) + "\n")
    for name, images in [("C", dataset["images"][:2000]), ("D", dataset["images"])]:
        (root / (name + ".json")).write_text(
            json.dumps(dict(schema=dataset["schema"], images=images), sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    if args.decisions:
        apply(args.cache, args.decisions)
    else:
        prepare(args.cache)
