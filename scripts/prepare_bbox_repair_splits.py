"""Admit development and holdout rasters before either split's predictions."""

import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

from partition_bbox_screens import SimilarityIndex
from PIL import Image, ImageDraw
from bbox_repair_paths import OUTPUT as OUT, seal
from wcd90_paths import PROJECT

PUBLIC = PROJECT / "reports/wcd95"
OLD = PROJECT / "reports/wcd90"


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def signature(im):
    pixels = hashlib.sha256(
        f"{im.width}x{im.height}:".encode() + im.tobytes()
    ).hexdigest()
    gray = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = sum(
        (gray[i] > gray[i + 1]) << (y * 8 + x)
        for y in range(8)
        for x in range(8)
        for i in [y * 9 + x]
    )
    return pixels, im.width / im.height, bits


def main():
    old = sum(
        (lines(OLD / (k + "-identities.jsonl")) for k in ("train", "dev", "test")), []
    )
    ids = {r["source_id"] for r in old}
    pixels = {r["rgb_sha256"] for r in old}
    raw = {r["source_sha256"] for r in old}
    sites = {r["site"].lower().removeprefix("www.") for r in old if r["site"]}
    near = SimilarityIndex()
    for r in old:
        near.add(r["aspect"], int(r["dhash"], 16), r["id"])
    accepted = []

    def admit(path, key, site, source, box, typ, split):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if key in ids or digest in raw or site in sites:
            return False
        with Image.open(io.BytesIO(data)) as shot:
            if shot.width * shot.height > 18_000_000:
                return False
            im = shot.convert("RGB")
        pix, aspect, bits = signature(im)
        if pix in pixels or near.matches(aspect, bits):
            return False
        w, h = im.size
        a, b, c, d = box
        if not 0 <= a < c <= 1 or not 0 <= b < d <= 1:
            return False
        raw.add(digest)
        pixels.add(pix)
        ids.add(key)
        near.add(aspect, bits, key)
        identifier = hashlib.sha256((source + "/" + key).encode()).hexdigest()[:24]
        accepted.append(
            dict(
                id=identifier,
                image=str(path),
                source_id=key,
                site=site,
                source=source,
                split=split,
                rgb_sha256=pix,
                source_sha256=digest,
                dhash=f"{bits:016x}",
                aspect=aspect,
                width=w,
                height=h,
                bbox=box,
                bbox_px=[a * w, b * h, c * w, d * h],
                visual_type=typ,
            )
        )
        return True

    for slug in ("screenspot-pro", "osworld-g", "multimodal-mind2web"):
        directory = PROJECT / "data/benchmarks" / slug
        count = 0
        for r in sorted(
            lines(directory / "samples.jsonl"), key=lambda r: r["sample_id"]
        ):
            if not r["image_path"] or not r["target_bbox"]:
                continue
            typ = "icon" if "icon" in r["state_context"].lower() else "complex"
            if slug == "screenspot-pro" and typ != "icon":
                continue
            if slug == "multimodal-mind2web":
                site = r["metadata"]["website"].lower()
                if any(site in s.split(".") for s in sites):
                    continue
            else:
                site = slug + "/" + r["metadata"].get("application", "desktop")
            count += admit(
                directory / r["image_path"],
                r["sample_id"],
                site,
                slug,
                [r["target_bbox"][k] for k in ("x1", "y1", "x2", "y2")],
                typ,
                "extension",
            )
            if count == 20:
                break
    history = json.loads(
        gzip.decompress((OLD / "historical-inventory.json.gz").read_bytes())
    )
    ids.update(history["ids"])
    raw.update(history["raw"])
    pixels.update(history["pixels"])
    for key, (aspect, bits) in history["pixels"].items():
        near.add(aspect, bits, key)
    temp = OUT / "holdout-images"
    temp.mkdir(exist_ok=True)
    with zipfile.ZipFile(PROJECT / "data/cache/omniact_data.zip") as archive:
        count = 0
        for image in sorted(
            s
            for s in archive.namelist()
            if s.startswith("data/data/desktop/") and s.endswith(".png")
        ):
            meta = image.replace(
                "data/data/desktop/", "data/metadata/desktop/boxes/"
            ).replace(".png", ".json")
            if meta not in archive.namelist():
                continue
            data = archive.read(image)
            path = temp / (hashlib.sha256(data).hexdigest() + ".png")
            path.write_bytes(data)
            with Image.open(path) as shot:
                w, h = shot.size
            for _, r in sorted(json.loads(archive.read(meta)).items()):
                if not r.get("valid", 1):
                    continue
                a, b = r["top_left"]
                c, d = r["bottom_right"]
                if admit(
                    path,
                    image,
                    "desktop/" + image.split("/")[-2],
                    "omniact-native",
                    [a / w, b / h, c / w, d / h],
                    "desktop",
                    "holdout",
                ):
                    count += 1
                break
            if count == 20:
                break
    # Visual review, before running either detector on the extension. An app
    # window can itself display a third-party site with unknown provenance.
    rejected = json.loads((PUBLIC / "extension-review.json").read_bytes())
    accepted = [r for r in accepted if r["id"] not in rejected]
    for split in ("extension", "holdout"):
        records = [r for r in accepted if r["split"] == split]
        print(split, len(records), flush=True)
        rasters = OUT / "evaluation-rasters"
        rasters.mkdir(exist_ok=True)
        for r in records:
            seal(rasters / r["source_sha256"], Path(r["image"]).read_bytes())
        seal(
            OUT / f"{split}-inputs.jsonl",
            (
                "".join(
                    json.dumps({k: r[k] for k in ("id", "image")}) + "\n"
                    for r in records
                )
            ).encode(),
        )
        seal(
            PUBLIC / f"{split}-truth.jsonl",
            (
                "".join(
                    json.dumps(
                        {k: v for k, v in r.items() if k != "image"}, sort_keys=True
                    )
                    + "\n"
                    for r in records
                )
            ).encode(),
        )
        for page in range(0, len(records), 12):
            sheet = Image.new("RGB", (960, 720), "white")
            for j, r in enumerate(records[page : page + 12]):
                im = Image.open(r["image"]).convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle(
                    r["bbox_px"], outline="red", width=max(2, im.width // 270)
                )
                im.thumbnail((238, 206))
                x = (j % 4) * 240
                y = (j // 4) * 240
                sheet.paste(im, (x, y + 20))
                ImageDraw.Draw(sheet).text(
                    (x, y), f"{page + j}: {r['source']}", fill="black"
                )
            sheet.save(OUT / f"{split}-{page}.jpg")


if __name__ == "__main__":
    main()
