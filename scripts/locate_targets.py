"""Scoring only. Project pinned ScreenSpot-v2 annotations onto a completed split."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from PIL import Image

HASHES = {
    "desktop": "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4",
    "web": "3e89e245d69f56a8e8f430917dc02f95b6fc36f8c8f2836c2cafe4dad10e823d",
    "mobile": "fdd1595b64179e31407eed5929fa12e80adc6ba2ee372a3802d36da379ea1825",
}


def project(split, work):
    groups = ["desktop", "web"] if split == "val" else ["mobile"]
    labels = {}
    for group in groups:
        data = (work / f"{group}-labels.json").read_bytes()
        if sha256(data).hexdigest() != HASHES[group]:
            raise ValueError("unexpected annotation release")
        labels[group] = json.loads(data)
    targets = {}
    for line in Path(f"reports/locate/{split}.jsonl").read_text().splitlines():
        item = json.loads(line)
        sid = item["sample_id"]
        group, index, prefix = re.fullmatch(
            r"ssv2_(?:v2_)?(desktop|web|mobile)_(\d+)_(.*)", sid
        ).groups()
        raw = labels[group][int(index)]
        if (
            not raw["img_filename"].startswith(prefix)
            or item["instruction"] != "Click the element to: " + raw["instruction"]
        ):
            raise ValueError(sid)
        with Image.open(item["image_path"]) as image:
            w, h = image.size
        x, y, width, height = raw["bbox"]
        targets[sid] = {"x1": x / w, "y1": y / h, "x2": (x + width) / w, "y2": (y + height) / h}
    return targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "mobile"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(project(args.split, args.work), sort_keys=True, indent=2))
