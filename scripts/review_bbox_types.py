"""Make pre-prediction target crops for reviewing the 300 private development screens."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def prepare(cache):
    rows = [json.loads(s) for s in (cache / "dev-private.jsonl").read_bytes().splitlines()]
    if len(rows) != 300:
        raise ValueError("incomplete development set")
    dest = cache / "development-review"
    dest.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        if i % 12 == 0:
            sheet = Image.new("RGB", (920, 780), "white")
        x = (i % 3) * 306
        y = (i % 12 // 3) * 195
        with Image.open(cache / "evaluation-pool" / (row["id"] + ".png")) as im:
            w, h = im.size
            box = [v * n for v, n in zip(row["bbox"], [w, h, w, h])]
            region = im.crop(
                (
                    int(box[0]),
                    int(box[1]),
                    max(int(box[0]) + 1, round(box[2])),
                    max(int(box[1]) + 1, round(box[3])),
                )
            )
            region.thumbnail((298, 84))
            sheet.paste(region, (x + 3, y + 20))
            display = im.copy()
        draw = ImageDraw.Draw(display)
        draw.rectangle(box, outline="red", width=4)
        display.thumbnail((135, 80))
        sheet.paste(display, (x + 3, y + 109))
        d = ImageDraw.Draw(sheet)
        d.text((x + 3, y + 2), f"{i}  {row['role']}", fill="black")
        if i % 12 == 11:
            sheet.save(dest / f"sheet-{i // 12:02}.jpg", quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
