#!/usr/bin/env python3
"""Build the ScreenSpot-v2 sample that `sicu locate --samples` scores with the point-in-box metric.

Val side only: the 64 `val` samples of data/benchmarks_v2/screenspot-v2 (desktop + web), plus a
seeded draw of ScreenSpot-v2 *mobile* samples. The v2 split was built from desktop_v2 + web_v2
alone, so no mobile screenshot was ever used for fitting, shortlist tuning, gate calibration or
the confirm run. Nothing from `train` or `confirm` is used.

Output: data/benchmarks_v2/screenspot-v2-locate/samples.jsonl (git-ignored), one JSON object per
line with sample_id, source, instruction, state_context, image_path (relative to the file) and
target_bbox (normalized x1, y1, x2, y2).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

MOBILE_URL = (
    "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspot_mobile_v2.json"
)


def fetch_json(url: str) -> object:
    headers = {"User-Agent": "sicu/0.3"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="data/benchmarks_v2")
    ap.add_argument("--zip", default="data/cache/screenspotv2_image.zip")
    ap.add_argument("--mobile", type=int, default=136, help="mobile samples to draw")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = root / "screenspot-v2-locate"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for line in (root / "screenspot-v2" / "samples.jsonl").read_text().splitlines():
        s = json.loads(line)
        if s.get("dataset_split") != "val":
            continue
        rows.append(
            {
                "sample_id": s["sample_id"],
                "source": "val",
                "instruction": s["instruction"],
                "state_context": s["state_context"],
                "image_path": f"../screenspot-v2/{s['image_path']}",
                "target_bbox": s["target_bbox"],
            }
        )
    n_val = len(rows)

    mobile = fetch_json(MOBILE_URL)
    assert isinstance(mobile, list)
    zf = zipfile.ZipFile(args.zip)
    names = {Path(n).name: n for n in zf.namelist()}
    pool = [(i, r) for i, r in enumerate(mobile) if r["img_filename"] in names]
    random.Random(args.seed).shuffle(pool)
    for i, r in pool[: args.mobile]:
        fname = r["img_filename"]
        data = zf.read(names[fname])
        dst = out_dir / "images" / fname
        if not dst.is_file():
            dst.write_bytes(data)
        w, h = Image.open(io.BytesIO(data)).size
        x, y, bw, bh = r["bbox"]
        rows.append(
            {
                "sample_id": f"ssv2_mobile_{i}_{fname[:12]}",
                "source": "mobile",
                "instruction": f"Click the element to: {r['instruction']}",
                "state_context": f"Mobile GUI ({r.get('data_source', 'mobile')}, {r.get('data_type', 'ui')}).",
                "image_path": f"images/{fname}",
                "target_bbox": {
                    "x1": round(x / w, 5),
                    "y1": round(y / h, 5),
                    "x2": round((x + bw) / w, 5),
                    "y2": round((y + bh) / h, 5),
                },
            }
        )
    with open(out_dir / "samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {
        "benchmark": "ScreenSpot-v2",
        "metric": "point in ground-truth box",
        "val_samples": n_val,
        "mobile_samples": len(rows) - n_val,
        "mobile_pool": len(pool),
        "seed": args.seed,
        "note": "val of the v2 image-disjoint split plus held-out mobile samples; no train or confirm sample",
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
