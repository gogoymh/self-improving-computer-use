#!/usr/bin/env python3
"""Check the layout of the banner's bottom tagline strip (rows 71-79 of the 240x80 grid).

Usage: python3 scripts/banner_layout.py [--gif assets/banner.gif] [--check center|balance|corners|all]
Prints the measurements as JSON and exits 1 when a check fails.
  center   pixels lit in >= 90% of frames (the phrase and rail caps) are centered within 3 px
  balance  lit pixels, summed over all frames, split between the left and right half 0.8-1.25
  corners  every frame has lit pixels in both bottom corners (x < 50 and x >= 190)
"""
import argparse
import json
import sys

from PIL import Image, ImageSequence

SCALE, W = 4, 240
Y0, Y1 = 71, 80
LUMA = 70  # above the background, grid and dim tones


def lit_masks(path):
    masks = []
    for fr in ImageSequence.Iterator(Image.open(path)):
        rgb = fr.convert("RGB").resize((fr.width // SCALE, fr.height // SCALE), Image.NEAREST)
        px = rgb.load()
        masks.append({(x, y) for y in range(Y0, Y1) for x in range(W)
                      if 0.299 * px[x, y][0] + 0.587 * px[x, y][1] + 0.114 * px[x, y][2] > LUMA})
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", default="assets/banner.gif")
    ap.add_argument("--check", default="all", choices=["center", "balance", "corners", "all"])
    args = ap.parse_args()
    masks = lit_masks(args.gif)
    n = len(masks)
    count = {}
    for m in masks:
        for p in m:
            count[p] = count.get(p, 0) + 1
    steady = [x for (x, _), c in count.items() if c >= 0.9 * n]
    center = (min(steady) + max(steady)) / 2 if steady else -1
    left = sum(c for (x, _), c in count.items() if x < W // 2)
    right = sum(c for (x, _), c in count.items() if x >= W // 2)
    ratio = right / left if left else 0
    corner_frames = sum(1 for m in masks if any(x < 50 for x, _ in m) and any(x >= 190 for x, _ in m))
    res = {"steady_min_x": min(steady, default=-1), "steady_max_x": max(steady, default=-1),
           "center": center, "right_left_ratio": round(ratio, 3), "corner_frames": corner_frames, "frames": n}
    print(json.dumps(res))
    checks = {
        "center": abs(center - W / 2) <= 3,
        "balance": 0.8 <= ratio <= 1.25,
        "corners": corner_frames == n,
    }
    failed = [k for k, ok in checks.items() if not ok and args.check in (k, "all")]
    for k in failed:
        print(f"[banner_layout] FAIL {k}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
