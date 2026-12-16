#!/usr/bin/env python3
"""Measure the README banner GIF so its flashiness can be checked automatically.

Usage: python3 scripts/banner_metrics.py [assets/banner.gif] [--min KEY=VALUE ...] [--max KEY=VALUE ...]
Prints the metrics as JSON and exits 1 when a --min/--max bound fails.
Keys: frames, frame_ms, colors, change_mean, change_min, bytes, width, height.
"""
import json
import os
import sys

from PIL import Image, ImageSequence

SCALE = 4


def measure(path):
    im = Image.open(path)
    frames, durs, colors = [], set(), set()
    for fr in ImageSequence.Iterator(im):
        durs.add(fr.info.get("duration", 0))
        rgb = fr.convert("RGB").resize((fr.width // SCALE, fr.height // SCALE), Image.NEAREST)
        frames.append(rgb.tobytes())
        colors.update(c for _, c in rgb.getcolors(1 << 16))
    changes = []
    for a, b in zip(frames, frames[1:] + frames[:1]):  # includes the loop seam
        n = len(a) // 3
        changes.append(sum(a[3 * i:3 * i + 3] != b[3 * i:3 * i + 3] for i in range(n)) / n)
    return {
        "frames": len(frames), "frame_ms": max(durs), "colors": len(colors),
        "change_mean": round(sum(changes) / len(changes), 4), "change_min": round(min(changes), 4),
        "bytes": os.path.getsize(path), "width": im.size[0], "height": im.size[1],
    }


def main(argv):
    path = "assets/banner.gif"
    bounds, ok = [], True
    i = 0
    while i < len(argv):
        if argv[i] in ("--min", "--max"):
            k, v = argv[i + 1].split("=")
            bounds.append((argv[i], k, float(v)))
            i += 2
        else:
            path = argv[i]
            i += 1
    m = measure(path)
    print(json.dumps(m))
    for kind, k, v in bounds:
        good = m[k] >= v if kind == "--min" else m[k] <= v
        if not good:
            print(f"[banner_metrics] FAIL {k}={m[k]} {'<' if kind == '--min' else '>'} {v}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
