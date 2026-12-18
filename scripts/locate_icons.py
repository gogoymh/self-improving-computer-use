"""Optional isolated OmniParser detector. Reads one PNG, emits normalized boxes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def detect(image, weights):
    data = Path(weights).read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "c0d3d261e3368a5e51fe0d632c5d62e4bd4da489ac4b95fbbee450eb640e36fe"
    ):
        raise ValueError("unexpected icon detector")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    model = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    scale = 640 / max(image.size)
    w, h = [round(n * scale) for n in image.size]
    dx, dy = (640 - w) // 2, (640 - h) // 2
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), (dx, dy))
    pixels = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    rows = model.run(None, {"images": pixels})[0][0].T
    # Descending confidence. Rust applies the same IoU and center suppression as OCR.
    for x, y, bw, bh, score in rows[np.argsort(-rows[:, 4], kind="stable")]:
        if score < 0.05:
            break
        yield [
            float((x - dx - bw / 2) / w),
            float((y - dy - bh / 2) / h),
            float((x - dx + bw / 2) / w),
            float((y - dy + bh / 2) / h),
        ]


if __name__ == "__main__":
    print(json.dumps(list(detect(Image.open(sys.stdin.buffer), sys.argv[1])), allow_nan=False))
