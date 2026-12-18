"""Extract the Apache-2.0 PP-OCRv6 Small stem. Offline artifact preparation only."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import onnx
from onnx.numpy_helper import to_array

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("stem", type=Path)
    args = parser.parse_args()
    source = json.loads((ROOT / "scripts/locate_paddle.json").read_text())["det"]
    model_bytes = args.onnx.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != source["sha256"]["inference.onnx"]:
        raise ValueError("wrong PP-OCRv6 Small ONNX bytes")
    graph = onnx.load_model_from_string(model_bytes).graph
    first = graph.node[0]
    if first.op_type != "Conv" or list(first.input) != ["x", "conv2d_112.w_0", "_v_680"]:
        raise ValueError("unexpected PP-OCRv6 first convolution")
    tensors = {tensor.name: tensor for tensor in graph.initializer}
    header = {}
    data = bytearray()
    for key, shape, initializer in [
        ("weight", [24, 27], first.input[1]),
        ("bias", [24], first.input[2]),
    ]:
        values = to_array(tensors[initializer]).reshape(shape).astype("<f4")
        raw = values.tobytes()
        header["screen_bbox_v1.stem." + key] = {
            "dtype": "F32", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]
        }
        data.extend(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with args.stem.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        out.write(data)


if __name__ == "__main__":
    main()
