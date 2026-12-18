"""Run one locked arm on missing anonymous inputs and seal complete prediction rows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

from bbox_isolation import isolated_command, stage_image
from bbox_frozen import ARMS, blind_input, checked_bytes, indexed


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("expected lossless PNG")
    pos = 8
    chunks = []
    while pos < len(data):
        size = struct.unpack_from(">I", data, pos)[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + size]
        crc = struct.unpack_from(">I", data, pos + 8 + size)[0]
        if kind not in (b"IHDR", b"IDAT", b"IEND") or zlib.crc32(kind + payload) != crc:
            raise ValueError("metadata or corrupt PNG chunk")
        if kind == b"IHDR":
            width, height = struct.unpack_from(">II", payload)
            if len(payload) != 13 or payload[8:10] != bytes([8, 2]) or min(width, height) < 8:
                raise ValueError("expected 8-bit RGB image")
        chunks.append(kind)
        pos += 12 + size
    if len(chunks) < 3 or chunks != [b"IHDR"] + [b"IDAT"] * (len(chunks) - 2) + [b"IEND"]:
        raise ValueError("invalid PNG sequence")
    return width, height


def atomic_new(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"immutable file differs: {path}")
    finally:
        os.unlink(temp.name)


def run(root, pixels, arm):
    lock_path = root / "test-lock.json"
    lock = json.loads(lock_path.read_bytes())
    inputs = indexed(checked_bytes(root / "inputs.jsonl", lock["inputs_sha256"]))
    private = indexed(checked_bytes(pixels.parent / "test-inputs.jsonl", lock["private_inputs_sha256"]))
    if private.keys() != inputs.keys():
        raise ValueError("private test inputs differ from frozen public catalog")
    binary = Path(lock["binary"]).expanduser().resolve()
    if sha(binary) != lock["binary_sha256"]:
        raise ValueError("executable changed")
    model = Path(lock["selector_dir"]).expanduser().resolve()
    for name, expected in lock["selector_files"].items():
        if sha(model / name) != expected:
            raise ValueError("selector or preprocessing changed")
    spec = lock["arms"][arm]
    command = [str(binary), "--model", str(model), "--source", spec["source"]]
    detector = None
    if spec["source"] == "bbox":
        path = Path(spec["checkpoint"]).expanduser().resolve()
        if sha(path) != spec["sha256"]:
            raise ValueError("detector checkpoint changed")
        command += ["--detector", str(path)]
        detector = path
    work = pixels.parent / "runs" / "closed-rows" / sha(lock_path) / arm
    work.mkdir(parents=True, exist_ok=True)
    missing = []
    sizes = {}
    for key, row in private.items():
        blind_input(row)
        if inputs[key] != dict(
            id=key,
            png_sha256=row["png_sha256"],
            instruction_sha256=hashlib.sha256(row["instruction"].encode()).hexdigest(),
        ):
            raise ValueError("instruction or image changed")
        image = pixels / (key + ".png")
        sizes[key] = png_size(checked_bytes(image, row["png_sha256"]))
        if not (work / (key + ".json")).exists():
            missing.append(dict(id=key, image=str(image.resolve()), instruction=row["instruction"]))
    if missing:
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            warmup = dict(lock["warmup"])
            checked_bytes(Path(warmup["image"]), lock["warmup_sha256"])
            if warmup["id"] in private:
                raise ValueError("warm-up overlaps a test ID")
            for row in [warmup, *missing]:
                image = directory / (row["id"] + ".png")
                stage_image(Path(row["image"]), image)
                row["image"] = str(image)
            path = directory / "batch.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in [warmup, *missing]))
            isolated = isolated_command(
                [*command, "--inputs", str(path)],
                directory,
                pixels.parent,
                model,
                lock["selector_files"],
                detector,
                [root],
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TESSDATA_PREFIX")
            }
            with subprocess.Popen(isolated, cwd=d, env=env, stdout=subprocess.PIPE, text=True) as proc:
                try:
                    warm = json.loads(proc.stdout.readline())
                    if (
                        warm["id"] != warmup["id"]
                        or warm.get("error")
                        or warm["checkpoint"] != lock["selector_fingerprint"]
                    ):
                        raise ValueError("invalid test warm-up")
                    for item in missing:
                        row = json.loads(proc.stdout.readline())
                        key = item["id"]
                        if (
                            row["id"] != key
                            or row["checkpoint"] != lock["selector_fingerprint"]
                            or row["detector"] != spec.get("sha256")
                        ):
                            raise ValueError("prediction identity mismatch")
                        prediction = row.get("prediction")
                        width, height = sizes[key]
                        row["error"] = row.get("error")
                        row.setdefault("candidates", [])
                        point = row.setdefault("click_px", None)
                        if prediction is not None and (
                            point is None or not (0 <= point[0] < width and 0 <= point[1] < height)
                        ):
                            raise ValueError("missing or invalid production click")
                        atomic_new(
                            work / (key + ".json"), json.dumps(row, sort_keys=True).encode() + b"\n"
                        )
                    if proc.stdout.readline() or proc.wait():
                        raise ValueError("unexpected inference process termination")
                except BaseException:
                    proc.kill()
                    raise
    final = root / (arm + ".jsonl")
    body = b"".join((work / (key + ".json")).read_bytes() for key in inputs)
    if final.exists():
        if final.read_bytes() != body:
            raise ValueError("sealed predictions differ")
    else:
        atomic_new(final, body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    run(args.report, args.images, args.arm)
