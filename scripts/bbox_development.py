"""Freeze development inputs and run a single model against the entire fixed set."""

import argparse
import os
import re
import json
from pathlib import Path
import subprocess
import shutil

from wcd90_paths import recorded_path
from bbox_frozen import checked_bytes, indexed
from bbox_metrics import score
from run_bbox_blind import atomic_new, png_size, sha


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def lines(items):
    return b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n" for r in items)


def measurement_environment():
    exe = Path(shutil.which("tesseract")).resolve()
    lang = subprocess.check_output([str(exe), "--list-langs"], text=True)
    directory = Path(re.search(r'"([^"]+)"', lang).group(1))
    english = directory / "eng.traineddata"

    def query(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    return dict(
        os=query("sw_vers", "-productVersion"),
        build=query("sw_vers", "-buildVersion"),
        cpu=query("sysctl", "-n", "machdep.cpu.brand_string"),
        threads=4,
        memory_bytes=int(query("sysctl", "-n", "hw.memsize")),
        tesseract=str(exe),
        tesseract_sha256=sha(exe),
        english_data=str(english.resolve()),
        english_sha256=sha(english),
        ocr_threads=1,
        tessdata_prefix=os.environ.get("TESSDATA_PREFIX"),
        tesseract_version=query(str(exe), "--version").splitlines()[0],
    )


def freeze(cache, report):
    dataset = rows(cache / "dev-private.jsonl")
    if len(dataset) != 300 or len({r["id"] for r in dataset}) != 300:
        raise ValueError("incomplete development data")
    visual_types = json.loads((report / "development-types.json").read_bytes())
    inputs = []
    truth = []
    for row in dataset:
        ident = row["id"]
        image = cache / "evaluation-pool" / (ident + ".png")
        w, h = png_size(checked_bytes(image, row["png_sha256"]))
        inputs.append(dict(id=ident, image=str(image.resolve()), instruction=row["instruction"]))
        if (
            visual_types[ident]["type"] not in ("text", "icon", "mixed", "unclear")
            or not visual_types[ident]["reason"].strip()
        ):
            raise ValueError("development target lacks visual type evidence")
        truth.append(
            dict(
                id=ident,
                width=w,
                height=h,
                role=row["role"],
                visual_type=visual_types[ident]["type"],
                bbox=row["bbox"],
                cluster=row["cluster"],
                bbox_px=[v * n for v, n in zip(row["bbox"], [w, h, w, h])],
            )
        )
    report.mkdir(exist_ok=True, parents=True)
    atomic_new(cache / "development-inputs.jsonl", lines(inputs))
    atomic_new(report / "dev-truth.jsonl", lines(truth))
    built = Path("target/release/examples/bbox_evaluate").resolve()
    binary = (cache / "runs" / ("bbox-evaluate-" + sha(built))).resolve()
    if not binary.exists():
        shutil.copy2(built, binary)
    if sha(binary) != sha(built):
        raise ValueError("archived binary differs from build")
    selector = Path("artifacts/v1").resolve()
    baseline = json.loads(Path("reports/wcd87/lock.json").read_bytes())
    model_files = dict(baseline["v1"]["files"])
    for name in ("preprocessor_config.json", "tokenizer_config.json"):
        model_files[name] = sha(selector / name)
    pilot = rows(cache / "pilot/sources.jsonl")[0]
    warmup = dict(
        id="0" * 24,
        image=str((cache / "pilot" / (pilot["rgb_sha256"] + ".png")).resolve()),
        instruction="Select the first link",
    )
    checked_bytes(Path(warmup["image"]), pilot["png_sha256"])
    lock = dict(
        environment=measurement_environment(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        extraction_sha256={
            p: sha(Path("scripts") / p)
            for p in (
                "prepare_bbox_training.py",
                "prepare_bbox_evaluation.py",
                "bbox_evaluation_admission.py",
                "prepare_bbox_reserve.py",
                "partition_bbox_screens.py",
                "review_bbox_background.py",
                "prepare_bbox_history.py",
            )
        },
        warmup=warmup,
        warmup_sha256=pilot["png_sha256"],
        binary=str(binary),
        binary_sha256=sha(binary),
        selector_dir=str(selector),
        selector_files=model_files,
        selector_fingerprint=baseline["v1"]["fingerprint"],
        inputs_sha256=sha(cache / "development-inputs.jsonl"),
        truth_sha256=sha(report / "dev-truth.jsonl"),
        pixels={r["id"]: r["png_sha256"] for r in dataset},
    )
    atomic_new(
        report / "development-lock.json", json.dumps(lock, sort_keys=True, indent=2).encode() + b"\n"
    )


def predict(cache, report, source, detector, dest):
    lock = json.loads((report / "development-lock.json").read_bytes())
    if measurement_environment() != lock["environment"]:
        raise ValueError("development measurement environment changed")
    if sha(recorded_path(lock["binary"])) != lock["binary_sha256"]:
        raise ValueError("development binary changed")
    for name, expected in lock["selector_files"].items():
        if sha(recorded_path(lock["selector_dir"]) / name) != expected:
            raise ValueError("development selector changed")
    inputs = indexed(checked_bytes(cache / "development-inputs.jsonl", lock["inputs_sha256"]))
    truth = indexed(checked_bytes(report / "dev-truth.jsonl", lock["truth_sha256"]))
    for key, row in inputs.items():
        row["image"] = str(recorded_path(row["image"]))
        checked_bytes(Path(row["image"]), lock["pixels"][key])
    command = [recorded_path(lock["binary"]), "--source", source, "--model", recorded_path(lock["selector_dir"])]
    fingerprint = None
    if detector:
        fingerprint = sha(detector)
        command += ["--detector", str(detector.resolve())]
    dest.mkdir(parents=True, exist_ok=True)
    contract = dict(source=source, detector=fingerprint, lock=sha(report / "development-lock.json"))
    contract_path = dest / "contract.json"
    if contract_path.exists():
        if json.loads(contract_path.read_bytes()) != contract:
            raise ValueError("development resume mismatch")
    else:
        atomic_new(contract_path, json.dumps(contract, sort_keys=True).encode())
    closed = dest / "rows"
    closed.mkdir(exist_ok=True)
    missing = [r for key, r in inputs.items() if not (closed / (key + ".json")).exists()]
    if missing:
        path = dest / "remaining.jsonl"
        warmup = dict(lock["warmup"], image=str(recorded_path(lock["warmup"]["image"])))
        checked_bytes(Path(warmup["image"]), lock["warmup_sha256"])
        path.write_bytes(lines([warmup, *missing]))
        with subprocess.Popen(
            [*command, "--inputs", str(path)], stdout=subprocess.PIPE, text=True
        ) as proc:
            try:
                warm = json.loads(proc.stdout.readline())
                if (
                    warm["id"] != warmup["id"]
                    or warm.get("error")
                    or warm["checkpoint"] != lock["selector_fingerprint"]
                ):
                    raise ValueError("invalid development warm-up")
                for expected in missing:
                    row = json.loads(proc.stdout.readline())
                    if (
                        row["id"] != expected["id"]
                        or row["checkpoint"] != lock["selector_fingerprint"]
                        or row["detector"] != fingerprint
                    ):
                        raise ValueError("unexpected prediction provenance")
                    row["model_sha256"] = fingerprint
                    row.setdefault("error", None)
                    row.setdefault("click_px", None)
                    row.setdefault("candidates", [])
                    atomic_new(closed / (row["id"] + ".json"), lines([row]))
                if proc.stdout.readline() or proc.wait():
                    raise ValueError("development inference failed")
            except BaseException:
                proc.kill()
                raise
    body = b"".join((closed / (key + ".json")).read_bytes() for key in inputs)
    result = score(indexed(body), truth)
    (dest / "predictions.jsonl").write_bytes(body)
    (dest / "scores.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("source", choices=["freeze", "tile", "screen", "bbox", "order", "coordinates"])
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.source == "freeze":
        freeze(args.cache, args.report)
    else:
        print(json.dumps(predict(args.cache, args.report, args.source, args.detector, args.output)))
