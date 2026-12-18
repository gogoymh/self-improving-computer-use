"""Prepare and score the pinned screen-bbox-v1 benchmark. Run from the repository root."""
import argparse
import json
import os
import re
import struct
import zipfile
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from build_locate_report import CHECKPOINT, metrics, paired, read_rows, score
from build_locate_ocr import validate as validate_ocr
from locate_inputs import restore_images, verify
from locate_targets import HASHES

LOCATE = Path("reports/locate")
SPLITS = Path("reports/split-manifest-v2.json")
SCREENSPOT = ("https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/"
              "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c")
UIVISION = ("https://huggingface.co/datasets/ServiceNow/ui-vision/resolve/"
            "766c66aeffef16608d4916525902d9fb2598d7ce")
UIVISION_LABELS = "7c7181c929e718c16725858f461c60f32fc499f2041b92db4df6a2cc49542dd4"
UIVISION_SLUG = "uivision"
SHORTLIST = ("som=true,vision=true,profile=FastCpu,grounding=zoom_shortlist,"
             "zoom_w=0.70,zoom_k=8,early_exit=1.01,verify_cap=0.75")

# Visible search-entry fields whose target rectangles were checked against the
# existing WCD-82 screenshots. Icon-only search actions are outside this group.
SEARCH_FIELDS = {
    "ssv2_v2_desktop_22_pc_133ac2cd-",
    "ssv2_v2_desktop_319_pc_odcu20.pn",
    "ssv2_v2_desktop_242_pc_1d6fb8dc-",
    "ssv2_v2_desktop_305_pc_97ce9c11-",
}


def digest(data):
    return sha256(data).hexdigest()


def cached(path, expected, get):
    data = path.read_bytes() if path.is_file() else get()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def download(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def screenspot_labels(work, group):
    return json.loads(cached(
        work / "upstream" / f"{group}-labels.json", HASHES[group],
        lambda: download(f"{SCREENSPOT}/screenspot_{group}_v2.json"),
    ))


def screenspot_sample(sid, labels):
    group, index, prefix = re.fullmatch(
        r"ssv2_(?:v2_)?(desktop|web|mobile)_(\d+)_(.*)", sid
    ).groups()
    row = labels[group][int(index)]
    if not row["img_filename"].startswith(prefix):
        raise ValueError(f"ScreenSpot sample ID changed: {sid}")
    return row


def fit_dataset(work):
    """Convert only official boxes. Group by image, and mark all coverage partial."""
    from PIL import Image
    from io import BytesIO

    manifest = json.loads(SPLITS.read_bytes())
    fit = [item for item in manifest["tuning"]
           if item["benchmark"] == "ScreenSpotV2" and item["role"] == "fit"]
    fit_ids = {item["sample_id"] for item in fit}
    held_out = set(json.loads((LOCATE / "images.json").read_bytes()).values())
    held_out.update(item["image_sha256"] for item in manifest["confirm"] + manifest["tuning"]
                    if item["sample_id"] not in fit_ids)
    if any(item["image_sha256"] in held_out for item in fit):
        raise ValueError("training image overlaps a held-out split")
    labels = {group: screenspot_labels(work, group) for group in ("desktop", "web")}
    images = {}
    with ExitStack() as stack:
        archive_path = Path("data/cache/screenspotv2_image.zip")
        archive = None
        for item in fit:
            raw = screenspot_sample(item["sample_id"], labels)
            sha = item["image_sha256"]
            if sha not in images:
                path = Path("data/benchmarks_v2/screenspot-v2/images") / f"{sha[:16]}.png"
                if not path.is_file() and archive is None:
                    archive = stack.enter_context(zipfile.ZipFile(archive_path))
                    names = {Path(name).name: name for name in archive.namelist()}
                data = cached(path, sha, lambda: archive.read(names[raw["img_filename"]]))
                with Image.open(BytesIO(data)) as image:
                    w, h = image.size
                images[sha] = ({
                    "image": Path(os.path.relpath(path, work)).as_posix(),
                    "coverage": "partial",
                    "boxes": [],
                }, w, h)
            example, w, h = images[sha]
            x, y, bw, bh = raw["bbox"]
            box = [1000*x/w, 1000*y/h, 1000*(x+bw)/w, 1000*(y+bh)/h]
            if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
                raise ValueError(f"invalid official annotation {item['sample_id']}: {box}")
            label = {"bbox": box, "role": raw["data_type"]}
            if label not in example["boxes"]:
                example["boxes"].append(label)
    rows = [row for row, _, _ in images.values()]
    path = work / "fit.json"
    path.write_text(json.dumps({"schema": "sicu-screen-bbox/1", "images": rows}) + "\n")
    print(json.dumps({"images": len(rows), "roles": Counter(
        box["role"] for row in rows for box in row["boxes"]), "sha256": digest(path.read_bytes())}))


def uivision_data(work, prepare=False):
    manifest = json.loads(SPLITS.read_bytes())
    selected = [row for row in manifest["tuning"]
                if row["benchmark"] == "UiVision" and row["role"] == "gate"]
    labels = json.loads(cached(
        work / "upstream" / "uivision-basic.json", UIVISION_LABELS,
        lambda: download(f"{UIVISION}/annotations/element_grounding/element_grounding_basic.json"),
    ))
    inputs, answers = [], {}
    for item in selected:
        sid = item["sample_id"]
        index = int(sid.removeprefix("uivision_v2_"))
        row = labels[index]
        path = Path(f"data/benchmarks_v2/ui-vision/images/orig_{index:04d}.png")
        if prepare:
            cached(path, item["image_sha256"], lambda: download(f"{UIVISION}/images/{row['image_path']}"))
        inputs.append({"sample_id": sid, "image_path": path.as_posix(),
                       "instruction": f"Click the UI element: {row['prompt_to_evaluate']}"})
        if not prepare:
            w, h = row["image_size"]
            x1, y1, x2, y2 = row["bbox"]
            answers[sid] = (dict(x1=x1/w, y1=y1/h, x2=x2/w, y2=y2/h),
                            row["element_type"], row["category"])
    return inputs, answers


def input_path(work, split):
    return (work if split == UIVISION_SLUG else LOCATE) / f"{split}.jsonl"


def labels_for(work, split, inputs):
    if split == UIVISION_SLUG:
        expected, answers = uivision_data(work)
        if expected != inputs:
            raise ValueError("UI-Vision blind manifest mismatch")
        return answers
    boxes = json.loads((LOCATE / "scoring" / f"{split}.json").read_bytes())
    groups = ("desktop", "web") if split == "val" else ("mobile",)
    labels = {group: screenspot_labels(work, group) for group in groups}
    return {sid: (box, screenspot_sample(sid, labels)["data_type"], None)
            for sid, box in boxes.items()}


def overlap(predicted, target):
    a = [predicted[k] for k in ("x1", "y1", "x2", "y2")]
    b = [target[k] for k in ("x1", "y1", "x2", "y2")]
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter
    return inter / union if union else 0


def summarize(rows):
    result = metrics(rows)
    result["iou50_recalled"] = sum(r["iou50_recalled"] for r in rows)
    return result


def score_split(work, split):
    path = input_path(work, split)
    inputs = read_rows(path)
    train = json.loads((work / "train.json").read_bytes())
    arms = [
        ("initial", work / f"{split}-initial.jsonl", train["base_checkpoint"]),
        ("tuned", work / f"{split}-tuned.jsonl", train["checkpoint"]),
    ]
    if split != UIVISION_SLUG:
        arms.append(("ppocrv6-onnx", LOCATE / "ocr" / f"{split}-paddle-48.jsonl", None))
    # Read complete sealed predictions before opening scoring annotations.
    predictions = [(arm, file, expected, read_rows(file)) for arm, file, expected in arms]
    answers = labels_for(work, split, inputs)
    result, runs = {}, {}
    for arm, file, expected, rows in predictions:
        ids = [row["sample_id"] for row in rows]
        if ids != [row["sample_id"] for row in inputs] or set(ids) != answers.keys() or len(ids) != 64:
            raise ValueError(f"split or prediction mismatch: {file}")
        scored = []
        for row in rows:
            procedure = row["result"]["procedure"]
            candidates = row["candidates"]
            if (row["checkpoint"] != CHECKPOINT or row["budget"] != 48
                or procedure.split(";", 1)[-1] != SHORTLIST or not 2 <= len(candidates) <= 48):
                raise ValueError(f"prediction configuration mismatch: {file}")
            if expected is not None and (
                row["detector_checkpoint"] != expected or f"sha256={expected}" not in procedure
                or row["device"] != "metal" or row["act"]
            ):
                raise ValueError(f"native prediction configuration mismatch: {file}")
            if expected is None:
                validate_ocr(row, "paddle", 48)
            target, appearance, role = answers[row["sample_id"]]
            item = score(row, target)
            item["appearance"] = appearance
            item["role"] = role
            item["iou50_recalled"] = any(c["source"] != "fallback_grid"
                                        and overlap(c["bbox"], target) >= 0.5 for c in candidates)
            scored.append(item)
        runs[arm] = scored
        result[arm] = {
            **summarize(scored), "prediction_sha256": digest(file.read_bytes()),
            "detector_checkpoint": expected,
            "rows": [{key: item[key] for key in (
                "sample_id", "appearance", "role", "covered", "iou50_recalled", "hit",
                "count", "generation_ms", "latency_ms", "hold",
            )} for item in scored],
            "by_appearance": {value: summarize([r for r in scored if r["appearance"] == value])
                              for value in sorted({r["appearance"] for r in scored})},
            "by_role": {value: summarize([r for r in scored if r["role"] == value])
                        for value in sorted({r["role"] for r in scored if r["role"]})},
            **({"verified_search_fields": summarize([
                r for r in scored if r["sample_id"] in SEARCH_FIELDS
            ])} if split == "val" else {}),
        }
    return {
        "decision_checkpoint": CHECKPOINT, "budget": 48, "split": split,
        "inputs_sha256": digest(path.read_bytes()), "results": result,
        "tuned_vs_initial": {field: paired(runs["initial"], runs["tuned"], field)
                             for field in ("covered", "iou50_recalled", "hit")},
    }


def changed_tensors(initial, tuned):
    def read_tensors(path):
        data = path.read_bytes()
        end = 8 + struct.unpack_from("<Q", data)[0]
        header = json.loads(data[8:end])
        return {
            key: (meta["shape"], meta["dtype"], data[end+start:end+stop])
            for key, meta in header.items() if key != "__metadata__"
            for start, stop in [meta["data_offsets"]]
        }

    a, b = read_tensors(initial), read_tensors(tuned)
    if a.keys() != b.keys() or any(a[key][:2] != b[key][:2] for key in a):
        raise ValueError("checkpoint tensor schema changed during training")
    result = sorted(key for key in a if a[key][2] != b[key][2])
    if not result:
        raise ValueError("fine-tuning did not change any tensor")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "inputs", "score"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == "fit":
        fit_dataset(args.work)
    elif args.command == "inputs":
        restore_images()
        verify()
        inputs, _ = uivision_data(args.work, prepare=True)
        input_path(args.work, UIVISION_SLUG).write_text("".join(json.dumps(i) + "\n" for i in inputs))
    else:
        train = json.loads((args.work / "train.json").read_bytes())
        fit = (args.work / "fit.json").read_bytes()
        initial = args.work / "initial.safetensors"
        tuned = args.work / "tuned.safetensors"
        for file, expected in [(initial, train["base_checkpoint"]), (tuned, train["checkpoint"])]:
            if digest(file.read_bytes()) != expected:
                raise ValueError(f"checkpoint digest differs from training run: {file}")
        if digest(fit) != train["dataset_sha256"]:
            raise ValueError("training data manifest changed")
        rows = json.loads(fit)["images"]
        summary = {
            "train": train,
            "fit": {
                "images": len(rows),
                "roles": Counter(box["role"] for row in rows for box in row["boxes"]),
                "changed_tensors": changed_tensors(initial, tuned),
            },
            "splits": [score_split(args.work, s) for s in ("val", "mobile", UIVISION_SLUG)],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
