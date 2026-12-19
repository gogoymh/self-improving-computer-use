"""Read-only verification of the pre-inference lock and sealed prediction files."""

import hashlib
import json
import math
import re
from pathlib import Path

from wcd90_paths import recorded_path

from bbox_paired import compare


ARMS = ("selected_detector", "tile", "initial", "tuned", "screen")
ROOT = Path(__file__).resolve().parents[1] / "reports" / "wcd90"


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch for {path}")
    return data


def indexed(data):
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in rows or not re.fullmatch(r"[0-9a-f]{20,64}", key):
            raise ValueError("duplicate or invalid anonymous ID")
        rows[key] = row
    if not rows:
        raise ValueError("empty rows file")
    return rows


def blind_input(row):
    if set(row) != {"id", "instruction", "png_sha256"}:
        raise ValueError("unexpected inference input fields")
    if not isinstance(row["instruction"], str) or not row["instruction"].strip():
        raise ValueError("missing instruction")
    if not re.fullmatch(r"[0-9a-f]{64}", row["png_sha256"]):
        raise ValueError("invalid PNG digest")


def verify_inference_inputs(root):
    from freeze_bbox_data import power_for
    from run_bbox_blind import png_size, sha

    lock = json.loads((root / "test-lock.json").read_bytes())
    data = json.loads((root / "data-lock.json").read_bytes())
    cache = recorded_path(data["archive"])
    checked_bytes(root / "plan.json", lock["plan_sha256"])
    training = json.loads(checked_bytes(root / "training.json", lock["training_sha256"]))
    if training["winner"] != lock["winner"]:
        raise ValueError("test model differs from development selection")
    run = next(r for r in training["runs"] if [r["condition"], r["seed"]] == training["winner"])
    state = run["segments"][-1]
    checkpoint = json.loads(checked_bytes(cache / state["path"] / "state.json", state["state_sha256"]))
    if checkpoint["weights"] != lock["arms"]["selected_detector"]["sha256"]:
        raise ValueError("test did not use the selected final checkpoint")
    from wcd90_paths import verify_frozen_script

    for name, digest in {**lock["scorer_hashes"], **lock["extraction_sha256"]}.items():
        verify_frozen_script(root.parents[1] / "scripts" / name, digest, lock["git_head"])
    reserve = indexed(checked_bytes(cache / "test-pool-private.jsonl", data["reserve_sha256"]))
    power = power_for(cache, root, root / run["development_path"])
    if lock["power"] != power or lock["powered"] != power["powered"]:
        raise ValueError("test size or power differs from development disagreements")
    private = indexed(checked_bytes(cache / "test-inputs.jsonl", lock["private_inputs_sha256"]))
    public = indexed(checked_bytes(root / "inputs.jsonl", lock["inputs_sha256"]))
    truth = indexed(checked_bytes(root / "truth.jsonl", lock["truth_sha256"]))
    if list(private) != list(reserve)[:power["frozen_screens"]] or not private.keys() == public.keys() == truth.keys():
        raise ValueError("test ID set differs from the fixed reserve prefix")
    for key, row in private.items():
        blind_input(row)
        source = reserve[key]
        instruction = hashlib.sha256(row["instruction"].encode()).hexdigest()
        if row["instruction"] != source["instruction"] or row["png_sha256"] != source["png_sha256"]:
            raise ValueError("private inference input differs from frozen source")
        if public[key] != dict(id=key, png_sha256=row["png_sha256"], instruction_sha256=instruction):
            raise ValueError("public inference identity differs from the private input")
        width, height = png_size(checked_bytes(cache / "evaluation-pool" / (key + ".png"), row["png_sha256"]))
        target = dict(id=key, width=width, height=height, cluster=source["cluster"], role=source["role"],
                      bbox_px=[v * n for v, n in zip(source["bbox"], (width, height, width, height))])
        if truth[key] != target or (source["width"], source["height"]) != (width, height):
            raise ValueError("scoring target differs from the frozen source or image")
    seal = json.loads((root / "prediction-hashes.json").read_bytes())
    closure = cache / "runs" / "closed-rows" / sha(root / "test-lock.json")
    for arm in ARMS:
        h = hashlib.sha256()
        for key in public:
            h.update((closure / arm / (key + ".json")).read_bytes())
        if h.hexdigest() != seal[arm]:
            raise ValueError("sealed arm differs from individually closed inference rows")


def read_closed(root):
    lock = json.loads((root / "test-lock.json").read_bytes())
    from run_bbox_blind import sha

    for path, expected in [
        (recorded_path(lock["binary"]), lock["binary_sha256"]),
        *((recorded_path(lock["selector_dir"]) / n, v) for n, v in lock["selector_files"].items()),
        *(
            (recorded_path(arm["checkpoint"]), arm["sha256"])
            for arm in lock["arms"].values()
            if arm["source"] == "bbox"
        ),
    ]:
        if sha(path) != expected:
            raise ValueError("frozen inference executable or model changed")
    sealed = json.loads((root / "prediction-hashes.json").read_bytes())
    inputs = indexed(checked_bytes(root / "inputs.jsonl", lock["inputs_sha256"]))
    for row in inputs.values():
        if set(row) != {"id", "instruction_sha256", "png_sha256"} or not all(
            re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("instruction_sha256", "png_sha256")
        ):
            raise ValueError("invalid public input identity")
    if set(sealed) != set(ARMS):
        raise ValueError("missing or extra prediction arm")
    predictions = {}
    for arm in ARMS:
        records = indexed(checked_bytes(root / f"{arm}.jsonl", sealed[arm]))
        if records.keys() != inputs.keys():
            raise ValueError(f"{arm} coverage differs from frozen input")
        method = lock["arms"][arm]
        for key, row in records.items():
            if row["checkpoint"] != lock["selector_fingerprint"] or row["detector"] != method.get(
                "sha256"
            ):
                raise ValueError("prediction checkpoint differs from lock")
            if type(row["act"]) is not bool or (arm != "tile" and row["act"]):
                raise ValueError("invalid action gate")
            if not math.isfinite(row["elapsed_ms"]) or row["elapsed_ms"] < 0 or row["rss_bytes"] <= 0:
                raise ValueError("invalid cost record")
            if (
                not isinstance(row["model_calls"], int)
                or row["model_calls"] < 0
                or row["ocr_calls"] not in ((0, 1) if arm == "screen" else (0,))
            ):
                raise ValueError("invalid model or OCR calls")
            if len(row["candidates"]) > lock["candidate_limit"]:
                raise ValueError("candidate budget exceeded")
            if row.get("error") is None:
                pred = row["prediction"]
                if not 0 <= pred["selected"] < len(row["candidates"]) or pred["proposals"] != len(
                    row["candidates"]
                ):
                    raise ValueError(f"invalid selected candidate for {key}")
                if pred["forward_passes"] > 1 + lock["shortlist_limit"] + (3 if arm == "tile" else 0):
                    raise ValueError("model call limit exceeded")
                if pred["point"] != row["candidates"][pred["selected"]]["point"]:
                    raise ValueError("selected candidate and final point differ")
            elif row["act"] or row["click_px"] is not None:
                raise ValueError("failed prediction contains click permission or point")
        predictions[arm] = records
    return lock, inputs, predictions


def paired_endpoint(root):
    lock, inputs, predictions = read_closed(root)
    truth = indexed(checked_bytes(root / "truth.jsonl", lock["truth_sha256"]))
    if truth.keys() != inputs.keys():
        raise ValueError("truth differs from frozen input IDs")
    groups = {key: row["cluster"] for key, row in truth.items()}
    hits = {}
    for arm, records in predictions.items():
        hits[arm] = {}
        for key, row in records.items():
            point = row["click_px"]
            x1, y1, x2, y2 = truth[key]["bbox_px"]
            hits[arm][key] = bool(
                row["candidates"]
                and not row["error"]
                and point is not None
                and x1 <= point[0] <= x2
                and y1 <= point[1] <= y2
            )
    if type(lock["powered"]) is not bool:
        raise ValueError("invalid power determination")
    return compare(groups, hits["selected_detector"], hits["tile"], lock["powered"])
