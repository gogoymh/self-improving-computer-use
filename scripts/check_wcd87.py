#!/usr/bin/env python3
"""Verify the frozen protocol and independently rescore saved predictions."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path("reports/wcd87")
ARMS = ("initial", "tile", "screen", "base", "tuned")
BBOX = Path("artifacts/screen-bbox-v1")
V1 = Path("artifacts/v1")
FINGERPRINT_FILES = ("config.json", "decision_config.json", "model.safetensors",
                     "pointer.safetensors", "readout.safetensors", "tokenizer.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fingerprint(directory):
    files = {name: digest(directory / name) for name in FINGERPRINT_FILES
             if (directory / name).is_file()}
    identity = "".join(f"{sha}  {name}\n" for name, sha in files.items())
    return {"files": files, "fingerprint": hashlib.sha256(identity.encode()).hexdigest()}


def validate_plan():
    plan = read(ROOT / "lock.json")
    for path, sha in plan["inputs"].items():
        assert digest(Path(path)) == sha, path
    audit = read(ROOT / "audit.json")
    assert not audit["historical_manifest_missing"], audit["historical_manifest_missing"]
    assert audit["webclick"]["source"] == 1639
    joined = rows(ROOT / "dev.jsonl") + rows(ROOT / "test.jsonl")
    assert len(joined) == 120
    for field in ("rgb_sha256", "id", "source_row"):
        assert len({row[field] for row in joined}) == len(joined)
    for i, left in enumerate(joined):
        for right in joined[:i]:
            ratio = left["aspect"] / right["aspect"]
            distance = bin(int(left["dhash"], 16) ^ int(right["dhash"], 16)).count("1")
            assert not (0.9 <= ratio <= 1 / 0.9 and distance <= 6)
    lora = read(Path("reports/lora-v1-report.json"))
    assert lora["training"]["epochs"][0]["steps"] == 365
    for name, sha in lora["checkpoint_hashes"].items():
        assert plan["v1"]["files"][name] == sha
    trained = read(BBOX / "BENCHMARK.json")["train"]
    assert trained["train"]["updates"] == 936
    assert plan["detectors"] == {"initial": trained["base_checkpoint"], "tuned": trained["checkpoint"]}
    assert digest(BBOX / "model.safetensors") == trained["checkpoint"]
    return plan


def validate_blind(split, work, base):
    plan = validate_plan()
    assert fingerprint(base) == plan["base"]
    assert fingerprint(V1) == plan["v1"]
    assert digest(work / "initial.safetensors") == plan["detectors"]["initial"]
    blind = rows(work / f"{split}-blind.jsonl")
    public = rows(ROOT / f"{split}.jsonl")
    assert blind == [
        {"id": row["id"], "image": str(work / split / f"{row['id']}.png"),
         "instruction": row["instruction"]} for row in public
    ]
    # Use the canonical PNG file digests recorded at the freeze.
    for row in blind:
        assert digest(Path(row["image"])) == plan["pixels"][row["id"]]


def contains(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def iou(a, b):
    overlap = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
               * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def click_in(box, point):
    return contains(box, [v / 1000 for v in point])


def measurements(truth, row):
    box = truth["bbox"]
    proposals = [p for p in row.get("candidates", []) if p["source"] != "fallback_grid"]
    prediction = row.get("prediction")
    failure = prediction is None
    available = any(click_in(box, p["point"]) for p in row.get("candidates", []))
    hit = bool(prediction and click_in(box, prediction["point"]))
    act = row["act"]
    assert not (act and failure)
    elapsed = row["elapsed_ms"]
    assert math.isfinite(elapsed) and elapsed >= 0
    result = {
        "hit": int(hit), "available": int(available), "allowed": int(act),
        "wrong_allowed": int(act and not hit), "hold": int(not act and not failure),
        "failure": int(failure), "generated": len(proposals),
        "model_passes": 0 if failure else prediction["forward_passes"],
        "elapsed_ms": elapsed,
    }
    for k in (8, 16, 32, 48):
        result[f"center@{k}"] = int(any(click_in(box, p["point"]) for p in proposals[:k]))
        best = max((iou(box, [p["bbox"][key] for key in ("x1", "y1", "x2", "y2")])
                    for p in proposals[:k]), default=0.0)
        result[f"iou50@{k}"] = int(best >= 0.5)
        result[f"best_iou@{k}"] = best
    return result


def interval(values):
    # One row per distinct screen. Resample jointly for paired differences.
    rng = random.Random(87)
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(4000))
    return [round(samples[i], 6) for i in (100, 3899)]


def summarize(metrics):
    n = len(metrics)
    sums = {k: sum(row[k] for row in metrics) for k in metrics[0]}
    return {
        "n": n, **{k: v for k, v in sums.items()
                    if k not in ("elapsed_ms", "model_passes", "generated") and not k.startswith("best_iou")},
        "hit_rate": round(sums["hit"] / n, 6),
        "conditional_hit_rate": round(sums["hit"] / sums["available"], 6) if sums["available"] else None,
        "hit_ci95": interval([row["hit"] for row in metrics]),
        "center48_ci95": interval([row["center@48"] for row in metrics]),
        "iou50_48_ci95": interval([row["iou50@48"] for row in metrics]),
        "latency_p95_ms": round(sorted(row["elapsed_ms"] for row in metrics)[math.ceil(.95 * n) - 1], 3),
        **{f"mean_{k}": round(v / n, 6) for k, v in sums.items()
           if k in ("elapsed_ms", "model_passes", "generated") or k.startswith("best_iou")},
    }


def score(predictions):
    plan = validate_plan()
    truth = rows(ROOT / "test.jsonl")
    ids = [row["id"] for row in truth]
    metrics = {}
    for arm in ARMS:
        records = predictions[arm]
        assert [row["id"] for row in records] == ids
        expected = plan["base" if arm == "base" else "v1"]["fingerprint"]
        detector = plan["detectors"][arm if arm != "base" else "tuned"] if arm in ("initial", "tuned", "base") else None
        for row in records:
            assert row["checkpoint"] == expected and row["detector"] == detector
            assert "metal" in row["device"].lower()
            assert arm == "tile" or not row["act"]
            if "prediction" in row:
                pred = row["prediction"]
                assert len(row["candidates"]) == pred["proposals"] <= 48
                assert row["candidates"][pred["selected"]]["point"] == pred["point"]
                assert pred["forward_passes"] <= (12 if arm == "tile" else 9)
        metrics[arm] = [measurements(t, p) for t, p in zip(truth, records)]
    for base, tuned in zip(predictions["base"], predictions["tuned"]):
        assert "candidates" in base and "candidates" in tuned
        frozen = lambda row: [{k: v for k, v in p.items() if k != "probability"}
                              for p in row["candidates"]]
        assert frozen(base) == frozen(tuned), base["id"]
    out = {}
    for bucket in ("all", "agentbrowse", "calendars", "humanbrowse"):
        idx = [i for i, row in enumerate(truth) if bucket in ("all", row["bucket"])]
        out[bucket] = {"arms": {arm: summarize([m[i] for i in idx]) for arm, m in metrics.items()}}
        pairs = {}
        for other in ("initial", "tile", "screen", "base"):
            fields = ("hit",) if other == "base" else ("hit", "center@48", "iou50@48")
            for field in fields:
                values = [metrics["tuned"][i][field] - metrics[other][i][field] for i in idx]
                pairs[f"tuned-{other}/{field}"] = {
                    "difference": round(sum(values) / len(values), 6), "ci95": interval(values),
                    "wins": values.count(1), "losses": values.count(-1),
                }
        out[bucket]["paired"] = pairs
    return out


def main():
    mode = sys.argv[1]
    if mode == "plan":
        validate_plan()
    elif mode.startswith("run-"):
        validate_blind(mode[4:], Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "seal":
        directory = Path(sys.argv[2])
        predictions = {arm: rows(directory / f"{arm}.jsonl") for arm in ARMS}
        result = score(predictions)
        (ROOT / "predictions.json.gz").write_bytes(gzip.compress(
            (json.dumps(predictions, sort_keys=True, separators=(",", ":")) + "\n").encode(), mtime=0
        ))
        (ROOT / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif mode == "results":
        predictions = json.loads(gzip.decompress((ROOT / "predictions.json.gz").read_bytes()))
        assert score(predictions) == read(ROOT / "results.json")
    elif mode == "docs":
        from render_wcd87 import verify_docs
        verify_docs()
    elif mode == "hub":
        from publish_wcd87 import verify_hub
        verify_hub()
    else:
        raise ValueError(mode)
    print(f"WCD-87 {mode}: passed")


if __name__ == "__main__":
    main()
