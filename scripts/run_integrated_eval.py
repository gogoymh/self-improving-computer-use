#!/usr/bin/env python3
"""Experiment 3: screen-bbox-v1 + computer-use-2b-v1 on held-out WebClick screens.

The decision model is fixed to the public computer-use-2b-v1 (artifacts/v1); only the detector
changes (previous anchor detector vs the released YOLOX-S screen-bbox-v1). Same screens, same
instructions, same blind_locate procedure, same gate book.

  lock    pin the evaluation split, both detector files, the 2B fingerprint, the binary and the
          leakage audit (ID, content hash, near duplicate) against every training and selection set
  run     run both detectors through blind_locate (pixels and instruction only) and seal the
          predictions (reports/integrated-v1/predictions.jsonl + seal.json) before any label is read
  score   join the sealed predictions with the labels and write reports/integrated-v1/report.json
  render  write reports/integrated-v1/card.md, reports/integrated-v1/README.md and the README.md block

Experiments 1 and 2 are quoted from their own sealed reports, never recomputed from this run.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path("reports/integrated-v1")
CACHE = Path("data/cache/integrated-v1")
WORK = Path("target/wcd87")
TRUTH = Path("reports/wcd87/test.jsonl")
WCD87_LOCK = Path("reports/wcd87/lock.json")
WCD87_AUDIT = Path("reports/wcd87/audit.json")
V1 = Path("artifacts/v1")
BBOX_MANIFEST = Path("reports/yolox-release/MODEL_MANIFEST.json")
BBOX_BENCHMARK = Path("reports/yolox-release/benchmark.json")
LORA_REPORT = Path("reports/lora-v1-report.json")
SPLIT_V2 = Path("reports/split-manifest-v2.json")
GATE_BOOK = Path("recipes/gate-calibration.json")
DETECTORS = {
    # Run order is fixed: the previous detector first, ours last.
    "previous_anchor": Path("data/cache/wcd90-sources/runs/C-87/10000/model.safetensors"),
    "ours": Path("data/cache/screen-bbox-v1-release/model.safetensors"),
}
# Every set of screens a compared model was trained on or selected with.
IDENTITY_SETS = {
    "detector_training": Path("reports/wcd90/train-identities.jsonl"),
    "detector_selection": Path("reports/wcd90/dev-identities.jsonl"),
    "detector_extension": Path("reports/wcd95/extension-truth.jsonl"),
    "detector_holdout": Path("reports/wcd95/holdout-truth.jsonl"),
}
FINGERPRINT_FILES = ("config.json", "decision_config.json", "model.safetensors",
                     "pointer.safetensors", "readout.safetensors", "tokenizer.json")
BUCKETS = ("agentbrowse", "calendars", "humanbrowse")
SEED = 87
RESAMPLES = 4000


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def encode(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def log(message):
    print(f"[integrated-v1] {message}", file=sys.stderr, flush=True)


def v1_fingerprint(directory):
    files = {n: digest(directory / n) for n in FINGERPRINT_FILES if (directory / n).is_file()}
    identity = "".join(f"{sha}  {name}\n" for name, sha in files.items())
    return {"files": files, "fingerprint": hashlib.sha256(identity.encode()).hexdigest()}


def near(a_aspect, a_dhash, b_aspect, b_dhash):
    """The WCD-87 near-duplicate rule: 9x8 dHash Hamming distance <= 6 at a similar aspect ratio."""
    ratio = a_aspect / b_aspect
    return 0.9 <= ratio <= 1 / 0.9 and bin(int(a_dhash, 16) ^ int(b_dhash, 16)).count("1") <= 6


def leakage(test):
    """Overlap of the evaluation screens with every training and selection set (all counts must be 0)."""
    audit = {}
    for name, path in IDENTITY_SETS.items():
        ref = rows(path)
        ids = {r["id"] for r in ref} | {r.get("source_id") for r in ref if r.get("source_id")}
        rgb = {r["rgb_sha256"] for r in ref}
        src = {r["source_sha256"] for r in ref if r.get("source_sha256")}
        audit[name] = {
            "file": str(path),
            "file_sha256": digest(path),
            "screens": len(ref),
            "id_overlap": sum(t["id"] in ids for t in test),
            "rgb_sha256_overlap": sum(t["rgb_sha256"] in rgb for t in test),
            "source_sha256_overlap": sum(t["source_sha256"] in src for t in test),
            "near_overlap": sum(any(near(t["aspect"], t["dhash"], r["aspect"], r["dhash"]) for r in ref)
                                for t in test),
        }
    split = load(SPLIT_V2)
    decision = split["tuning"] + [dict(r, role="confirm") for r in split["confirm"]]
    files = {r["image_sha256"] for r in decision}
    sample_ids = {r["sample_id"] for r in decision}
    audit["decision_fit_select_gate_confirm"] = {
        "file": str(SPLIT_V2),
        "file_sha256": digest(SPLIT_V2),
        "screens": len(decision),
        "id_overlap": sum(t["id"] in sample_ids for t in test),
        "rgb_sha256_overlap": sum(t["rgb_sha256"] in files for t in test),
        "source_sha256_overlap": sum(t["source_sha256"] in files for t in test),
        # Pixel-level near duplicates against the 4,588 historical decision screens were removed when
        # the WebClick split was frozen; the audit is pinned here, not recomputed.
        "near_overlap_audit": {"file": str(WCD87_AUDIT), "file_sha256": digest(WCD87_AUDIT),
                               "removed_before_split": load(WCD87_AUDIT)["webclick"]["historic_near"]},
    }
    return audit


def lock():
    test = rows(TRUTH)
    plan = load(WCD87_LOCK)
    blind = rows(WORK / "test-blind.jsonl")
    assert [b["id"] for b in blind] == [t["id"] for t in test]
    for b in blind:
        assert set(b) == {"id", "image", "instruction"}
        assert digest(b["image"]) == plan["pixels"][b["id"]], b["id"]
    assert len(test) == 96 and len({t["rgb_sha256"] for t in test}) == 96
    v1 = v1_fingerprint(V1)
    manifest = load(V1 / "MODEL_MANIFEST.json")
    for name, sha in v1["files"].items():
        if name in manifest["files_sha256"]:
            assert manifest["files_sha256"][name] == sha, name
    bbox = load(BBOX_MANIFEST)["files_sha256"]["model.safetensors"]
    detectors = {name: {"file": str(path), "sha256": digest(path)} for name, path in DETECTORS.items()}
    assert detectors["ours"]["sha256"] == bbox
    assert detectors["previous_anchor"]["sha256"] == load(BBOX_BENCHMARK)["baseline"]["weights_sha256"]
    dataset = load(Path("data/cache/wcd95/D.json"))
    training = rows(IDENTITY_SETS["detector_training"])
    by_rgb = {r["rgb_sha256"]: r["source_sha256"] for r in training}
    for image in dataset["images"]:
        assert by_rgb.get(Path(image["image"]).stem) == image["sha256"], image["image"]
    binary = CACHE / "bin/blind_locate"
    binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("target/release/examples/blind_locate", binary)
    binary.chmod(0o755)
    audit = leakage(test)
    for name, entry in audit.items():
        for key in ("id_overlap", "rgb_sha256_overlap", "source_sha256_overlap", "near_overlap"):
            assert entry.get(key, 0) == 0, (name, key, entry.get(key))
    record = {
        "schema": "sicu-integrated-eval-lock/1",
        "experiment": "screen-bbox-v1 + computer-use-2b-v1 (experiment 3)",
        "evaluation": {
            "source": "Hcompany/WebClick@9482a7d5aaa8f4cd5d28d9ed0c8e0c48d20b1e4a, frozen 96-screen test split",
            "truth": str(TRUTH), "truth_sha256": digest(TRUTH), "screens": len(test),
            "buckets": {b: sum(t["bucket"] == b for t in test) for b in BUCKETS},
            "blind_inputs_sha256": digest(WORK / "test-blind.jsonl"),
            "png_sha256": {t["id"]: plan["pixels"][t["id"]] for t in test},
        },
        "decision": {"repo_id": "preconquer/computer-use-2b-v1", "package": str(V1),
                     **v1},
        "detectors": {
            "previous_anchor": dict(detectors["previous_anchor"],
                                    description="previous screen-bbox-v1 anchor detector (experiment 1 baseline)"),
            "ours": dict(detectors["ours"], repo_id="preconquer/screen-bbox-v1",
                         manifest=str(BBOX_MANIFEST)),
        },
        "procedure": {
            "binary": str(binary), "binary_sha256": digest(binary),
            "source": "crates/sicu-cli/examples/blind_locate.rs",
            "source_sha256": digest("crates/sicu-cli/examples/blind_locate.rs"),
            "gate_book": str(GATE_BOOK), "gate_book_sha256": digest(GATE_BOOK),
            "inputs": "anonymous screen ID, PNG pixels and instruction only",
            "detector_device": "cpu", "detector_dtype": "F32", "decision_device": "metal", "decision_dtype": "BF16",
            "budget": 48, "verification": "Shortlist (up to 8 crop verifications)", "threads": 4,
            "policy": "native detector paths are diagnostic in cu_locate (act=false); the confidence gate verdict is recorded separately",
            "os_execution": "not run",
            "order": list(DETECTORS),
        },
        "leakage": audit,
        "statistics": {"bootstrap": f"{RESAMPLES} screen resamples, seed {SEED}, percentile 95% interval",
                       "paired_test": "exact two-sided McNemar on discordant screens"},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lock.json").write_text(encode(record))
    log(f"lock written: {len(test)} screens, leakage all zero, v1 {v1['fingerprint'][:12]}")


def hardware():
    def sysctl(key):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"chip": sysctl("machdep.cpu.brand_string"), "memory_bytes": int(sysctl("hw.memsize") or 0),
            "os": f"macOS {platform.mac_ver()[0]}", "machine": platform.machine()}


def run():
    record = load(OUT / "lock.json")
    assert digest(record["procedure"]["binary"]) == record["procedure"]["binary_sha256"]
    assert digest(WORK / "test-blind.jsonl") == record["evaluation"]["blind_inputs_sha256"]
    raw = CACHE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for arm in record["procedure"]["order"]:
        detector = record["detectors"][arm]
        assert digest(detector["file"]) == detector["sha256"]
        out = raw / f"{arm}.jsonl"
        if out.exists() and len(rows(out)) == record["evaluation"]["screens"]:
            log(f"{arm}: already complete, kept")
            continue
        log(f"{arm}: running {record['evaluation']['screens']} screens")
        started = time.time()
        with out.open("w") as handle:
            subprocess.run(
                [record["procedure"]["binary"], "--inputs", str(WORK / "test-blind.jsonl"),
                 "--model", str(V1), "--source", "bbox", "--detector", detector["file"]],
                check=True, stdout=handle,
            )
        log(f"{arm}: done in {time.time() - started:.0f} s")
    sealed = []
    for arm in record["procedure"]["order"]:
        for row in rows(raw / f"{arm}.jsonl"):
            row = {"arm": arm, "screen_png_sha256": record["evaluation"]["png_sha256"][row["id"]], **row}
            sealed.append(row)
    body = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in sealed)
    (OUT / "predictions.jsonl").write_text(body)
    seal = {
        "predictions": str(OUT / "predictions.jsonl"),
        "predictions_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "rows": len(sealed),
        "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "labels_read": False,
        "hardware": hardware(),
    }
    (OUT / "seal.json").write_text(encode(seal))
    log(f"sealed {len(sealed)} rows, sha256 {seal['predictions_sha256'][:12]}")


# ---- scoring (mirrored independently in scripts/check_integrated_eval.py) ----

def click_in(box, point):
    x, y = point[0] / 1000, point[1] / 1000
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def measure(truth, row):
    box = truth["bbox"]
    prediction = row.get("prediction")
    candidates = row.get("candidates") or []
    proposals = [c for c in candidates if c["source"] != "fallback_grid"]
    hit = bool(prediction and click_in(box, prediction["point"]))
    reachable = any(click_in(box, c["point"]) for c in candidates)
    allowed = prediction is not None and row.get("gate_reason") is None
    m = {
        "hit": int(hit), "reachable": int(reachable), "error": int(prediction is None),
        "detection_miss": int(prediction is not None and not reachable),
        "wrong_choice": int(reachable and not hit),
        "gate_allowed": int(allowed), "gate_allowed_wrong": int(allowed and not hit),
        "gate_abstained": int(prediction is not None and not allowed),
        "gate_abstained_correct": int(prediction is not None and not allowed and hit),
        "policy_act": int(bool(row["act"])),
        "elapsed_ms": row["elapsed_ms"],
        "model_passes": prediction["forward_passes"] if prediction else 0,
        "proposals": len(proposals),
    }
    for k in (8, 16, 32, 48):
        m[f"center@{k}"] = int(any(click_in(box, c["point"]) for c in proposals[:k]))
        best = max((iou(box, [c["bbox"][key] for key in ("x1", "y1", "x2", "y2")]) for c in proposals[:k]),
                   default=0.0)
        m[f"iou50@{k}"] = int(best >= 0.5)
        if k == 48:
            m["best_iou@48"] = best
    return m


def interval(values):
    rng = random.Random(SEED)
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return [round(samples[int(0.025 * RESAMPLES)], 6), round(samples[int(0.975 * RESAMPLES) - 1], 6)]


def quantile(values, q):
    ordered = sorted(values)
    return round(ordered[math.ceil(q * len(ordered)) - 1], 3)


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return float(f"{min(1.0, 2 * tail):.4g}")


COUNTS = ("hit", "reachable", "error", "detection_miss", "wrong_choice", "gate_allowed",
          "gate_allowed_wrong", "gate_abstained", "gate_abstained_correct", "policy_act")


def summarize(metrics):
    n = len(metrics)
    total = {k: sum(m[k] for m in metrics) for k in COUNTS}
    times = [m["elapsed_ms"] for m in metrics]
    return {
        "screens": n, **total,
        "hit_rate": round(total["hit"] / n, 6),
        "hit_ci95": interval([m["hit"] for m in metrics]),
        "correct_when_reachable": round(total["hit"] / total["reachable"], 6) if total["reachable"] else None,
        "gate_allowed_rate": round(total["gate_allowed"] / n, 6),
        "misclick_rate": round(total["gate_allowed_wrong"] / n, 6),
        "os_execution": "not run",
        "latency_mean_ms": round(sum(times) / n, 3),
        "latency_p50_ms": quantile(times, 0.5),
        "latency_p95_ms": quantile(times, 0.95),
        "mean_model_passes": round(sum(m["model_passes"] for m in metrics) / n, 6),
        "mean_proposals": round(sum(m["proposals"] for m in metrics) / n, 6),
        "proposals": {
            **{f"center@{k}": sum(m[f"center@{k}"] for m in metrics) for k in (8, 16, 32, 48)},
            **{f"iou50@{k}": sum(m[f"iou50@{k}"] for m in metrics) for k in (8, 16, 32, 48)},
            "mean_best_iou@48": round(sum(m["best_iou@48"] for m in metrics) / n, 6),
        },
    }


def paired(ours, previous):
    out = {}
    for field in ("hit", "reachable", "gate_allowed", "gate_allowed_wrong"):
        diff = [a[field] - b[field] for a, b in zip(ours, previous)]
        wins, losses = diff.count(1), diff.count(-1)
        out[field] = {"difference": round(sum(diff) / len(diff), 6), "ci95": interval(diff),
                      "wins": wins, "losses": losses, "mcnemar_p": mcnemar(wins, losses)}
    return out


def experiment1():
    bench = load(BBOX_BENCHMARK)
    keys = ("n", "recall8", "recall16", "recall32", "recall48", "mean_best_iou", "float_center_hit",
            "rounded_pixel_hit", "p50_ms", "p95_ms", "peak_rss_bytes")
    pick = lambda s: {k: s[k] for k in keys} | {"types": s["types"]}
    return {
        "source": str(BBOX_BENCHMARK), "source_sha256": digest(BBOX_BENCHMARK),
        "inputs": "screenshot pixels only; no decision model",
        "ours": {"weights_sha256": bench["model"]["weights_sha256"],
                 **{c: pick(bench["cohorts"][c]) for c in ("development", "extension", "holdout")}},
        "previous_anchor": {"weights_sha256": bench["baseline"]["weights_sha256"],
                            **{c: pick(bench["baseline"]["scores"][c]) for c in ("development", "extension", "holdout")}},
    }


PROCEDURES = (("one_pass", "single"), ("shortlist", "short"), ("every_candidate", "full"))


def experiment2():
    report = load(LORA_REPORT)
    out = {"source": str(LORA_REPORT), "source_sha256": digest(LORA_REPORT),
           "assumption": "perfect candidates: verified ground-truth candidate boxes, fixed order, answer hidden",
           "split": "confirm (1,050 samples, 150 per benchmark)", "procedures": {}}
    for name, key in PROCEDURES:
        arm = report["arms"][f"lora_{key}"]
        out["procedures"][name] = {
            "macro_overall_pct": arm["macro_overall_pct"], "wilson_low_pct": arm["wilson_low_pct"],
            "wilson_high_pct": arm["wilson_high_pct"], "samples": arm["sample_count"],
            "benchmarks": {b: v["accuracy_pct"] for b, v in sorted(arm["benchmarks"].items())},
        }
    return out


def score_predictions(predictions, truth, record):
    order = record["procedure"]["order"]
    ids = [t["id"] for t in truth]
    by_arm = {arm: [r for r in predictions if r["arm"] == arm] for arm in order}
    metrics = {}
    for arm, records in by_arm.items():
        assert [r["id"] for r in records] == ids, arm
        for r in records:
            assert r["checkpoint"] == record["decision"]["fingerprint"]
            assert r["detector"] == record["detectors"][arm]["sha256"]
            assert r["screen_png_sha256"] == record["evaluation"]["png_sha256"][r["id"]]
            assert "metal" in r["device"].lower()
            if r.get("prediction"):
                assert len(r["candidates"]) == r["prediction"]["proposals"] <= 48
                assert r["candidates"][r["prediction"]["selected"]]["point"] == r["prediction"]["point"]
        metrics[arm] = [measure(t, r) for t, r in zip(truth, records)]
    out = {}
    for cohort in ("all",) + BUCKETS:
        idx = [i for i, t in enumerate(truth) if cohort in ("all", t["bucket"])]
        out[cohort] = {
            "detectors": {arm: summarize([metrics[arm][i] for i in idx]) for arm in order},
            "paired_ours_minus_previous": paired([metrics["ours"][i] for i in idx],
                                                 [metrics["previous_anchor"][i] for i in idx]),
        }
    return out


def score():
    record = load(OUT / "lock.json")
    seal = load(OUT / "seal.json")
    body = (OUT / "predictions.jsonl").read_bytes()
    assert hashlib.sha256(body).hexdigest() == seal["predictions_sha256"]
    predictions = rows(OUT / "predictions.jsonl")
    truth = rows(TRUTH)
    assert digest(TRUTH) == record["evaluation"]["truth_sha256"]
    report = {
        "schema": "sicu-integrated-eval-report/1",
        "principle": "Each model is judged only by its own experiment. The combined score is not used to "
                     "judge either model or to select a model.",
        "lock_sha256": digest(OUT / "lock.json"),
        "predictions_sha256": seal["predictions_sha256"],
        "hardware": seal["hardware"],
        "checkpoints": {
            "preconquer/screen-bbox-v1": record["detectors"]["ours"]["sha256"],
            "previous_anchor": record["detectors"]["previous_anchor"]["sha256"],
            "preconquer/computer-use-2b-v1": record["decision"]["fingerprint"],
        },
        "experiment1_screen_bbox_alone": experiment1(),
        "experiment2_decision_alone": experiment2(),
        "experiment3_integrated": {
            "screens": record["evaluation"]["screens"],
            "procedure": record["procedure"],
            "leakage": {k: {f: v for f, v in e.items() if f.endswith("overlap")} for k, e in record["leakage"].items()},
            "cohorts": score_predictions(predictions, truth, record),
        },
    }
    (OUT / "report.json").write_text(encode(report))
    log("report written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["lock", "run", "score", "render"])
    stage = parser.parse_args().stage
    os.chdir(ROOT)
    if stage == "render":
        sys.path.insert(0, str(ROOT / "scripts"))
        from render_integrated_eval import render
        render()
    else:
        globals()[stage]()
