#!/usr/bin/env python3
"""Independently verify the integrated evaluation (experiment 3) and every page that reports it.

  report [--offline]
      - reports/integrated-v1/predictions.jsonl hashes to seal.json and report.json;
      - checkpoint fingerprints: preconquer/screen-bbox-v1 (reports/yolox-release manifest and
        benchmark), the previous anchor detector, and preconquer/computer-use-2b-v1 (fingerprint
        recomputed from the pinned file digests, which must match artifacts/v1/MODEL_MANIFEST.json and
        the local files when present); every sealed row carries them;
      - leakage: the evaluation screens share no ID, content hash or near-duplicate hash with any
        detector training/selection set or decision fit/select/gate/confirm set (recomputed);
      - click hit, gate, failure-stage, proposal and latency figures rescored from the sealed
        predictions equal report.json; experiments 1 and 2 equal their source reports;
      - card.md is rendered from report.json and appears byte for byte in README.md, the
        computer-use-2b-v1 card (artifacts/v1/README.md) and the screen-bbox-v1 card
        (reports/yolox-release/README.md); the main table rows are rebuilt here independently;
      - experiments 1, 2 and 3 are separate subsections in that order, only experiment 3 combines the
        models, and no page has internal names or "Free"; both cards state Apache 2.0;
      - with network (skipped with --offline): both Hugging Face cards equal the local cards.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/integrated-v1"
TRUTH = ROOT / "reports/wcd87/test.jsonl"
CARDS = {
    "preconquer/computer-use-2b-v1": ROOT / "artifacts/v1/README.md",
    "preconquer/screen-bbox-v1": ROOT / "reports/yolox-release/README.md",
}
FORBIDDEN = re.compile(r"\bFree\b|\bC-\d+\b|\bwcd\d+|\bwsp_|\bvlx_|\blora_|\bbase_(?:single|short|full)\b|"
                       r"\bprevious_anchor\b|\barm\b", re.I)
errors = []


def expect(condition, message):
    if not condition:
        errors.append(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- fingerprints

def check_fingerprints(lock, report, predictions):
    bbox_manifest = load(ROOT / "reports/yolox-release/MODEL_MANIFEST.json")
    bench = load(ROOT / "reports/yolox-release/benchmark.json")
    ours = lock["detectors"]["ours"]["sha256"]
    previous = lock["detectors"]["previous_anchor"]["sha256"]
    expect(ours == bbox_manifest["files_sha256"]["model.safetensors"] == bench["model"]["weights_sha256"],
           "screen-bbox-v1 weights differ from reports/yolox-release")
    expect(previous == bench["baseline"]["weights_sha256"], "previous anchor weights differ from the experiment 1 baseline")
    for name, path in (("ours", lock["detectors"]["ours"]["file"]),
                       ("previous_anchor", lock["detectors"]["previous_anchor"]["file"])):
        if (ROOT / path).is_file():
            expect(sha(ROOT / path) == lock["detectors"][name]["sha256"], f"{path} changed since the lock")
    files = lock["decision"]["files"]
    identity = "".join(f"{digest}  {name}\n" for name, digest in files.items())
    fingerprint = hashlib.sha256(identity.encode()).hexdigest()
    expect(fingerprint == lock["decision"]["fingerprint"], "computer-use-2b-v1 fingerprint does not follow from its files")
    manifest = load(ROOT / "artifacts/v1/MODEL_MANIFEST.json")["files_sha256"]
    for name, digest in files.items():
        if name in manifest:
            expect(manifest[name] == digest, f"artifacts/v1/MODEL_MANIFEST.json {name} differs from the lock")
        local = ROOT / "artifacts/v1" / name
        if local.is_file():
            expect(sha(local) == digest, f"artifacts/v1/{name} differs from the lock")
    lora = load(ROOT / "reports/lora-v1-report.json")["checkpoint_hashes"]
    expect(lora.get("model.safetensors") == files.get("model.safetensors"),
           "computer-use-2b-v1 weights differ from the published LoRA report")
    expect(report["checkpoints"] == {"preconquer/screen-bbox-v1": ours, "previous_anchor": previous,
                                     "preconquer/computer-use-2b-v1": fingerprint},
           "report.json checkpoints differ from the lock")
    for row in predictions:
        expect(row["checkpoint"] == fingerprint, f"{row['id']}: 2B fingerprint {row['checkpoint']}")
        expect(row["detector"] == lock["detectors"][row["arm"]]["sha256"], f"{row['id']}: detector {row['detector']}")
        expect(row["screen_png_sha256"] == lock["evaluation"]["png_sha256"][row["id"]], f"{row['id']}: screen hash")
        expect("image" not in row and "path" not in row, f"{row['id']}: prediction keeps a screen path")


# ---------------------------------------------------------------- leakage

def dhash_near(a, b):
    ratio = a["aspect"] / b["aspect"]
    return 0.9 <= ratio <= 1 / 0.9 and bin(int(a["dhash"], 16) ^ int(b["dhash"], 16)).count("1") <= 6


def check_leakage(lock, truth):
    sets = {
        "detector_training": "reports/wcd90/train-identities.jsonl",
        "detector_selection": "reports/wcd90/dev-identities.jsonl",
        "detector_extension": "reports/wcd95/extension-truth.jsonl",
        "detector_holdout": "reports/wcd95/holdout-truth.jsonl",
    }
    expect(set(lock["leakage"]) == set(sets) | {"decision_fit_select_gate_confirm"}, "leakage sets")
    for name, rel in sets.items():
        ref = jsonl(ROOT / rel)
        keys = {r["id"] for r in ref} | {r["source_id"] for r in ref if r.get("source_id")}
        hashes = {r["rgb_sha256"] for r in ref} | {r["source_sha256"] for r in ref if r.get("source_sha256")}
        ids = sum(t["id"] in keys for t in truth)
        content = sum(t["rgb_sha256"] in hashes or t["source_sha256"] in hashes for t in truth)
        nears = sum(any(dhash_near(t, r) for r in ref) for t in truth)
        expect(ids == content == nears == 0, f"{name}: {ids} ID, {content} hash, {nears} near overlaps")
        entry = lock["leakage"][name]
        expect(entry["screens"] == len(ref) and entry["file_sha256"] == sha(ROOT / rel), f"{name}: lock pins another file")
        expect(entry["id_overlap"] == entry["rgb_sha256_overlap"] == entry["source_sha256_overlap"] == entry["near_overlap"] == 0,
               f"{name}: lock reports overlap")
    split = load(ROOT / "reports/split-manifest-v2.json")
    decision = split["tuning"] + split["confirm"]
    files = {r["image_sha256"] for r in decision}
    ids = {r["sample_id"] for r in decision}
    overlap = sum(t["id"] in ids or t["rgb_sha256"] in files or t["source_sha256"] in files for t in truth)
    expect(overlap == 0, f"decision sets: {overlap} overlaps")
    audit = load(ROOT / "reports/wcd87/audit.json")
    expect(not audit["historical_manifest_missing"] and audit["historical_manifest_rows"] == len(decision),
           "the frozen near-duplicate audit does not cover every decision screen")


# ---------------------------------------------------------------- rescoring

def inside(box, point):
    x, y = point[0] / 1000, point[1] / 1000
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def overlap_ratio(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union


def per_screen(t, row):
    box, pred = t["bbox"], row.get("prediction")
    cands = row.get("candidates") or []
    boxes = [c for c in cands if c["source"] != "fallback_grid"]
    hit = pred is not None and inside(box, pred["point"])
    reach = any(inside(box, c["point"]) for c in cands)
    allowed = pred is not None and row.get("gate_reason") is None
    out = dict(hit=hit, reachable=reach, error=pred is None, detection_miss=pred is not None and not reach,
               wrong_choice=reach and not hit, gate_allowed=allowed, gate_allowed_wrong=allowed and not hit,
               gate_abstained=pred is not None and not allowed,
               gate_abstained_correct=pred is not None and not allowed and hit, policy_act=bool(row["act"]),
               ms=row["elapsed_ms"], passes=pred["forward_passes"] if pred else 0, n_boxes=len(boxes))
    for k in (8, 16, 32, 48):
        out[f"center@{k}"] = any(inside(box, c["point"]) for c in boxes[:k])
        ious = [overlap_ratio(box, [c["bbox"]["x1"], c["bbox"]["y1"], c["bbox"]["x2"], c["bbox"]["y2"]]) for c in boxes[:k]]
        out[f"iou50@{k}"] = max(ious, default=0.0) >= 0.5
        out[f"best@{k}"] = max(ious, default=0.0)
    return out


def boot(values):
    rng = random.Random(87)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
    return [round(means[100], 6), round(means[3899], 6)]


def exact_mcnemar(b, c):
    if b + c == 0:
        return 1.0
    k = min(b, c)
    return float(f"{min(1.0, 2 * sum(math.comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)):.4g}")


def nearest_rank(values, q):
    v = sorted(values)
    return round(v[math.ceil(q * len(v)) - 1], 3)


FIELDS = ("hit", "reachable", "error", "detection_miss", "wrong_choice", "gate_allowed", "gate_allowed_wrong",
          "gate_abstained", "gate_abstained_correct", "policy_act")


def summary(ms):
    n = len(ms)
    c = {f: sum(int(m[f]) for m in ms) for f in FIELDS}
    times = [m["ms"] for m in ms]
    return {
        "screens": n, **c, "hit_rate": round(c["hit"] / n, 6), "hit_ci95": boot([int(m["hit"]) for m in ms]),
        "correct_when_reachable": round(c["hit"] / c["reachable"], 6) if c["reachable"] else None,
        "gate_allowed_rate": round(c["gate_allowed"] / n, 6), "misclick_rate": round(c["gate_allowed_wrong"] / n, 6),
        "os_execution": "not run", "latency_mean_ms": round(sum(times) / n, 3),
        "latency_p50_ms": nearest_rank(times, 0.5), "latency_p95_ms": nearest_rank(times, 0.95),
        "mean_model_passes": round(sum(m["passes"] for m in ms) / n, 6),
        "mean_proposals": round(sum(m["n_boxes"] for m in ms) / n, 6),
        "proposals": {**{f"center@{k}": sum(int(m[f"center@{k}"]) for m in ms) for k in (8, 16, 32, 48)},
                      **{f"iou50@{k}": sum(int(m[f"iou50@{k}"]) for m in ms) for k in (8, 16, 32, 48)},
                      "mean_best_iou@48": round(sum(m["best@48"] for m in ms) / n, 6)},
    }


def rescore(lock, predictions, truth):
    order = lock["procedure"]["order"]
    expect(order == ["previous_anchor", "ours"], "detector order")
    ids = [t["id"] for t in truth]
    scored = {}
    for name in order:
        records = [r for r in predictions if r["arm"] == name]
        expect([r["id"] for r in records] == ids, f"{name}: sealed rows do not cover the split in order")
        for r in records:
            p = r.get("prediction")
            if p:
                expect(len(r["candidates"]) == p["proposals"] <= 48, f"{r['id']}: candidate count")
                expect(r["candidates"][p["selected"]]["point"] == p["point"], f"{r['id']}: chosen point")
            expect(not r["act"], f"{r['id']}: native detector path acted")
        scored[name] = [per_screen(t, r) for t, r in zip(truth, records)]
    cohorts = {}
    for cohort in ("all", "agentbrowse", "calendars", "humanbrowse"):
        idx = [i for i, t in enumerate(truth) if cohort in ("all", t["bucket"])]
        pairs = {}
        for field in ("hit", "reachable", "gate_allowed", "gate_allowed_wrong"):
            d = [int(scored["ours"][i][field]) - int(scored["previous_anchor"][i][field]) for i in idx]
            pairs[field] = {"difference": round(sum(d) / len(d), 6), "ci95": boot(d), "wins": d.count(1),
                            "losses": d.count(-1), "mcnemar_p": exact_mcnemar(d.count(1), d.count(-1))}
        cohorts[cohort] = {"detectors": {n: summary([scored[n][i] for i in idx]) for n in order},
                           "paired_ours_minus_previous": pairs}
    return cohorts


def check_sources(report):
    e1 = report["experiment1_screen_bbox_alone"]
    bench = load(ROOT / "reports/yolox-release/benchmark.json")
    expect(e1["source_sha256"] == sha(ROOT / "reports/yolox-release/benchmark.json"), "experiment 1 source changed")
    for split in ("development", "extension", "holdout"):
        for name, scores in (("ours", bench["cohorts"][split]), ("previous_anchor", bench["baseline"]["scores"][split])):
            for key, value in e1[name][split].items():
                expect(scores[key] == value, f"experiment 1 {name} {split} {key}")
    e2 = report["experiment2_decision_alone"]
    lora = load(ROOT / "reports/lora-v1-report.json")
    expect(e2["source_sha256"] == sha(ROOT / "reports/lora-v1-report.json"), "experiment 2 source changed")
    for name, key in (("one_pass", "single"), ("shortlist", "short"), ("every_candidate", "full")):
        arm, got = lora["arms"][f"lora_{key}"], e2["procedures"][name]
        expect(got["macro_overall_pct"] == arm["macro_overall_pct"] and got["samples"] == arm["sample_count"],
               f"experiment 2 {name}")
        expect(got["benchmarks"] == {b: v["accuracy_pct"] for b, v in arm["benchmarks"].items()}, f"experiment 2 {name} benchmarks")
    expect(round(e2["procedures"]["one_pass"]["macro_overall_pct"], 2) == 72.19
           and round(e2["procedures"]["shortlist"]["macro_overall_pct"], 2) == 88.0
           and round(e2["procedures"]["every_candidate"]["macro_overall_pct"], 2) == 92.86,
           "experiment 2 must quote 72.19 / 88.00 / 92.86")


# ---------------------------------------------------------------- documents

def independent_rows(all_):
    """The experiment 3 main-table rows rebuilt without the renderer."""
    rows = []
    for name, label in (("previous_anchor", "Previous screen-bbox-v1 (anchor)"), ("ours", "**screen-bbox-v1 (ours)**")):
        s = all_["detectors"][name]
        n = s["screens"]
        f = lambda k, m: f"{k}/{m} ({k / m * 100:.2f}%)" if m else f"{k}/{m} (–)"
        cells = [f"{f(s['hit'], n)} [{s['hit_ci95'][0] * 100:.2f}%, {s['hit_ci95'][1] * 100:.2f}%]",
                 f(s["reachable"], n), f(s["hit"], s["reachable"]), f(s["gate_allowed"], n),
                 f(s["gate_allowed_wrong"], n), str(s["gate_abstained"]), "Not run",
                 f"{s['latency_mean_ms']:.1f} / {s['latency_p95_ms']:.1f}"]
        if label.startswith("**"):
            cells = [f"**{c}**" for c in cells]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return rows


def check_documents(report):
    sys.path.insert(0, str(ROOT / "scripts"))
    from render_integrated_eval import BEGIN, END, section

    card = (OUT / "card.md").read_text()
    expect(card == section(report), "card.md is not rendered from report.json")
    for row in independent_rows(report["experiment3_integrated"]["cohorts"]["all"]):
        expect(row in card, f"card.md lacks the independently rebuilt row {row[:60]}...")
    heads = [card.find(f"### Experiment {i}:") for i in (1, 2, 3)]
    expect(-1 not in heads and heads == sorted(heads), "experiments 1, 2, 3 must be separate subsections in order")
    if -1 not in heads:
        alone = card[heads[0]:heads[2]]
        expect("+ computer-use-2b-v1" not in alone, "a combined table sits under experiment 1 or 2")
        expect("perfect candidates" in card[heads[1]:heads[2]], "experiment 2 must say it assumes perfect candidates")
        expect("not used to judge either model or to select a model" in card[heads[2]:], "experiment 3 must state the principle")
        expect("OS execution" in card[heads[2]:] and "Not run" in card[heads[2]:], "experiment 3 must mark OS execution as not run")
    readme = (ROOT / "README.md").read_text()
    expect(readme.count(BEGIN) == 1 and f"{BEGIN}\n{card}{END}" in readme, "README.md block differs from card.md")
    expect(card in (OUT / "README.md").read_text(), "reports/integrated-v1/README.md lacks card.md")
    for repo, path in CARDS.items():
        text = path.read_text()
        expect(card in text, f"{path.relative_to(ROOT)} lacks card.md byte for byte")
        expect("license: apache-2.0" in text and ("Apache 2.0" in text or "Apache License 2.0" in text),
               f"{path.relative_to(ROOT)} must state Apache 2.0")
    release = ROOT / "data/cache/screen-bbox-v1-release/README.md"
    if release.is_file():
        expect(release.read_bytes() == CARDS["preconquer/screen-bbox-v1"].read_bytes(),
               "release package README.md differs from reports/yolox-release")
    # Link targets are file paths, not prose; names inside them are not shown on the page.
    visible = lambda text: re.sub(r"\]\([^)]*\)", "]()", text)
    for path in [OUT / "card.md", *CARDS.values()]:
        for m in FORBIDDEN.finditer(visible(path.read_text())):
            errors.append(f"{path.relative_to(ROOT)}: internal or forbidden name {m.group(0)!r}")
    for m in FORBIDDEN.finditer(readme.split(BEGIN)[1].split(END)[0]):
        errors.append(f"README.md integrated block: internal or forbidden name {m.group(0)!r}")


def check_hub():
    for repo, path in CARDS.items():
        try:
            req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/README.md",
                                         headers={"User-Agent": "sicu-check-integrated"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                remote = resp.read()
        except OSError as exc:
            print(f"skip hub {repo}: {exc}")
            continue
        expect(remote == path.read_bytes(), f"Hugging Face {repo} README.md ({len(remote)} bytes) differs from "
                                            f"{path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["report"])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    lock, seal, report = load(OUT / "lock.json"), load(OUT / "seal.json"), load(OUT / "report.json")
    body = (OUT / "predictions.jsonl").read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    expect(digest == seal["predictions_sha256"] == report["predictions_sha256"], "sealed predictions changed")
    expect(report["lock_sha256"] == sha(OUT / "lock.json"), "lock.json changed after scoring")
    expect(seal["labels_read"] is False, "seal must be written before labels are read")
    predictions = jsonl(OUT / "predictions.jsonl")
    truth = jsonl(TRUTH)
    expect(sha(TRUTH) == lock["evaluation"]["truth_sha256"] and len(truth) == lock["evaluation"]["screens"], "truth file")
    check_fingerprints(lock, report, predictions)
    check_leakage(lock, truth)
    expect(rescore(lock, predictions, truth) == report["experiment3_integrated"]["cohorts"],
           "report.json experiment 3 differs from the sealed predictions")
    check_sources(report)
    check_documents(report)
    if not args.offline:
        check_hub()
    for e in errors:
        print(f"FAIL {e}")
    if errors:
        sys.exit(1)
    a = report["experiment3_integrated"]["cohorts"]["all"]["detectors"]
    print("integrated report OK: click hit "
          + ", ".join(f"{k} {v['hit']}/{v['screens']}" for k, v in a.items()))


if __name__ == "__main__":
    main()
