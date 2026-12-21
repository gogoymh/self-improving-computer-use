"""WCD-103: train yolox_s_ui_v2 on Metal, select on development, package screen-bbox-v1.

Stages (run from the repository root, in order):
  lock     freeze the protocol and audit splits before any training
  train    resumable epochs; after each epoch seal development predictions, then score
  final    one sealed run of the selected checkpoint on extension and holdout
  report   write reports/yolox-release/{protocol,training,benchmark}.json
  package  build data/cache/screen-bbox-v1-release/ and mirror its metadata
  refresh_card  regenerate README.md only (adds reports/integrated-v1/card.md) and its manifest entry
  upload   replace every file of preconquer/screen-bbox-v1 in one Hub commit
  upload_card   upload README.md and MODEL_MANIFEST.json only, then refresh hub.json

The detector sees screenshots only: no 2B model, selector, instruction, OCR or DOM
hint enters training, prediction, scoring or checkpoint selection.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_bbox_repair import dev_truth, locks, run_state  # noqa: E402
from measure_yolox_ui_v2 import inference, split_audit  # noqa: E402
from run_bbox_repair import digest, rows  # noqa: E402

REPO_ID = "preconquer/screen-bbox-v1"
CACHE = Path("data/cache/wcd103/main")
BIN = Path("data/cache/wcd103/bin-v2")
FROZEN = Path("data/cache/wcd95")
RELEASE = Path("data/cache/screen-bbox-v1-release")
PUBLIC = Path("reports/yolox-release")
INITIAL = Path("data/cache/wcd102/ui-init.safetensors")
DATASET = FROZEN / "D.json"
EPOCH = 10_000
MAX_EPOCHS = 5
PATIENCE = 2
CONFIG = dict(
    architecture="yolox_s_ui_v2",
    device="metal",
    dtype="f32",
    micro_batch=4,
    accumulation=8,
    learning_rate=0.001,
    warmup=200,
    schedule_exposures=MAX_EPOCHS * EPOCH,
    mosaic_from=0,
    seed=42,
    threads=4,
    memory_mib=4096,
    inference_tiled=False,
    inference_dtype="F32",
    box_budget=48,
)
COHORTS = {
    "development": FROZEN / "dev-inputs.jsonl",
    "extension": FROZEN / "extension-inputs.jsonl",
    "holdout": FROZEN / "holdout-inputs.jsonl",
}
TRUTH = {
    "development": Path("reports/wcd90/dev-truth.jsonl"),
    "extension": Path("reports/wcd95/extension-truth.jsonl"),
    "holdout": Path("reports/wcd95/holdout-truth.jsonl"),
}
RATIONALE = {
    "device": "Metal is the verified GPU path (MEMORY 24); no CPU fallback was needed.",
    "micro_batch_and_dtype": (
        "reports/yolox-memory-opt.json: F32 micro-batch 4 was the fastest arm "
        "(508.7 ms/image vs 566.4 for F32-8 and 815.4 for BF16-8) at 11.9 GB Metal "
        "allocation, and resumed bit-identically; BF16 was slower and used more memory."
    ),
    "effective_batch": "8 screens per optimizer step (micro-batch 4 x 2), MEMORY 24 default.",
    "learning_rate": (
        "1e-3, the rate of the WCD-95 anchor and wide baselines including C-87. The 8-screen, "
        "16-update precheck ended at loss 8.494 (3e-4), 8.439 (1e-3) and 8.325 (3e-3); 3e-3 "
        "was never run longer, so the baseline rate was kept."
    ),
    "warmup_and_schedule": "200-exposure warmup and a 50,000-exposure cosine horizon as in the WCD-95 YOLOX protocol.",
    "epochs": "At most 5 epochs of D.json (50,000 exposures, 6,250 optimizer steps); stop after 2 epochs without a development Recall@48 gain.",
    "tiling": (
        "Single 640 view. reports/yolox-v2-architecture-pilot.json measured tiled inference "
        "at 0% development Recall@48 vs 0.67% single view with a 10x p95 latency."
    ),
    "regression_loss": (
        "5 x GIoU + YOLOX raw L1 + objectness BCE. In a 512-update overfit on 8 training "
        "screens without L1, GIoU loss stayed at 0.93 and 168 of 426 confident cells were "
        "full-screen boxes: size outputs beyond the +/-8 clamp receive no GIoU gradient. With "
        "L1 the same run reached GIoU 0.77 and was still falling when the schedule ended."
    ),
    "objectness": (
        "Positives target 1; approved background and complete regions are hard negatives; other "
        "cells on a labeled object take their own box IoU as a soft target; remaining unlabeled "
        "area is a 0.1-weighted negative. Attempt 1 trained non-primary cells on labeled objects "
        "as hard negatives (up to 3 per positive) and left unlabeled area unsupervised: after one "
        "epoch development Recall@48 was 0.33% and, on 30 development screens, the first box with "
        "IoU >= 0.5 sat at confidence rank 270-4,379 of about 4,700 although 26.7% of screens had "
        "such a box. After 2,000 exposures the redesigned loss moved the median first matching "
        "rank on those screens from 318 to 124."
    ),
}
ATTEMPTS = [
    dict(
        name="attempt 1",
        cache="data/cache/wcd103/main-attempt1",
        stopped_after_epoch=1,
        development_recall48=0.0033,
        reason="Inverted objectness ranking (see rationale.objectness); stopped before epoch 2.",
    )
]
SELECTION = (
    "Highest development Recall@48 (IoU >= 0.5); ties by mean best IoU, then lower p50 ms."
)


def encode(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load(path):
    return json.loads(Path(path).read_bytes())


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def hardware():
    def sysctl(key):
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()

    return dict(
        chip=sysctl("machdep.cpu.brand_string"),
        memory_bytes=int(sysctl("hw.memsize")),
        os=f"macOS {platform.mac_ver()[0]}",
        machine=platform.machine(),
    )


def truth(cohort):
    return dev_truth() if cohort == "development" else rows(TRUTH[cohort])


def test_isolation():
    """The 1,664-screen WCD-90 test set already has recorded predictions: never reuse it."""
    test = rows(Path("reports/wcd90/test-identities.jsonl"))
    keys = {k: {r[k] for r in test} for k in ("id", "source_sha256", "rgb_sha256")}
    train = rows(Path("reports/wcd90/train-identities.jsonl"))
    overlap = {
        "training": sum(
            r["id"] in keys["id"] or r["source_sha256"] in keys["source_sha256"]
            for r in train
        )
    }
    for cohort in COHORTS:
        data = truth(cohort)
        overlap[cohort] = sum(
            r["id"] in keys["id"]
            or r.get("source_sha256") in keys["source_sha256"]
            or r.get("rgb_sha256") in keys["rgb_sha256"]
            for r in data
        )
    assert len(test) == 1664 and not any(overlap.values()), overlap
    return dict(test_screens=len(test), overlap=overlap)


def lock():
    locks()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    path = PUBLIC / "protocol.json"
    protocol = dict(
        config=CONFIG,
        rationale=RATIONALE,
        attempts=ATTEMPTS,
        selection=SELECTION,
        early_stop=f"Stop after {PATIENCE} consecutive epochs without a development Recall@48 gain.",
        inputs_only="Screenshot pixels. No 2B model, selector, instruction, OCR or DOM hint.",
        dataset_sha256=digest(DATASET),
        initial_weights_sha256=digest(INITIAL),
        binaries={p.name: digest(p) for p in sorted(BIN.iterdir()) if p.is_file()},
        cohorts={
            c: dict(inputs_sha256=digest(p), truth_sha256=digest(TRUTH[c]), screens=len(rows(p)))
            for c, p in COHORTS.items()
        },
        split_audit=split_audit(),
        test_isolation=test_isolation(),
        commit=git_head(),
    )
    if path.exists():
        recorded = load(path)
        frozen = {k: v for k, v in protocol.items() if k != "commit"}
        assert {k: recorded[k] for k in frozen} == frozen, "protocol drifted after lock"
        return
    path.write_text(encode(protocol))


def epoch_dir(k):
    return CACHE / f"epoch{k}"


def train_epoch(k):
    out = epoch_dir(k)
    if (out / "state.json").exists():
        return
    cmd = [
        str(BIN / "sicu"), "screen_bbox", "experiment-train",
        "--dataset", str(DATASET),
        "--yolox-checkpoint", str(INITIAL),
        "--output", str(out),
        "--device", CONFIG["device"],
        "--threads", str(CONFIG["threads"]),
        "--micro-batch", str(CONFIG["micro_batch"]),
        "--dtype", CONFIG["dtype"],
        "--accumulation", str(CONFIG["accumulation"]),
        "--seed", str(CONFIG["seed"]),
        "--learning-rate", str(CONFIG["learning_rate"]),
        "--exposures", str(k * EPOCH),
        "--schedule-exposures", str(CONFIG["schedule_exposures"]),
        "--warmup", str(CONFIG["warmup"]),
        "--mosaic-from", str(CONFIG["mosaic_from"]),
        "--memory-mib", str(CONFIG["memory_mib"]),
    ]
    if k > 1:
        cmd += ["--resume", str(epoch_dir(k - 1))]
    (CACHE / f"epoch{k}-command.json").write_text(json.dumps(cmd))
    with open(CACHE / f"epoch{k}.log", "ab") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def seal(k, cohort):
    """Write predictions and their digest before any truth is read."""
    weights = run_state(epoch_dir(k))["weights"]
    dest = CACHE / f"epoch{k}-{cohort}.jsonl"
    seals = CACHE / "seals.jsonl"
    sealed = {(r["epoch"], r["cohort"]): r for r in rows(seals)} if seals.exists() else {}
    if (k, cohort) in sealed:
        assert sealed[(k, cohort)]["predictions_sha256"] == digest(dest)
        return
    subprocess.run(
        [
            str(BIN / "bbox_standalone"),
            "--checkpoint", str(epoch_dir(k) / "model.safetensors"),
            "--device", "metal",
            "--inputs", str(COHORTS[cohort]),
            "--output", str(dest),
            "--measure-memory",
            "--tiled", str(CONFIG["inference_tiled"]).lower(),
        ],
        check=True,
    )
    with seals.open("a") as stream:
        stream.write(json.dumps(dict(
            epoch=k, cohort=cohort, weights=weights,
            predictions_sha256=digest(dest), sealed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ), sort_keys=True) + "\n")


def scored(k, cohort):
    seals = {(r["epoch"], r["cohort"]): r for r in rows(CACHE / "seals.jsonl")}
    record = seals[(k, cohort)]
    path = CACHE / f"epoch{k}-{cohort}.jsonl"
    assert digest(path) == record["predictions_sha256"], "sealed predictions changed"
    result = inference(rows(path), truth(cohort), record["weights"], cohort)
    return dict(result, predictions_sha256=record["predictions_sha256"], weights=record["weights"])


def rank_key(score):
    return (score["recall48"], score["mean_best_iou"], -score["p50_ms"])


def train():
    lock()
    CACHE.mkdir(parents=True, exist_ok=True)
    best, stale = None, 0
    for k in range(1, MAX_EPOCHS + 1):
        train_epoch(k)
        seal(k, "development")
        score = scored(k, "development")
        print(f"epoch {k}: development Recall@48 {score['recall48']:.4f} "
              f"mean best IoU {score['mean_best_iou']:.4f}", flush=True)
        if best is None or score["recall48"] > best[1]["recall48"]:
            stale = 0
        else:
            stale += 1
        if best is None or rank_key(score) > rank_key(best[1]):
            best = (k, score)
        if stale >= PATIENCE:
            print(f"early stop after epoch {k}", flush=True)
            break
    selected = dict(
        epoch=best[0],
        weights=best[1]["weights"],
        selection=SELECTION,
        locked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    lock_path = CACHE / "selected.json"
    if lock_path.exists():
        assert load(lock_path)["weights"] == selected["weights"]
    else:
        lock_path.write_text(encode(selected))


def epochs():
    return sorted(
        int(p.name[5:]) for p in CACHE.glob("epoch*") if p.is_dir() and (p / "state.json").exists()
    )


def final():
    selected = load(CACHE / "selected.json")
    assert run_state(epoch_dir(selected["epoch"]))["weights"] == selected["weights"]
    for cohort in ("extension", "holdout"):
        seal(selected["epoch"], cohort)


def baseline():
    """C-87 under the same scorer, inputs, budget and Metal device (reports/wcd95)."""
    comparison = load("reports/wcd95/comparison.json")
    lock_record = load("reports/wcd95/model-lock.json")
    return dict(
        name="C-87 (screen-bbox-v1 anchor detector, WCD-95)",
        weights_sha256=lock_record["baseline_weights"],
        source="reports/wcd95/comparison.json",
        scores={c: comparison[c]["baseline"]["score"] for c in COHORTS},
    )


def training_summary(k):
    state = run_state(epoch_dir(k))
    log = rows(epoch_dir(k) / "training.jsonl")
    start = (k - 1) * EPOCH
    part = [r for r in log if start < r["exposure"] <= k * EPOCH]

    def mean(key):
        values = [r[key] for r in part if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    return dict(
        epoch=k,
        exposures=state["exposures"],
        optimizer_steps=state["updates"],
        valid_samples=state["valid_samples"],
        skipped=sum(bool(r.get("skip_reason")) for r in part),
        mean_loss=mean("loss"),
        mean_regression_giou=mean("regression"),
        mean_objectness=mean("classification"),
        mean_positives=mean("positives"),
        nonfinite=sum(
            any(isinstance(r.get(k2), float) and r[k2] != r[k2] for k2 in ("loss", "gradient_norm"))
            for r in part
        ),
        peak_rss_bytes=max(r["peak_rss_bytes"] for r in part),
        max_metal_allocated_bytes=max(r["device_allocated_bytes"] for r in part),
        weights_sha256=state["weights"],
        optimizer_sha256=state["optimizer"],
        training_log_sha256=digest(epoch_dir(k) / "training.jsonl"),
        state_sha256=digest(epoch_dir(k) / "state.json"),
    )


def failure_stages(k):
    """Where development hits are lost: decoding, confidence ranking, then NMS and budget."""
    from collections import Counter
    from statistics import median

    from run_bbox_repair import iou

    decoded_path = CACHE / f"epoch{k}-development-decoded.jsonl"
    if not decoded_path.exists():
        subprocess.run(
            [str(BIN / "bbox_standalone"), "--checkpoint", str(epoch_dir(k) / "model.safetensors"),
             "--device", "metal", "--inputs", str(COHORTS["development"]), "--output",
             str(decoded_path), "--tiled", "false", "--decoded"],
            check=True,
        )
    target = {r["id"]: r["bbox"] for r in truth("development")}
    final = {r["id"]: r["boxes"] for r in rows(CACHE / f"epoch{k}-development.jsonl")}
    stages = Counter()
    ranks, best = [], []
    decoded = rows(decoded_path)
    for row in decoded:
        box = target[row["id"]]
        ranked = sorted(row["boxes"], key=lambda b: -b["confidence"])
        overlaps = [iou([v / 1000 for v in b["bbox"]], box) for b in ranked]
        kept = max((iou([v / 1000 for v in b["bbox"]], box) for b in final[row["id"]]), default=0)
        best.append(max(overlaps, default=0))
        rank = next((i + 1 for i, v in enumerate(overlaps) if v >= 0.5), None)
        if rank is None:
            stages["no decoded box at IoU >= 0.5"] += 1
        else:
            ranks.append(rank)
            if rank > 48:
                stages["matching box ranked below 48 by confidence"] += 1
            elif kept < 0.5:
                stages["matching box in top 48 but removed by NMS"] += 1
            else:
                stages["hit"] += 1
    n = len(decoded)
    return dict(
        screens=n,
        decoded_sha256=digest(decoded_path),
        median_decoded_boxes=median(len(r["boxes"]) for r in decoded),
        any_decoded_recall=sum(v >= 0.5 for v in best) / n,
        any_decoded_mean_best_iou=sum(best) / n,
        median_first_matching_rank=median(ranks) if ranks else None,
        outcome=dict(stages),
    )


def label_usage(k):
    from collections import Counter

    usage = Counter()
    for row in rows(epoch_dir(k) / "training.jsonl"):
        usage.update(row["label_outcomes"] or [])
        if row.get("skip_reason"):
            usage[f"skipped: {row['skip_reason']}"] += 1
    return dict(usage)


def report():
    selected = load(CACHE / "selected.json")
    k = selected["epoch"]
    PUBLIC.mkdir(parents=True, exist_ok=True)
    training = dict(
        config=run_state(epoch_dir(k))["config"],
        epochs=[
            dict(training_summary(e), development=scored(e, "development"))
            for e in epochs()
        ],
        selected=selected,
        attempts=ATTEMPTS,
        label_usage_selected=label_usage(k),
        failure_stages_development=failure_stages(k),
    )
    stages = training["failure_stages_development"]
    (PUBLIC / "training.json").write_text(encode(training))
    benchmark = dict(
        model=dict(repo_id=REPO_ID, architecture="yolox_s_ui_v2", weights_sha256=selected["weights"], epoch=k),
        protocol=dict(
            box_budget=48, iou_threshold=0.5, tiled=False, device="metal", dtype="F32",
            selection=SELECTION, sealing="Predictions were written and hashed before truth was read.",
        ),
        cohorts={c: scored(k, c) for c in COHORTS},
        baseline=baseline(),
        development_failure_stages=stages,
        hardware=hardware(),
    )
    (PUBLIC / "benchmark.json").write_text(encode(benchmark))


def pct(v):
    return f"{100 * v:.2f}%"


def join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def weakest(score):
    types = sorted(
        (v["recall48"], t, v["n"]) for t, v in score["types"].items() if v["n"] >= 5
    )[:2]
    return ", ".join(f"{t} ({pct(r)} Recall@48 on {n} screens)" for r, t, n in types)


def parameter_count(path):
    import struct

    with open(path, "rb") as stream:
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    total = 0
    for name, entry in header.items():
        if name == "__metadata__" or name.endswith((".running_mean", ".running_var")):
            continue
        count = 1
        for d in entry["shape"]:
            count *= d
        total += count
    return total


def card(benchmark, provenance):
    ours, base = benchmark["cohorts"], benchmark["baseline"]["scores"]
    names = {"development": "Development (300)", "extension": "Extension (50)", "holdout": "Holdout (6)"}
    lines = [
        "---",
        "license: apache-2.0",
        "library_name: sicu",
        "pipeline_tag: object-detection",
        "tags:",
        "- gui",
        "- screen-understanding",
        "- computer-use",
        "- yolox",
        "---",
        "",
        "# screen-bbox-v1",
        "",
        "Screenshot-only UI region proposals for [Self-Improving Computer Use]"
        "(https://github.com/gogoymh/self-improving-computer-use). The detector takes a screenshot "
        "and returns up to 48 boxes ranked by objectness. It reads no instruction, OCR, DOM or "
        "accessibility data.",
        "",
        "Open source under Apache 2.0.",
        "",
        "## Results",
        "",
        "Recall@K counts screens whose target element overlaps one of the first K boxes at "
        "IoU ≥ 0.5. Center hit is the share of screens where some box center lies inside the "
        "target; pixel hit uses the rounded click pixel. Every number below was measured on "
        "Apple Metal with sealed predictions (written and hashed before scoring).",
        "",
    ]
    lower = [c for c in ("development", "extension", "holdout") if ours[c]["recall48"] < base[c]["recall48"]]
    if lower:
        lines += [
            "This release replaces the previous anchor detector. Its Recall@48 is lower on "
            + join([names[c].split(" (")[0].lower() for c in lower])
            + "; see Limitations.",
            "",
        ]
    header = "| Model | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms |"
    for cohort in ("development", "extension", "holdout"):
        lines += [f"### {names[cohort]}", "", header, "|---|---|---|---|---|---|---|---|---|---|"]
        for label, s in (("Previous screen-bbox-v1 (anchor)", base[cohort]), ("**screen-bbox-v1 (ours)**", ours[cohort])):
            bold = label.startswith("**")
            cells = [
                pct(s["recall8"]), pct(s["recall16"]), pct(s["recall32"]), pct(s["recall48"]),
                f"{s['mean_best_iou']:.4f}", pct(s["float_center_hit"]), pct(s["rounded_pixel_hit"]),
                f"{s['p50_ms']:.1f}", f"{s['p95_ms']:.1f}",
            ]
            if bold:
                cells = [f"**{c}**" for c in cells]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        diff = ours[cohort]["recall48"] - base[cohort]["recall48"]
        lines += [
            "",
            f"Recall@48 is {pct(abs(diff))[:-1]} pp {'higher' if diff > 0 else 'lower' if diff < 0 else 'equal'} "
            f"than the previous anchor detector on {ours[cohort]['n']} screens. Peak RSS {ours[cohort]['peak_rss_bytes'] / 2**20:.0f} MiB, "
            f"Metal allocation {ours[cohort]['max_metal_allocated_bytes'] / 2**20:.0f} MiB.",
            "",
        ]
    lines += ["### Development Recall@48 by target type", "", "| Type | Screens | Previous (anchor) | screen-bbox-v1 (ours) |", "|---|---|---|---|"]
    for t, v in sorted(ours["development"]["types"].items()):
        b = base["development"]["types"].get(t, {}).get("recall48")
        lines.append(f"| {t} | {v['n']} | {pct(b) if b is not None else '–'} | {pct(v['recall48'])} |")
    t = provenance["training"]
    lines.append("")
    integrated = Path("reports/integrated-v1/card.md")
    if integrated.is_file():
        # Experiment 3 and the two single-model experiments, shared byte for byte with README.md and the
        # computer-use-2b-v1 card (scripts/render_integrated_eval.py).
        lines += [integrated.read_text()[:-1], ""]
    lines += [
        "## Model",
        "",
        "- Architecture: YOLOX-S (`yolox_s_ui_v2`), one objectness channel and four box channels "
        "per cell at strides 8, 16 and 32, Squared ReLU bounded at 8, per-frame normalization.",
        f"- Parameters: {provenance['parameters']:,}; weights `model.safetensors` "
        f"({provenance['files']['model.safetensors']['bytes'] / 2**20:.1f} MiB, F32).",
        "- Input: the screenshot letterboxed to 640 × 640. Output: up to 48 boxes in 0–1000 "
        "screen coordinates after NMS at IoU 0.55.",
        "- Initialization: seeded random initialization of the official Megvii YOLOX-S topology. "
        "No pretrained weights.",
        f"- Training: {t['exposures']:,} screen exposures ({t['epochs_trained']} epochs of "
        f"{t['dataset']['screens']:,} screenshots, {t['optimizer_steps']:,} AdamW steps of 8 screens), "
        f"learning rate {t['learning_rate']}, Metal F32. Selected epoch: {t['selected_epoch']} "
        "by development Recall@48.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cargo build --release -p sicu-cli --features metal",
        "cargo build --release -p sicu-cli --features metal --example bbox_standalone",
        "python3 scripts/run_yolox_release.py lock",
        "python3 scripts/run_yolox_release.py train",
        "python3 scripts/run_yolox_release.py final",
        "python3 scripts/run_yolox_release.py report",
        "python3 scripts/run_yolox_release.py package",
        "python3 scripts/check_bbox_release.py package",
        "```",
        "",
        "Predict on one screenshot:",
        "",
        "```bash",
        "sicu screen_bbox predict --checkpoint model.safetensors --image screen.png --device metal",
        "```",
        "",
        "## Limitations",
        "",
        "- On development, {} of {} targets had no decoded box at IoU ≥ 0.5 before ranking, "
        "{} had one ranked below the first 48 by objectness, and {} were lost to NMS. Box "
        "regression, not ranking, is the main gap to the previous detector.".format(
            benchmark["development_failure_stages"]["outcome"].get("no decoded box at IoU >= 0.5", 0),
            benchmark["development_failure_stages"]["screens"],
            benchmark["development_failure_stages"]["outcome"].get("matching box ranked below 48 by confidence", 0),
            benchmark["development_failure_stages"]["outcome"].get("matching box in top 48 but removed by NMS", 0),
        ),
        "- Training screens are partially annotated. Unlabeled area is only a 0.1-weighted "
        "negative, so precision and AP are not reported.",
        "- The holdout has 6 screens and the extension 50, so their intervals are wide.",
        f"- Weakest development types with at least 5 screens: {weakest(ours['development'])}.",
        "- Measured on one Apple M5 Max; latency differs on other hardware.",
        "",
        "## License",
        "",
        "Apache License 2.0. See `LICENSE` and `NOTICE`. The YOLOX-S topology is adapted from "
        "Megvii YOLOX 0.3.0 (Apache 2.0).",
        "",
    ]
    return "\n".join(lines)


def file_entry(path):
    return dict(sha256=digest(path), bytes=path.stat().st_size)


def package():
    selected = load(CACHE / "selected.json")
    k = selected["epoch"]
    state = run_state(epoch_dir(k))
    benchmark = load(PUBLIC / "benchmark.json")
    assert benchmark["model"]["weights_sha256"] == selected["weights"] == state["weights"]
    if RELEASE.exists():
        shutil.rmtree(RELEASE)
    RELEASE.mkdir(parents=True)
    shutil.copyfile(epoch_dir(k) / "model.safetensors", RELEASE / "model.safetensors")
    shutil.copyfile("LICENSE", RELEASE / "LICENSE")
    notice = Path("crates/sicu-engine/src/yolox/NOTICE").read_text()
    (RELEASE / "NOTICE").write_text(
        "screen-bbox-v1\nCopyright 2026 the Self-Improving Computer Use contributors\n\n" + notice
    )
    (RELEASE / "BENCHMARK.json").write_text(encode(benchmark))
    protocol = load(PUBLIC / "protocol.json")
    dataset = load(DATASET)
    provenance = dict(
        repo_id=REPO_ID,
        license="apache-2.0",
        architecture="yolox_s_ui_v2",
        model_kind=state.get("model_kind"),
        parameters=parameter_count(epoch_dir(k) / "model.safetensors"),
        initialization=dict(
            kind="Seeded random initialization of official Megvii YOLOX-S 0.3.0 topology, class head removed; no pretrained weights",
            sha256=protocol["initial_weights_sha256"],
            seed=CONFIG["seed"],
        ),
        training=dict(
            dataset=dict(
                name="WCD-95 frozen training split D",
                manifest="data/cache/wcd95/D.json",
                sha256=protocol["dataset_sha256"],
                screens=len(dataset["images"]),
                identities="reports/wcd90/train-identities.jsonl",
                identities_sha256=digest(Path("reports/wcd90/train-identities.jsonl")),
                sources_and_licenses="reports/wcd90/source-audit.json",
            ),
            command=load(CACHE / f"epoch{max(epochs())}-command.json"),
            seed=CONFIG["seed"],
            epochs_trained=max(epochs()),
            selected_epoch=k,
            exposures=state["exposures"],
            optimizer_steps=state["updates"],
            learning_rate=CONFIG["learning_rate"],
            config=state["config"],
            training_log_sha256=digest(epoch_dir(k) / "training.jsonl"),
            state_sha256=digest(epoch_dir(k) / "state.json"),
        ),
        commit=git_head(),
        engine_changes_since_commit_sha256=hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD", "--", "crates"])
        ).hexdigest(),
        binaries_sha256=protocol["binaries"],
        hardware=hardware(),
        protocol="reports/yolox-release/protocol.json",
        files={},
    )
    provenance["files"]["model.safetensors"] = file_entry(RELEASE / "model.safetensors")
    (RELEASE / "README.md").write_text(card(benchmark, provenance))
    (RELEASE / "PROVENANCE.json").write_text(encode(provenance))
    names = sorted(p.name for p in RELEASE.iterdir() if p.name != "MODEL_MANIFEST.json")
    manifest = dict(
        schema="sicu-screen-bbox-package/2",
        repo_id=REPO_ID,
        license="apache-2.0",
        architecture="yolox_s_ui_v2",
        files_sha256={n: digest(RELEASE / n) for n in names},
        files_bytes={n: (RELEASE / n).stat().st_size for n in names},
    )
    (RELEASE / "MODEL_MANIFEST.json").write_text(encode(manifest))
    for name in ("MODEL_MANIFEST.json", "PROVENANCE.json", "BENCHMARK.json", "README.md", "NOTICE"):
        shutil.copyfile(RELEASE / name, PUBLIC / name)


def refresh_card():
    """Regenerate README.md from the packaged BENCHMARK.json and PROVENANCE.json and update only its
    manifest entry; the weights and every other packaged file stay byte for byte."""
    benchmark = load(RELEASE / "BENCHMARK.json")
    provenance = load(RELEASE / "PROVENANCE.json")
    (RELEASE / "README.md").write_text(card(benchmark, provenance))
    manifest = load(RELEASE / "MODEL_MANIFEST.json")
    manifest["files_sha256"]["README.md"] = digest(RELEASE / "README.md")
    manifest["files_bytes"]["README.md"] = (RELEASE / "README.md").stat().st_size
    (RELEASE / "MODEL_MANIFEST.json").write_text(encode(manifest))
    for name in ("MODEL_MANIFEST.json", "README.md"):
        shutil.copyfile(RELEASE / name, PUBLIC / name)
    print(f"README.md {manifest['files_bytes']['README.md']} bytes, sha256 {manifest['files_sha256']['README.md']}")


def upload_card():
    """Upload README.md and MODEL_MANIFEST.json in one Hub commit and refresh the hub.json receipt."""
    upload(names=("README.md", "MODEL_MANIFEST.json"),
           message="Report screen-bbox-v1 alone and with computer-use-2b-v1")


def upload(names=None, message="Replace screen-bbox-v1 with the trained yolox_s_ui_v2 detector"):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    manifest = load(RELEASE / "MODEL_MANIFEST.json")
    local = sorted(manifest["files_sha256"]) + ["MODEL_MANIFEST.json"]
    api = HfApi(token=os.environ["HF_TOKEN"])
    before = api.model_info(REPO_ID).sha
    remote = set(api.list_repo_files(REPO_ID))
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(RELEASE / n)) for n in (names or local)]
    ops += [CommitOperationDelete(path_in_repo=n) for n in sorted(remote - set(local) - {".gitattributes"})]
    commit = api.create_commit(repo_id=REPO_ID, operations=ops, commit_message=message)
    info = api.model_info(REPO_ID, files_metadata=True)
    receipt = dict(
        repo_id=REPO_ID,
        previous_commit=before,
        commit=info.sha,
        commit_url=commit.commit_url,
        deleted=sorted(remote - set(local) - {".gitattributes"}),
        files={
            s.rfilename: dict(bytes=s.size, lfs_sha256=s.lfs.sha256 if s.lfs else None)
            for s in sorted(info.siblings, key=lambda s: s.rfilename)
        },
        uploaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (PUBLIC / "hub.json").write_text(encode(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["lock", "train", "final", "report", "package", "refresh_card",
                                          "upload", "upload_card"])
    stage = parser.parse_args().stage
    globals()[stage]()
