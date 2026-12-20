"""Measure the two YOLOX UI heads on sealed, pixel-only WCD-102 inputs."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess

from check_bbox_repair import dev_truth, locks, run_state
from partition_bbox_screens import SimilarityIndex
from run_bbox_repair import digest, iou, rows, score

CACHE = Path("data/cache/wcd102")
FROZEN = Path("data/cache/wcd95")
SOURCE = Path("data/cache/wcd90-sources")
REPORT = Path("reports/yolox-v2-architecture-pilot.json")
EVIDENCE = REPORT.with_suffix(".evidence.json.gz")
SEED = 42
ARMS = {
    "base-eight": ("eight", False),
    "ui-eight": ("eight", False),
    "base-pilot": ("pilot", False),
    "ui-pilot": ("pilot", False),
    "ui-pilot-tiled": ("pilot", True),
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sources():
    """Check eligibility before extracting pixels or adding complete negatives."""
    import pyarrow.parquet as pq

    parquet = sorted(
        path
        for pattern in ("*.parquet", "guiact/*.parquet", "visualwebbench/*.parquet")
        for path in SOURCE.glob(pattern)
    )
    if not parquet:
        raise ValueError("no local source cache")
    records = []
    for path in parquet:
        file = pq.ParquetFile(path)
        fields = file.schema_arrow.names
        records.append(
            dict(
                file=str(path.relative_to(SOURCE)),
                rows=file.metadata.num_rows,
                fields=fields,
            )
        )
    return {
        "parquet": records,
        "complete_admitted": 0,
        "incomplete_downloads_skipped": sorted(p.name for p in SOURCE.glob("*.part")),
        "reason": (
            "ScreenParse exposes detected elements and their interactable flags, with no "
            "per-screen completeness review. ShowUI and VisualWebBench are target-level "
            "annotations. GUIAct image shards and click tasks provide no all-elements review. "
            "No source had verified complete coverage, so no complete candidate reached "
            "the ID, content hash or near-duplicate admission stage."
        ),
    }


def split_audit():
    train = rows(Path("reports/wcd90/train-identities.jsonl"))
    manifest = json.loads((FROZEN / "D.json").read_bytes())["images"]
    assert len(train) == len(manifest) == 10_000
    assert {v["source_sha256"] for v in train} == {v["sha256"] for v in manifest}
    assert all(v["coverage"] == "partial" for v in manifest)
    lookup = {
        field: {r.get(field, r["id"]) for r in train}
        for field in ("id", "source_id", "source_sha256", "rgb_sha256")
    }
    near = SimilarityIndex()
    for row in train:
        near.add(row["aspect"], int(row["dhash"], 16), row["id"])
    audit = {}
    for split, path in (
        ("development", Path("reports/wcd90/dev-identities.jsonl")),
        ("extension", Path("reports/wcd95/extension-truth.jsonl")),
        ("holdout", Path("reports/wcd95/holdout-truth.jsonl")),
    ):
        data = rows(path)
        audit[split] = dict(
            screens=len(data),
            id_overlap=sum(
                r["id"] in lookup["id"] or r["source_id"] in lookup["source_id"]
                for r in data
            ),
            hash_overlap=sum(
                any(r[k] in lookup[k] for k in ("source_sha256", "rgb_sha256"))
                for r in data
            ),
            near_overlap=sum(
                bool(near.matches(r["aspect"], int(r["dhash"], 16))) for r in data
            ),
        )
        assert all(
            audit[split][field] == 0
            for field in ("id_overlap", "hash_overlap", "near_overlap")
        )
    return dict(
        training_screens=len(train),
        screens_with_approved_background=sum(
            bool(v["review"]["background"]) for v in manifest
        ),
        held_out=audit,
    )


def prepare_eight():
    manifest = FROZEN / "D.json"
    data = json.loads(manifest.read_bytes())
    data["images"] = data["images"][:8]
    for row in data["images"]:
        row["image"] = str(manifest.parent.resolve() / row["image"])
    (CACHE / "eight.json").write_text(json.dumps(data))


def train(binary):
    prepare_eight()
    source = FROZEN / "yolox-s-42.safetensors"
    initial = CACHE / "ui-init.safetensors"
    if not initial.exists():
        subprocess.run(
            [
                binary,
                "screen_bbox",
                "yolox-ui-init",
                "--source",
                source,
                "--output",
                initial,
            ],
            check=True,
        )
    for run, (phase, _) in ARMS.items():
        if run.endswith("-tiled") or (CACHE / run).is_dir():
            continue
        overfit = phase == "eight"
        data = CACHE / "eight.json" if overfit else FROZEN / "D.json"
        exposures, warmup = ("128", "8") if overfit else ("256", "16")
        cmd = [
            binary,
            "screen_bbox",
            "experiment-train",
            "--dataset",
            data,
            "--yolox-checkpoint",
            source if run.startswith("base-") else initial,
            "--output",
            CACHE / run,
            "--device",
            "metal",
            "--threads",
            "4",
            "--micro-batch",
            "2",
            "--dtype",
            "bf16",
            "--accumulation",
            "8",
            "--seed",
            str(SEED),
            "--exposures",
            exposures,
            "--schedule-exposures",
            exposures,
            "--warmup",
            warmup,
        ]
        cmd += ["--no-augmentation"] if overfit else ["--mosaic-from", "0"]
        subprocess.run(cmd, check=True)


def initial_transfer():
    def load(path):
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            entries = json.loads(stream.read(size))
            data = stream.read()
        return {
            key.split(".", 1)[1]: (
                data[slice(*row["data_offsets"])],
                row["shape"],
                row["dtype"],
            )
            for key, row in entries.items()
            if key != "__metadata__"
        }

    exported = FROZEN / "yolox-s-42.safetensors"
    ui = CACHE / "ui-init.safetensors"
    before, after = load(exported), load(ui)
    keep = {k: v for k, v in before.items() if not k.startswith("head.cls_")}
    assert keep == after
    a = CACHE / "native-seed-a.safetensors"
    b = CACHE / "native-seed-b.safetensors"
    native_seed = None
    if a.is_file() and b.is_file():
        native_seed = digest(a)
        assert native_seed == digest(b)
    return dict(
        native_seed_42_repeat_sha256=native_seed,
        legacy_sha256=digest(exported),
        ui_sha256=digest(ui),
        identical_shared_tensors=len(keep),
        removed_class_tensors=len(before) - len(keep),
    )


def eight_inputs():
    selected = json.loads((CACHE / "eight.json").read_bytes())["images"]
    manifest = json.loads((FROZEN / "D.json").read_bytes())["images"]
    assert [r["sha256"] for r in selected] == [r["sha256"] for r in manifest[:8]]
    return selected, [
        dict(
            id=hashlib.sha256(f"wcd102/eight/{i}".encode()).hexdigest()[:24],
            image=r["image"],
        )
        for i, r in enumerate(selected)
    ]


def predict(binary):
    _, inputs = eight_inputs()
    eight_file = CACHE / "eight-inputs.jsonl"
    eight_file.write_bytes(b"".join(encode(row) + b"\n" for row in inputs))
    for arm, (phase, tiling) in ARMS.items():
        run = CACHE / arm.removesuffix("-tiled")
        cohorts = (
            {"eight": eight_file}
            if phase == "eight"
            else {
                "development": FROZEN / "dev-inputs.jsonl",
                "extension": FROZEN / "extension-inputs.jsonl",
            }
        )
        for cohort, input_file in cohorts.items():
            dest = CACHE / f"{arm}-{cohort}.jsonl"
            if not dest.exists():
                subprocess.run(
                    [
                        binary,
                        "--checkpoint",
                        run / "model.safetensors",
                        "--device",
                        "metal",
                        "--inputs",
                        input_file,
                        "--output",
                        dest,
                        "--measure-memory",
                        "--tiled",
                        str(tiling).lower(),
                    ],
                    check=True,
                )


def diagnostic_rows(binary):
    """Use a frozen 12-screen stride per pilot cohort and all eight overfit screens."""
    cohorts = {
        "eight": rows(CACHE / "eight-inputs.jsonl"),
        "development": rows(FROZEN / "dev-inputs.jsonl")[::25],
        "extension": rows(FROZEN / "extension-inputs.jsonl")[::4][:12],
    }
    for cohort, inputs in cohorts.items():
        input_file = CACHE / f"decoded-{cohort}-inputs.jsonl"
        input_file.write_bytes(b"".join(encode(row) + b"\n" for row in inputs))
        for arm, (phase, tiling) in ARMS.items():
            if (phase == "eight") != (cohort == "eight"):
                continue
            dest = CACHE / f"{arm}-{cohort}-decoded.jsonl"
            if not dest.exists():
                run = CACHE / arm.removesuffix("-tiled")
                subprocess.run(
                    [
                        binary,
                        "--checkpoint",
                        run / "model.safetensors",
                        "--device",
                        "metal",
                        "--inputs",
                        input_file,
                        "--output",
                        dest,
                        "--tiled",
                        str(tiling).lower(),
                        "--decoded",
                        "--measure-memory",
                    ],
                    check=True,
                )


def stages(arm, cohort, truth, final):
    path = CACHE / f"{arm}-{cohort}-decoded.jsonl"
    before = rows(path)
    truth_by_id = {r["id"]: r for r in truth}
    after = {r["id"]: r for r in final}
    metrics = []
    for row in before:
        target = truth_by_id[row["id"]]
        kept = after[row["id"]]
        assert row["device"] == "metal"
        assert all(row[k] == kept[k] for k in ("checkpoint", "image_sha256"))
        labels = (
            target["boxes"]
            if cohort == "eight"
            else [[1000 * v for v in target["bbox"]]]
        )
        for label in labels:
            best_all = best_top = 0.0
            first_match = None
            for rank, box in enumerate(row["boxes"], 1):
                overlap = iou(box["bbox"], label)
                best_all = max(best_all, overlap)
                if rank <= 48:
                    best_top = max(best_top, overlap)
                if overlap >= 0.5 and first_match is None:
                    first_match = rank
            best_kept = max(
                (iou(box["bbox"], label) for box in kept["boxes"]), default=0.0
            )
            metrics.append((best_all, best_top, best_kept, first_match))
    return dict(
        screens=len(before),
        labels=len(metrics),
        decoded_sha256=digest(path),
        failures=dict(Counter(r["error"] for r in before if r.get("error"))),
        median_decoded_boxes=statistics.median(len(r["boxes"]) for r in before),
        median_first_matching_rank=(
            statistics.median(r[3] for r in metrics if r[3] is not None)
            if any(r[3] is not None for r in metrics)
            else None
        ),
        **{
            stage: dict(
                mean_best_iou=statistics.mean(r[i] for r in metrics),
                recall=statistics.mean(r[i] >= 0.5 for r in metrics),
            )
            for i, stage in enumerate(
                ("all_decoded", "confidence_top48_before_nms", "after_nms_and_rounding")
            )
        },
    )


def eight_truth():
    selection, inputs = eight_inputs()
    return [
        dict(
            id=i["id"],
            source_sha256=r["sha256"],
            boxes=[b["bbox"] for b in r["boxes"]],
            dimensions=r["dimensions"],
        )
        for r, i in zip(selection, inputs)
    ]


def overfit_score(predictions, truth):
    by_id = {r["id"]: r for r in predictions}
    n = sum(len(row["boxes"]) for row in truth)
    best = {k: [] for k in (8, 16, 32, 48)}
    for row in truth:
        pred = by_id[row["id"]]["boxes"]
        for target in row["boxes"]:
            overlaps = [iou(b["bbox"], target) for b in pred]
            for k in best:
                best[k].append(max(overlaps[:k], default=0))
    return dict(
        n=len(predictions),
        labels=n,
        mean_best_iou=statistics.mean(best[48]),
        **{
            f"recall{k}": statistics.mean(v >= 0.5 for v in values)
            for k, values in best.items()
        },
    )


def inference(predictions, truth, weights, cohort):
    assert len(predictions) == len(truth) == len({r["id"] for r in truth})
    hashes = {r["id"]: r["source_sha256"] for r in truth}
    assert {r["id"] for r in predictions} == hashes.keys()
    for row in predictions:
        assert row["device"] == "metal" and row["checkpoint"] == weights
        assert row["image_sha256"] == hashes[row["id"]]
        assert 0 < row["device_allocated_bytes"] and 0 < row["detector_ms"]
        assert len(row["boxes"]) <= 48
    if cohort == "eight":
        measured = overfit_score(predictions, truth)
    else:
        measured = score(predictions, truth)
        by_id = {r["id"]: r for r in predictions}
        strata = {
            "small_native_target": [
                r
                for r in truth
                if min(
                    r["bbox_px"][2] - r["bbox_px"][0], r["bbox_px"][3] - r["bbox_px"][1]
                )
                < 32
            ],
            "long_page": [r for r in truth if r["height"] > 2 * r["width"]],
            "high_resolution": [
                r for r in truth if max(r["width"], r["height"]) >= 1280
            ],
        }
        measured["strata"] = {
            name: score([by_id[r["id"]] for r in group], group)
            for name, group in strata.items()
            if group
        }
    latency = sorted(r["detector_ms"] for r in predictions)
    return dict(
        measured,
        failures=dict(Counter(r["error"] for r in predictions if r.get("error"))),
        p50_ms=statistics.median(latency),
        p95_ms=latency[(95 * len(latency) + 99) // 100 - 1],
        peak_rss_bytes=max(r["rss_bytes"] for r in predictions),
        max_metal_allocated_bytes=max(r["device_allocated_bytes"] for r in predictions),
    )


def training(run):
    state = run_state(run)
    config = state["config"]
    log = rows(run / "training.jsonl")
    assert state["exposures"] == len(log) and config["seed"] == SEED
    expected = 128 if run.name.endswith("eight") else 256
    assert config["device"] == "metal" and config["dtype"] == "BF16"
    assert config["effective_batch"] == 8 and config["concurrent_images"] == 2
    assert len(log) == expected and state["updates"] == expected // 8
    updates = []
    unique_labels = set()
    usage = Counter()
    for start in range(0, len(log), 8):
        batch = log[start : start + 8]
        for row in batch:
            offset = 0
            outcomes = row["label_outcomes"] or []
            for index, count in row["mosaic_sources"] or [
                (row["index"], len(outcomes))
            ]:
                for annotation, outcome in enumerate(outcomes[offset : offset + count]):
                    usage[outcome] += 1
                    if outcome == "loss":
                        unique_labels.add((index, annotation))
                offset += count
        updates.append(
            {
                key: statistics.mean(row[key] for row in batch if row[key] is not None)
                for key in ("loss", "regression", "classification", "learning_rate")
            }
            | {"gradient_norm": batch[-1]["gradient_norm"]}
        )
    kinds = {
        "single_screen": [r for r in log if not r["mosaic_sources"]],
        "mosaic_canvas": [r for r in log if r["mosaic_sources"]],
    }
    return {
        "config": config,
        "median_optimizer_gradient_norm": statistics.median(
            r["gradient_norm"] for r in log if r["gradient_norm"] is not None
        ),
        "weights": state["weights"],
        "exposures": len(log),
        "updates": state["updates"],
        "valid_inputs": state["valid_samples"],
        "source_exposures_including_mosaic": sum(
            len(r["mosaic_sources"] or [0]) for r in log
        ),
        "negative_cells": sum(r["background"] for r in log),
        "inputs_with_negatives": sum(r["background"] > 0 for r in log),
        "negative_input_rate": statistics.mean(r["background"] > 0 for r in log),
        "negative_by_input_kind": {
            name: dict(
                inputs=len(batch),
                with_negatives=sum(r["background"] > 0 for r in batch),
                rate=statistics.mean(r["background"] > 0 for r in batch),
            )
            for name, batch in kinds.items()
            if batch
        },
        "unique_labels_used": len(unique_labels),
        "label_exposure_outcomes": dict(usage),
        "label_exposure_use_rate_when_recorded": usage["loss"] / sum(usage.values()),
        "peak_rss_bytes": max(r["peak_rss_bytes"] for r in log),
        "max_sampled_metal_allocated_bytes": max(
            r["device_allocated_bytes"] for r in log
        ),
        "training_log_sha256": digest(run / "training.jsonl"),
        "per_update": updates,
    }


def guard_diagnosis(truth):
    root = CACHE / "initial-unbounded"
    if not root.is_dir():
        return None
    checkpoint = run_state(root / "ui-eight")["weights"]
    original = rows(root / "ui-eight-eight.jsonl")
    guarded = rows(root / "same-weights-with-guard.jsonl")
    return {
        "checkpoint": checkpoint,
        "change": "Same checkpoint and eight inputs. Clamp affine BN output to ±8 before Squared ReLU.",
        "without_guard": inference(original, truth["eight"], checkpoint, "eight"),
        "with_guard": inference(guarded, truth["eight"], checkpoint, "eight"),
        "pilot_without_guard_failures": {
            cohort: dict(
                Counter(
                    r["error"]
                    for r in rows(root / f"ui-pilot-{cohort}.jsonl")
                    if r.get("error")
                )
            )
            for cohort in ("development", "extension")
        },
    }


def training_guard_ablation():
    root = CACHE / "guard-in-training"
    if not root.is_dir():
        return None
    return {
        "change": "Apply the same ±8 activation bound during training as well as inference.",
        "training": {arm: training(root / arm) for arm in ("ui-eight", "ui-pilot")},
        "reason_for_inference_only": (
            "The train-time bound substantially increased sampled Metal allocation and "
            "optimizer gradient norms. The inference-only bound addresses the observed "
            "nonfinite geometry while preserving the fused training graph."
        ),
    }


def verify_training_replay():
    path = CACHE / "ui-first-update-replay/training.jsonl"
    if not path.is_file():
        return None
    replay = rows(path)
    reference = rows(CACHE / "ui-eight/training.jsonl")[:8]
    keys = (
        "index",
        "loss",
        "classification",
        "regression",
        "positives",
        "background",
        "learning_rate",
        "gradient_norm",
        "label_outcomes",
    )
    assert len(replay) == len(reference) == 8
    assert [[row[k] for k in keys] for row in replay] == [
        [row[k] for k in keys] for row in reference
    ]
    return {"matching_first_update_exposures": len(replay), "log_sha256": digest(path)}


def matched_exposures():
    manifest = json.loads((FROZEN / "D.json").read_bytes())["images"]
    for phase in ("eight", "pilot"):
        a, b = (rows(CACHE / f"{arm}-{phase}/training.jsonl") for arm in ("base", "ui"))
        orders = [[(r["index"], r["mosaic_sources"]) for r in log] for log in (a, b)]
        # The per-source count records original labels, so it must agree even after cropping.
        assert orders[0] == orders[1]
    indices = {
        i for row in b for i, _ in (row["mosaic_sources"] or [(row["index"], 0)])
    }
    high_res = [manifest[i] for i in indices if max(manifest[i]["dimensions"]) >= 1280]
    return dict(
        same_primary_and_mosaic_order=True,
        unique_pilot_source_screens=len(indices),
        unique_high_resolution_pilot_sources=len(high_res),
    )


def tiling_effect(predictions):
    findings = {}
    for cohort, single in predictions["ui-pilot"].items():
        tiled = {r["id"]: r["boxes"] for r in predictions["ui-pilot-tiled"][cohort]}
        retention, single_areas, tiled_areas = [], [], []
        for row in single:
            before = {tuple(b["bbox"]) for b in row["boxes"]}
            after = {tuple(b["bbox"]) for b in tiled[row["id"]]}
            retention.append(len(before & after) / max(1, len(before)))
            for boxes, areas in ((before, single_areas), (after, tiled_areas)):
                areas.extend((bx - ax) * (by - ay) / 1e6 for ax, ay, bx, by in boxes)
        findings[cohort] = dict(
            average_fraction_of_single_view_boxes_retained=statistics.mean(retention),
            median_screen_area_fraction_single=statistics.median(single_areas),
            median_screen_area_fraction_tiled=statistics.median(tiled_areas),
        )
    return findings


def report():
    truth = {
        "eight": eight_truth(),
        "development": dev_truth(),
        "extension": rows(Path("reports/wcd95/extension-truth.jsonl")),
    }
    assert {k: len(v) for k, v in truth.items()} == {
        "eight": 8,
        "development": 300,
        "extension": 50,
    }
    train = {arm: training(CACHE / arm) for arm in ARMS if not arm.endswith("-tiled")}
    result = {}
    predictions = {}
    for arm, (phase, tiling) in ARMS.items():
        result[arm] = {"tiling": tiling}
        predictions[arm] = {}
        for cohort in ("eight",) if phase == "eight" else ("development", "extension"):
            path = CACHE / f"{arm}-{cohort}.jsonl"
            predictions[arm][cohort] = rows(path)
            weights = train[arm.removesuffix("-tiled")]["weights"]
            result[arm][cohort] = inference(
                predictions[arm][cohort], truth[cohort], weights, cohort
            )
            result[arm][cohort]["predictions_sha256"] = digest(path)
            result[arm][cohort]["diagnostic_subset"] = stages(
                arm, cohort, truth[cohort], predictions[arm][cohort]
            )
    # Strip provenance fields that could expose the underlying private examples.
    truth_public = {
        cohort: [
            {
                k: row[k]
                for k in (
                    "id",
                    "source_sha256",
                    "bbox",
                    "bbox_px",
                    "width",
                    "height",
                    "visual_type",
                    "boxes",
                    "dimensions",
                )
                if k in row
            }
            for row in records
        ]
        for cohort, records in truth.items()
    }
    EVIDENCE.write_bytes(
        gzip.compress(
            encode(dict(truth=truth_public, predictions=predictions)), mtime=0
        )
    )
    audit = json.loads((CACHE / "source-audit.json").read_bytes())
    output = dict(
        device=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        inference_dtype="F32",
        input_side=640,
        nms_iou=0.55,
        box_budget=48,
        tile_limit=24,
        tiles_per_forward=2,
        trainable_parameters={"baseline": 8_937_682, "ui_v2": 8_051_023},
        loss_terms={
            "baseline": "legacy L1 + objectness/class BCE",
            "ui_v2": "5× GIoU + objectness BCE with mined negatives",
        },
        timing="Single detector process per cohort and arm. Detector-only wall time, including the first image.",
        training=train,
        inference=result,
        sources=audit,
        split_audit=split_audit(),
        initialization=initial_transfer(),
        exposure_contract=matched_exposures(),
        training_replay=verify_training_replay(),
        activation_guard_diagnosis=guard_diagnosis(truth),
        training_guard_ablation=training_guard_ablation(),
        tiling_effect=tiling_effect(predictions),
        evidence_filename=EVIDENCE.name,
        evidence_sha256=digest(EVIDENCE),
    )
    REPORT.write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def verify_report():
    recorded = json.loads(REPORT.read_bytes())
    assert recorded["evidence_sha256"] == digest(EVIDENCE)
    evidence = json.loads(gzip.decompress(EVIDENCE.read_bytes()))
    for arm, cohorts in evidence["predictions"].items():
        weights = recorded["training"][arm.removesuffix("-tiled")]["weights"]
        for cohort, predictions in cohorts.items():
            expected = recorded["inference"][arm][cohort]
            measured = inference(
                predictions, evidence["truth"][cohort], weights, cohort
            )
            assert all(expected[k] == v for k, v in measured.items()), (arm, cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["audit", "train", "predict", "diagnose", "report", "verify"]
    )
    parser.add_argument("--binary")
    args = parser.parse_args()
    locks()
    CACHE.mkdir(parents=True, exist_ok=True)
    standalone = args.binary or "target/release/examples/bbox_standalone"
    if args.stage == "audit":
        split_audit()
        (CACHE / "source-audit.json").write_bytes(encode(sources()))
    elif args.stage == "train":
        train(args.binary or "target/release/sicu")
    elif args.stage == "predict":
        predict(standalone)
    elif args.stage == "diagnose":
        diagnostic_rows(standalone)
    elif args.stage == "report":
        report()
    else:
        verify_report()
