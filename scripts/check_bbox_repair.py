"""Verify the frozen repair comparison against image identities, logs and sealed boxes."""

import argparse
import gzip
import json
import math
import statistics
import struct
from pathlib import Path

from partition_bbox_screens import SimilarityIndex
from run_bbox_repair import (
    CACHE,
    OUTPUT,
    PLAN,
    PROJECT,
    PUBLIC,
    REPORT,
    digest,
    rows,
    score,
)


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def locks():
    for path, expected in load(PUBLIC / "split-lock.json").items():
        require(digest(PROJECT / path) == expected, f"split changed: {path}")


def check_split(records, old, history=None):
    ids = {v["source_id"] for v in old}
    rgb = {v["rgb_sha256"] for v in old}
    hashes = {v["source_sha256"] for v in old}
    sites = {v["site"] for v in old}
    near = SimilarityIndex()
    for v in old:
        near.add(v["aspect"], int(v["dhash"], 16), v["id"])
    if history:
        ids.update(history["ids"])
        hashes.update(history["raw"])
        rgb.update(history["pixels"])
        for pixel, (aspect, bits) in history["pixels"].items():
            near.add(aspect, bits, pixel)
    for v in records:
        bits = int(v["dhash"], 16)
        require(
            v["source_id"] not in ids
            and v["rgb_sha256"] not in rgb
            and v["source_sha256"] not in hashes
            and v["site"] not in sites
            and not near.matches(v["aspect"], bits),
            "split overlap",
        )
        ids.add(v["source_id"])
        rgb.add(v["rgb_sha256"])
        hashes.add(v["source_sha256"])
        near.add(v["aspect"], bits, v["id"])


def verify_predictions(path, truth, weight):
    predictions = rows(path)
    identity = {v["id"]: v["source_sha256"] for v in truth}
    for v in predictions:
        require(
            set(v)
            == {
                "id",
                "checkpoint",
                "image_sha256",
                "boxes",
                "detector_ms",
                "rss_bytes",
            },
            "unexpected inference fields",
        )
        require(
            v["checkpoint"] == weight and identity.get(v["id"]) == v["image_sha256"],
            "checkpoint/image mismatch",
        )
        require(
            math.isfinite(v["detector_ms"])
            and v["detector_ms"] > 0
            and v["rss_bytes"] > 0,
            "invalid timing or memory",
        )
        require(
            all(set(box) == {"bbox", "confidence"} for box in v["boxes"]),
            "unexpected proposal fields",
        )
    return score(predictions, truth)


def verify_measurement(path, truth, weight, report):
    measured = verify_predictions(path, truth, weight)
    require(
        report["sha256"] == digest(path) and report["score"] == measured,
        "locked comparison mismatch",
    )
    # Pixel-space reference operates only on the sealed boxes and native labels.
    truth_by_id = {r["id"]: r for r in truth}
    counts = {k: 0 for k in (8, 16, 32, 48)}
    for row in rows(path):
        t = truth_by_id[row["id"]]
        x1, y1, x2, y2 = t["bbox_px"]
        first = None
        for i, candidate in enumerate(row["boxes"], 1):
            left, top, right, bottom = [
                v * n / 1000
                for v, n in zip(candidate["bbox"], [t["width"], t["height"]] * 2)
            ]
            intersect = max(0, min(x2, right) - max(x1, left)) * max(
                0, min(y2, bottom) - max(y1, top)
            )
            union = (x2 - x1) * (y2 - y1) + (right - left) * (bottom - top) - intersect
            if 2 * intersect >= union:
                first = i
                break
        for limit in counts:
            counts[limit] += int(first is not None and first <= limit)
    for k, count in counts.items():
        require(
            math.isclose(count / len(truth), measured[f"recall{k}"]),
            "pixel-space recall differs",
        )


def dev_truth():
    hashes = load(REPORT / "development-lock.json")["pixels"]
    return [
        {**r, "source_sha256": hashes[r["id"]]}
        for r in rows(REPORT / "dev-truth.jsonl")
    ]


def run_state(path):
    state = load(path / "state.json")
    require(
        digest(path / "state.json") == (path / "state.sha256").read_text().strip(),
        "state digest",
    )
    require(
        state["weights"] == digest(path / "model.safetensors")
        and state["optimizer"] == digest(path / "optimizer.safetensors"),
        "weights or moments changed",
    )
    return state


def yolox_first_batch():
    path = OUTPUT / "yolox-mosaic-batched/8"
    state = run_state(path)
    config = state["config"]
    log = rows(path / "training.jsonl")
    require(
        config["device"] == "metal" and config["effective_batch"] == 8
        and config["concurrent_images"] == 8 and config["mosaic_from"] == 0
        and config["augmentation"]["enabled"] and state["valid_samples"] == 8
        and state["updates"] == 1 and state["exposures"] == len(log) == 8,
        "first simultaneous Metal update is missing",
    )
    for i, row in enumerate(log):
        sources = row["mosaic_sources"]
        require(
            row["exposure"] == i + 1 and row["batch_inputs"] == 8
            and row["optimizer_steps"] == int(i == 7)
            and (len(sources) == 4 if i % 2 == 0 else sources is None)
            and math.isfinite(row["loss"]), "invalid batched YOLOX trace",
        )
    require(log[-1]["gradient_norm"] > 0, "missing batched gradient")
    initial = OUTPUT / "yolox-s-42.safetensors"
    require(digest(initial) == config["initial_yolox_sha256"], "YOLOX initializer changed")

    def convolution_weights(file):
        with file.open("rb") as stream:
            header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
            payload = stream.read()
        return {
            key: payload[slice(*entry["data_offsets"])]
            for key, entry in header.items() if key.endswith(".conv.weight")
        }

    before = convolution_weights(initial)
    after = convolution_weights(path / "model.safetensors")
    require(before.keys() == after.keys(), "YOLOX tensor keys changed")
    changed = sum(before[key] != after[key] for key in before)
    require(changed > 0, "YOLOX convolution weights did not change")
    predictions = path / "development-boxes.jsonl"
    receipt = load(path / "development.json")
    require(receipt["score"] == verify_predictions(predictions, dev_truth(), state["weights"])
            and receipt["predictions"] == digest(predictions) and receipt["weights"] == state["weights"],
            "YOLOX first-batch development receipt differs")
    return dict(weights=state["weights"], state=digest(path / "state.json"),
                trace=digest(path / "training.jsonl"), development=digest(path / "development.json"),
                changed_convolutions=changed, convolutions=len(before), score=receipt["score"],
                metal_allocated_bytes=max(r["device_allocated_bytes"] for r in log))


def tensor_spec(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        require(size < 100_000, "bad detector header")
        header = json.loads(f.read(size))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


def verify_rasters(split, records):
    from PIL import Image
    from prepare_bbox_repair_splits import signature

    manifest = rows(OUTPUT / (split + "-inputs.jsonl"))
    require(len(manifest) == len(records), "input count mismatch")
    truth = {r["id"]: r for r in records}
    for input_row in manifest:
        require(set(input_row) == {"id", "image"}, "input includes private fields")
        r = truth.pop(input_row["id"])
        path = Path(input_row["image"])
        if not path.is_file():
            path = OUTPUT / "evaluation-rasters" / r["source_sha256"]
        require(digest(path) == r["source_sha256"], "source image changed")
        with Image.open(path) as im:
            require(
                list(im.size) == [r["width"], r["height"]], "source dimensions differ"
            )
            rgb, ratio, bits = signature(im.convert("RGB"))
        require(
            rgb == r["rgb_sha256"]
            and ratio == r["aspect"]
            and f"{bits:016x}" == r["dhash"],
            "source pixel fingerprint differs",
        )
    require(not truth, "missing source raster")


def verify_controls(truth):
    import importlib.util
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, str(PROJECT / "scripts/test_bbox_replay.py")], check=True
    )
    archived = load(PUBLIC / "historical.json")
    for condition in ("B", "C"):
        for seed in PLAN["seeds"]:
            arm = f"{condition}-{seed}"
            path = OUTPUT / "historical" / (arm + ".jsonl")
            weight = digest(CACHE / "runs" / arm / "10000/model.safetensors")
            require(
                archived[arm]["weights"] == weight, "previous model fingerprint differs"
            )
            verify_measurement(path, truth, weight, archived[arm])
    from run_bbox_repair import CLI, DETECT

    runtime = load(PUBLIC / "runtime.json")
    require(
        runtime["cli_sha256"] == digest(CLI)
        and runtime["predictor_sha256"] == digest(DETECT)
        and runtime["grouped_sha256"]
        == digest(OUTPUT / "ranking-bin/bbox_standalone")
        and runtime["cargo_lock"] == digest(PROJECT / "Cargo.lock"),
        "experiment binary or dependency fingerprint differs",
    )

    if importlib.util.find_spec("pyarrow"):
        from verify_bbox_repair_sources import verify

        verify()
    else:
        import subprocess

        subprocess.run(
            [
                "uv",
                "run",
                "--offline",
                "--no-project",
                "--with",
                "pyarrow",
                "python",
                str(PROJECT / "scripts/verify_bbox_repair_sources.py"),
            ],
            check=True,
        )
    records = load(PUBLIC / "controls.json")
    require(len(records) == 4, "missing batch or capacity controls")
    for v in records:
        path = OUTPUT / v["name"]
        state = run_state(path)
        spec = tensor_spec(path / "model.safetensors")
        parameters = sum(math.prod(shape) for shape in spec.values())
        expected = 1920 if v["capacity"] == "compact" else 46080
        require(parameters == expected, "capacity mismatch")
        initial = OUTPUT / f"initial-{v['capacity']}-42.safetensors"
        require(
            spec == tensor_spec(initial) and digest(initial) != state["weights"],
            "model weights did not change",
        )
        require(
            state["updates"] == v["updates"] == v["exposures"] // v["effective_batch"]
            and state["config"]["device"] == v["device"],
            "control update count or device differs",
        )
        require(
            v["score"]
            == verify_predictions(
                path / "development-boxes.jsonl", truth, state["weights"]
            ),
            "capacity control score mismatch",
        )
    from audit_bbox_dense_predictions import audit as dense_audit

    dense = load(PUBLIC / "dense-localization.json")
    for epoch in (1, 2, 3):
        name = f"wide-D-42-epoch{epoch}"
        require(
            dense[name] == dense_audit(OUTPUT / name / "development-boxes.jsonl"),
            "dense localization diagnosis differs",
        )
    capacities = load(PUBLIC / "capacity.json")
    require([r["seed"] for r in capacities] == PLAN["seeds"], "capacity seeds differ")
    for row in capacities:
        configs = []
        for index, (arch, params) in enumerate((("compact", 1920), ("wide", 46080))):
            run = OUTPUT / f"{arch}-C-{row['seed']}-epoch1"
            state = run_state(run)
            configs.append(state["config"])
            require(
                sum(
                    math.prod(v)
                    for v in tensor_spec(run / "model.safetensors").values()
                )
                == params
                and state["updates"] == row["updates"][index]
                and state["weights"] == row[f"{arch}_weights"]
                and verify_predictions(
                    run / "development-boxes.jsonl", truth, state["weights"]
                )
                == row[arch],
                "capacity evidence differs",
            )
        for key in (
            "dataset",
            "device",
            "effective_batch",
            "concurrent_images",
            "order_seed",
            "schedule_exposures",
            "warmup",
            "learning_rate",
            "augmentation",
            "image_fingerprint",
        ):
            require(
                configs[0][key] == configs[1][key], f"capacity control changed {key}"
            )
    from audit_bbox_proposal_sources import audit as audit_sources

    for name in ("frozen-C-87-new-proposals", "anchor-C-17-epoch2"):
        require(
            load(PUBLIC / "proposal-sources.json")[name] == audit_sources(name),
            "proposal source recount differs",
        )
    grouped = load(PUBLIC / "grouped-ranking.json")
    names = {"frozen-C-87"} | {f"anchor-C-{seed}-epoch1" for seed in PLAN["seeds"]}
    require(set(grouped) == names, "missing ranking comparison")
    for name, result in grouped.items():
        if name == "frozen-C-87":
            weight = digest(CACHE / "runs/C-87/10000/model.safetensors")
            before = load(PUBLIC / "frozen-C-87-new-proposals-stages.json")["counts"][
                "all"
            ]["top48"] / len(truth)
        else:
            weight = run_state(OUTPUT / name)["weights"]
            before = verify_predictions(
                OUTPUT / name / "development-boxes.jsonl", truth, weight
            )["recall48"]
        path = OUTPUT / ("grouped-" + name + ".jsonl")
        require(
            result["weights"] == weight
            and result["predictions"] == digest(path)
            and result["predictor"]
            == digest(OUTPUT / "ranking-bin/bbox_standalone")
            and result["before_recall48"] == before
            and result["after"] == verify_predictions(path, truth, weight),
            "source quota comparison differs",
        )
    baseline = next((CACHE / "reference/initial").glob("*.safetensors"))
    require(
        sum(math.prod(v) for v in tensor_spec(baseline).values()) == 29861,
        "original anchor dimensions",
    )
    from bbox_repair_overfit import audit as overfit_audit

    require(
        load(PUBLIC / "overfit.json") == overfit_audit(),
        "real pilot prediction mismatch",
    )
    from audit_bbox_transforms import audit as transform_audit

    for name, cohort in (
        ("anchor-C-17-epoch1", "C"),
        ("wide-D-42-epoch1", "D"),
        ("anchor-paired-supervision", "C"),
    ):
        recount = transform_audit(OUTPUT / name, OUTPUT / (cohort + ".json"))
        require(
            load(PUBLIC / "augmentation-audit.json")[name] == recount
            and not recount.get("eligible_but_unused", 0),
            "augmentation telemetry differs",
        )
    from bbox_repair_supervision import measure

    require(load(PUBLIC / "supervision.json") == measure(), "label statistics differ")
    stages = load(PUBLIC / "postprocessing.json")
    require(
        stages["sha256"] == digest(OUTPUT / "C-87-stages.jsonl.gz"),
        "trace digest mismatch",
    )
    for arch in ("anchor", "wide"):
        for rate in PLAN["pilot_learning_rates"]:
            path = OUTPUT / f"{arch}-probe-{rate}"
            state = run_state(path)
            require(
                state["config"]["learning_rate"] == rate and state["updates"] == 16,
                "pilot rate or updates differ",
            )
            require(
                verify_predictions(
                    path / "development-boxes.jsonl", truth, state["weights"]
                )
                == load(path / "development.json")["score"],
                "pilot score differs",
            )


def check_epoch(path, arch, size, seed, epoch, previous, dataset, truth):
    state = run_state(path)
    config = state["config"]
    require(
        config["seed"] == seed
        and config["effective_batch"] == 8
        and config["concurrent_images"] == 1
        and config["dataset"] == digest(dataset),
        "wrong training configuration",
    )
    require(
        config["device"] in ("metal", "cuda")
        or "cpu" in config["device_reason"].lower(),
        "missing device evidence",
    )
    expected_shape = (
        tensor_spec(OUTPUT / f"initial-wide-{seed}.safetensors")
        if arch == "wide"
        else tensor_spec(next((CACHE / "reference/initial").glob("*.safetensors")))
    )
    require(
        tensor_spec(path / "model.safetensors") == expected_shape,
        "architecture changed",
    )
    require(
        config["schedule_exposures"] == size * 5
        and config["warmup"] == 200
        and config["order_seed"] == seed
        and config["memory_mib"] == 4096,
        "schedule or resource limits differ",
    )
    choices = []
    for rate in PLAN["pilot_learning_rates"]:
        measured = load(OUTPUT / f"{arch}-probe-{rate}" / "development.json")["score"]
        choices.append(
            (measured["recall48"], measured["mean_best_iou"], -measured["p95_ms"], rate)
        )
    require(
        config["learning_rate"] == max(choices)[-1],
        "learning rate differs from development selection",
    )
    command = load(path.with_name(path.name + "-command.json"))
    require(
        command[1:3] == ["screen_bbox", "experiment-train"]
        and all(
            arg not in command
            for arg in (
                "--model",
                "--model-dir",
                "--instruction",
                "--ocr",
                "--selector",
            )
        ),
        "non-detector training invocation",
    )
    records = rows(path / "training.jsonl")
    require(
        len(records) == size and state["exposures"] == size * epoch, "incomplete epoch"
    )
    require(
        sorted(r["index"] for r in records) == list(range(size)),
        "epoch order missing screens",
    )
    labels_per_screen = [len(row["boxes"]) for row in load(dataset)["images"]]
    base = previous["updates"] if previous else 0
    updates = base
    for i, r in enumerate(records):
        require(r["exposure"] == (epoch - 1) * size + i + 1, "cursor mismatch")
        warmup = math.ceil(config["warmup"] / config["effective_batch"])
        budget = math.ceil(config["schedule_exposures"] / config["effective_batch"])
        factor = (
            (updates + 1) / warmup
            if updates < warmup
            else 0.5
            * (1 + math.cos(math.pi * (updates - warmup) / max(1, budget - warmup)))
        )
        require(
            math.isclose(
                r["learning_rate"],
                factor * config["learning_rate"],
                rel_tol=1e-9,
                abs_tol=1e-15,
            ),
            "learning rate diverges from optimizer steps",
        )
        if r["gradient_norm"] is not None:
            require(
                (i + 1) % 8 == 0
                and math.isfinite(r["gradient_norm"])
                and r["gradient_norm"] >= 0,
                "invalid update",
            )
            updates += 1
        if r["loss"] is not None:
            outcomes = r["label_outcomes"]
            require(
                len(outcomes) == labels_per_screen[r["index"]]
                and all(
                    v in ("loss", "outside", "clipped", "unmatched") for v in outcomes
                )
                and outcomes.count("loss") <= r["positives"]
                and bool(outcomes.count("loss")) == bool(r["positives"]),
                "source label loss attribution differs",
            )
        if r.get("optimizer_steps") is not None:
            require(r["optimizer_steps"] == updates, "logged step differs")
        require(
            (r["loss"] is None) == (r["skip_reason"] is not None),
            "skip reason mismatch",
        )
        if r["loss"] is not None:
            require(
                math.isclose(
                    r["loss"],
                    r["classification"] + r["regression"],
                    rel_tol=2e-5,
                    abs_tol=1e-7,
                ),
                "loss decomposition",
            )
    require(state["updates"] == updates > base, "optimizer did not advance")
    if previous:
        require(
            state["weights"] != previous["weights"]
            and state["optimizer"] != previous["optimizer"],
            "unchanged learned tensors",
        )
    receipt = load(path / "development.json")
    for key, file in (
        ("weights", "model.safetensors"),
        ("predictions", "development-boxes.jsonl"),
        ("log", "training.jsonl"),
        ("state", "state.json"),
    ):
        require(receipt[key] == digest(path / file), f"receipt mismatch: {key}")
    measured = verify_predictions(
        path / "development-boxes.jsonl", truth, state["weights"]
    )
    require(measured == receipt["score"], "development score differs")
    return state, measured


def collect():
    locks()
    truth = dev_truth()
    verify_controls(truth)
    measurements = {}
    for arch in ("anchor", "wide"):
        for cohort, size in (("C", 2000), ("D", 10000)):
            for seed in PLAN["seeds"]:
                previous = None
                best = -1.0
                stale = 0
                for epoch in range(1, PLAN["maximum_epochs"] + 1):
                    path = OUTPUT / f"{arch}-{cohort}-{seed}-epoch{epoch}"
                    require(path.is_dir(), f"missing epoch: {path.name}")
                    previous, result = check_epoch(
                        path,
                        arch,
                        size,
                        seed,
                        epoch,
                        previous,
                        OUTPUT / f"{cohort}.json",
                        truth,
                    )
                    measurements[(arch, cohort, seed, epoch)] = result
                    if result["recall48"] >= best + PLAN["minimum_improvement"] - 1e-12:
                        best = result["recall48"]
                        stale = 0
                    else:
                        stale += 1
                    if stale >= PLAN["patience_epochs"]:
                        break
    return measurements


def select(measurements):
    choices = []
    for arch in ("anchor", "wide"):
        for epoch in range(1, 6):
            keys = [(arch, "D", seed, epoch) for seed in PLAN["seeds"]]
            if not all(k in measurements for k in keys):
                continue
            metrics = [
                statistics.mean(measurements[k][m] for k in keys)
                for m in ("recall48", "mean_best_iou", "p95_ms")
            ]
            choices.append((metrics[0], metrics[1], -metrics[2], arch, epoch))
    require(choices, "missing three-seed comparison")
    _, _, _, arch, epoch = max(choices)
    return OUTPUT / f"{arch}-D-42-epoch{epoch}"


def evaluation():
    locks()
    ext = rows(PUBLIC / "extension-truth.jsonl")
    hold = rows(PUBLIC / "holdout-truth.jsonl")
    require(ext and hold, "missing independent cohort")
    old = sum(
        (rows(REPORT / (s + "-identities.jsonl")) for s in ("train", "dev", "test")), []
    )
    verify_rasters("extension", ext)
    verify_rasters("holdout", hold)
    check_split(ext, old)
    check_split(
        hold,
        old + ext,
        json.loads(
            gzip.decompress((REPORT / "historical-inventory.json.gz").read_bytes())
        ),
    )
    locked = load(PUBLIC / "model-lock.json")
    verified = collect()
    winner = select(verified)
    from finish_bbox_repair import ranking_choice

    predictor, ranking = ranking_choice(winner)
    require(
        locked["ranking"] == ranking and locked["predictor"] == digest(predictor),
        "locked ranking differs from the fixed three-seed comparison",
    )
    publication = load(PUBLIC / "development.json")
    require(
        locked["development"] == digest(PUBLIC / "development.json")
        and locked["split_lock"] == digest(PUBLIC / "split-lock.json")
        and len(publication) == len(verified),
        "published development lock mismatch",
    )
    checked = set()
    for row in publication:
        key = tuple(row[k] for k in ("arch", "cohort", "seed", "epoch"))
        require(
            key in verified and key not in checked and row["score"] == verified[key],
            "published three-seed comparison differs",
        )
        checked.add(key)
        arch, cohort, seed, epoch = key
        receipt = load(
            OUTPUT / f"{arch}-{cohort}-{seed}-epoch{epoch}" / "development.json"
        )
        require(
            all(row[k] == v for k, v in receipt.items()), "published receipt differs"
        )
    require(
        locked["candidate"] == winner.name
        and locked["weights"] == digest(winner / "model.safetensors"),
        "model selection mismatch",
    )
    from finish_bbox_repair import BASELINE, LEGACY

    require(
        locked["baseline_weights"] == digest(BASELINE)
        and locked["baseline_predictor"] == digest(LEGACY),
        "baseline differs from frozen C-87",
    )
    require(
        load(OUTPUT / "comparison/holdout-run.json") == {
            "lock": digest(PUBLIC / "model-lock.json"),
            "inputs": digest(OUTPUT / "holdout-inputs.jsonl"),
            "truth": digest(PUBLIC / "holdout-truth.jsonl"),
        },
        "holdout run differs from locked comparison",
    )
    measurements = load(PUBLIC / "comparison.json")
    for cohort, truth in (
        ("development", dev_truth()),
        ("extension", ext),
        ("holdout", hold),
    ):
        for variant, weight in (
            ("candidate", locked["weights"]),
            ("baseline", locked["baseline_weights"]),
        ):
            directory = OUTPUT / "comparison"
            path = directory / (variant + "-" + cohort + ".jsonl")
            rec = measurements[cohort][variant]
            verify_measurement(path, truth, weight, rec)
        from finish_bbox_repair import paired_interval

        groups = {
            v["id"]: v["cluster"] if cohort == "development" else v["site"]
            for v in truth
        }
        pair = paired_interval(
            directory / ("baseline-" + cohort + ".jsonl"),
            directory / ("candidate-" + cohort + ".jsonl"),
            truth,
            groups,
        )
        require(
            measurements[cohort]["paired"] == pair,
            "paired improvement or interval differs",
        )


def negatives():
    entry = dict(
        id="A",
        source_id="A",
        site="site-A",
        rgb_sha256="A",
        source_sha256="A",
        aspect=1.5,
        dhash="0000000000000000",
    )
    for key in ("source_id", "site", "rgb_sha256", "source_sha256", "dhash"):
        other = {
            **entry,
            **{
                k: "B"
                for k in ("id", "source_id", "site", "rgb_sha256", "source_sha256")
            },
            "dhash": "ffffffffffffffff",
        }
        other[key] = entry[key]
        try:
            check_split([other], [entry])
        except ValueError:
            continue
        raise AssertionError("accepted overlap in " + key)
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "rows.jsonl"
        truth = [
            dict(
                id="a",
                source_sha256="im",
                width=10,
                height=10,
                bbox=[0, 0, 1, 1],
                bbox_px=[0, 0, 10, 10],
                visual_type="icon",
            )
        ]
        row = dict(
            id="a",
            checkpoint="w",
            image_sha256="im",
            boxes=[dict(bbox=[0, 0, 1000, 1000], confidence=0.8)],
            detector_ms=1,
            rss_bytes=1,
        )
        path.write_text(json.dumps(row) + "\n")
        require(verify_predictions(path, truth, "w")["recall48"] == 1, "scorer sanity")
        measured = verify_predictions(path, truth, "w")
        for field in (
            "recall48",
            "float_center_hit",
            "mean_best_iou",
            "peak_rss_bytes",
        ):
            forged = {**measured, field: measured[field] + 1}
            try:
                verify_measurement(
                    path, truth, "w", {"sha256": digest(path), "score": forged}
                )
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted false {field}")
        from run_bbox_repair import DETECT
        import subprocess

        for prohibited in (
            "instruction",
            "bbox",
            "dom",
            "ocr",
            "accessibility_tree",
            "selector",
        ):
            inputs = Path(d) / "inputs.jsonl"
            dest = Path(d) / "forbidden.jsonl"
            inputs.write_text(
                json.dumps(
                    {"id": "s", "image": "screen.png", prohibited: "unavailable"}
                )
                + "\n"
            )
            attempt = subprocess.run(
                [
                    DETECT,
                    "--checkpoint",
                    OUTPUT / "initial-compact-42.safetensors",
                    "--inputs",
                    inputs,
                    "--output",
                    dest,
                    "--device",
                    "cpu",
                ],
                capture_output=True,
            )
            require(
                attempt.returncode != 0
                and b"unknown field" in attempt.stderr
                and not dest.exists(),
                "evaluator accepted a forbidden input",
            )
        for bad in (
            [],
            [row, row],
            [dict(row, instruction="answer")],
            [dict(row, checkpoint="bad")],
            [dict(row, image_sha256="bad")],
            [dict(row, boxes=row["boxes"] * 49)],
        ):
            path.write_text("".join(json.dumps(r) + "\n" for r in bad))
            try:
                verify_predictions(path, truth, "w")
            except ValueError:
                continue
            raise AssertionError("accepted corrupted predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["training", "evaluation", "report", "negative-tests"]
    )
    stage = parser.parse_args().stage
    if stage == "negative-tests":
        negatives()
    elif stage == "training":
        require(yolox_first_batch() == load(PUBLIC / "yolox-first-batch.json"), "YOLOX evidence differs")
        collect()
    elif stage == "evaluation":
        evaluation()
    else:
        evaluation()
        from finish_bbox_repair import render

        text = render()
        require(
            (PUBLIC / "README.md").read_text() == text, "published measurements differ"
        )
        require(
            text in (PROJECT / "README.md").read_text(), "README measurements differ"
        )
    print(stage, "passed")


if __name__ == "__main__":
    main()
