"""Reconcile exposure logs and serialized training state before reporting results."""

import hashlib
import json
import math
import re
import struct

from wcd90_paths import recorded_path
from bbox_frozen import checked_bytes


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_segment(directory, receipt, config, cursor, updates, screen_count):
    state = json.loads(checked_bytes(directory / "state.json", receipt["state_sha256"]))
    require(state["config"] == config, "training configuration changed")
    for key, filename in [("weights", "model.safetensors"), ("optimizer", "optimizer.safetensors")]:
        checked_bytes(directory / filename, state[key])
    data = checked_bytes(directory / "training.jsonl", receipt["log_sha256"])
    order = []
    indices = []
    for line in data.splitlines():
        row = json.loads(line)
        pos = cursor % screen_count
        if not order or pos == 0:
            epoch = cursor // screen_count
            order = sorted(
                range(screen_count),
                key=lambda i: hashlib.sha256(
                    f"{config.get('order_seed', config['seed'])}/{epoch}/{i}".encode("ascii")
                ).digest(),
            )
        cursor += 1
        require(row["exposure"] == cursor and row["index"] == order[pos], "wrong exposure or sample")
        require(math.isfinite(row["elapsed_ms"]) and row["elapsed_ms"] > 0, "invalid duration")
        if "learning_rate" in row:
            lr = config["learning_rate"]
            total = config.get("schedule_exposures")
            step = cursor - 1
            warm = config.get("warmup", 0)
            if total is not None:
                lr *= (
                    cursor / warm
                    if step < warm
                    else (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2
                )
            require(
                math.isclose(row["learning_rate"], lr, rel_tol=1e-10, abs_tol=1e-15),
                "wrong learning rate",
            )
        if "loss" in row:
            if row["positives"] < 0 or row["background"] < 0:
                raise ValueError("invalid supervision count")
            if row["loss"] is not None:
                require(
                    row["positives"] + row["background"] > 0
                    and math.isclose(
                        row["classification"] + row["regression"],
                        row["loss"],
                        rel_tol=2e-6,
                        abs_tol=1e-7,
                    ),
                    "loss components do not reconcile",
                )
            else:
                require(
                    row["positives"] == row["background"] == 0 and bool(row["skip_reason"]),
                    "missing skip reason",
                )
        measurement = row["loss_gradient_norm"]
        if measurement is not None:
            require(
                len(measurement) == 2 and all(math.isfinite(v) and v >= 0 for v in measurement),
                "nonfinite loss or gradient",
            )
        if row.get("gradient_norm") is not None or (
            "gradient_norm" not in row and measurement is not None
        ):
            updates += 1
        indices.append(row["index"])
    require(
        cursor == state["exposures"] and updates == state["updates"],
        "incorrect update or exposure count",
    )
    if "next_sample" in state:
        epoch, pos = divmod(cursor, screen_count)
        seed = config["order_seed"]
        order = sorted(
            range(screen_count), key=lambda i: hashlib.sha256(f"{seed}/{epoch}/{i}".encode()).digest()
        )
        require(
            (state["epoch"], state["position"], state["next_sample"]) == (epoch, pos, order[pos]),
            "checkpoint next sample differs from frozen permutation",
        )
    return cursor, updates, indices


def monitored_samples(rows):
    return [
        {k: r[k] for k in ("exposure", "rss_bytes", "peak_rss_bytes", "device_allocated_bytes")}
        for r in rows
        if r["exposure"] in (1, 128, 256, 384, 512)
    ]


def verify_pilot(report):
    receipt = read(report / "pilot.json")
    root = recorded_path(receipt["archive"])
    config = receipt["config"]
    dataset = json.loads(checked_bytes(root / "pilot/dataset.json", config["dataset"]))
    require(len(dataset["images"]) == 512, "pilot must contain 512 screens")
    seen = []
    cursor = updates = 0
    for segment in receipt["segments"]:
        cursor, updates, indices = verify_segment(
            root / segment["path"], segment, config, cursor, updates, 512
        )
        seen.extend(indices)
    require(cursor == 512 and len(set(seen)) == 512 and updates > 0, "pilot coverage incomplete")
    checked_bytes(root / "runs/sicu-pilot", receipt["binary_sha256"])
    sources = [
        json.loads(line)
        for line in checked_bytes(
            root / "pilot/sources.jsonl", receipt["source_manifest_sha256"]
        ).splitlines()
    ]
    require(len(sources) == len({s["rgb_sha256"] for s in sources}) == 512, "repeated pilot pixels")
    for image, source in zip(dataset["images"], sources):
        checked_bytes(root / "pilot" / image["image"], source["png_sha256"])
    for key, device in [("continuous", "cpu"), ("metal", "metal")]:
        segment = receipt[key]
        directory = root / segment["path"]
        n, u, indices = verify_segment(directory, segment, dict(config, device=device), 0, 0, 512)
        require((n, u, indices) == (cursor, updates, seen), "replay exposure sequence changed")
        if key == "continuous":
            require(
                read(directory / "state.json")
                == read(root / receipt["segments"][-1]["path"] / "state.json"),
                "continuous and resumed CPU training diverged",
            )
    for run, metrics in receipt["timing"].items():
        text = checked_bytes(root / "runs" / (run + ".time"), metrics["time_sha256"]).decode()
        require(
            metrics["wall_seconds"] == float(re.search(r"([\d.]+) real", text)[1])
            and metrics["max_rss_bytes"] == int(re.search(r"(\d+)  maximum resident", text)[1]),
            "timing mismatch",
        )
    for name, digest in receipt["prediction_sha256"].items():
        prediction = json.loads(checked_bytes(root / "runs" / (name + "-prediction.json"), digest))
        require(
            prediction["detector_checkpoint"] == read(root / "runs" / name / "state.json")["weights"]
            and prediction["candidates"],
            "model reload prediction mismatch",
        )
    require(
        receipt["prediction_sha256"]["cpu-continuous"] == receipt["prediction_sha256"]["pilot-512"],
        "resumed model predicts differently",
    )
    layers = {}
    for name, file in [("before", "initial.safetensors"), ("after", "pilot-512/model.safetensors")]:
        raw = (root / "runs" / file).read_bytes()
        offset = 8 + struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:offset])
        layers[name] = {
            key: hashlib.sha256(raw[offset + a : offset + b]).hexdigest()
            for key, tensor in header.items()
            for a, b in [tensor["data_offsets"]]
        }
    require(
        layers == receipt["layer_hashes"]
        and all(
            layers["before"][k] != layers["after"][k] for k in ("dense_v1.stride4", "dense_v1.head")
        ),
        "required pilot layers did not update",
    )
    monitored = read(report / "pilot-monitor.json")
    checked_bytes(root / "runs/sicu-monitored", monitored["binary_sha256"])
    for device in ("cpu", "metal"):
        segment = monitored[device]
        directory = root / segment["path"]
        state = read(directory / "state.json")
        end, steps, replay = verify_segment(directory, segment, state["config"], 0, 0, 512)
        require(
            state["config"]["dataset"] == config["dataset"]
            and state["config"]["device"] == device
            and (end, steps, replay) == (cursor, updates, seen),
            "monitored pilot coverage changed",
        )
        measured = list(map(json.loads, (directory / "training.jsonl").read_bytes().splitlines()))
        require(monitored_samples(measured) == segment["samples"], "monitored memory samples changed")
        require(
            all(
                r["peak_rss_bytes"] >= r["rss_bytes"] > 0
                and (device == "cpu" or r["device_allocated_bytes"] > 0)
                for r in measured
            ),
            "missing process or device memory",
        )
    cpu = read(root / monitored["cpu"]["path"] / "state.json")
    n = u = 0
    for segment in monitored["resume"]:
        directory = root / segment["path"]
        n, u, _ = verify_segment(directory, segment, cpu["config"], n, u, 512)
    require(
        (n, u) == (512, updates) and read(directory / "state.json") == cpu, "monitored resume diverged"
    )
    predictions = monitored["prediction_sha256"]
    require(
        set(predictions) == {"monitored-cpu", "monitored-resume-512", "monitored-metal"},
        "missing monitored device prediction",
    )
    for name, expected in predictions.items():
        result = json.loads(checked_bytes(root / "runs" / (name + "-prediction.json"), expected))
        require(
            result["detector_checkpoint"] == read(root / "runs" / name / "state.json")["weights"]
            and len(result["candidates"]) > 0,
            "invalid monitored pilot prediction",
        )
    require(
        predictions["monitored-cpu"] == predictions["monitored-resume-512"],
        "monitored reloaded CPU output changed",
    )
    return {"screens": cursor, "updates": updates}


def choose_representatives(runs):
    expected = {(arm, seed) for arm in "ABCDE" for seed in (17, 42, 87)}
    keyed = {(r["condition"], r["seed"]): r for r in runs}
    require(
        len(runs) == 15 and keyed.keys() == expected, "expected all 15 distinct condition/seed pairs"
    )
    representatives = []
    for arm in "ABCDE":
        group = [keyed[arm, seed] for seed in (17, 42, 87)]
        median_hits = sorted(r["hits"] for r in group)[1]
        middle = min(
            (r for r in group if r["hits"] == median_hits), key=lambda r: (r["p95_ms"], r["seed"])
        )
        representatives.append(middle)
    winner = min(representatives, key=lambda r: (-r["hits"], r["p95_ms"], r["condition"]))
    return [r["seed"] for r in representatives], [winner["condition"], winner["seed"]]


def verify_training(report):
    receipt = read(report / "training.json")
    root = recorded_path(receipt["archive"])
    runs = []
    total = 0
    checked_bytes(root / receipt["binary_path"], receipt["binary_sha256"])
    plan = read(report / "plan.json")
    budget = plan["secondary_budget"]
    for run in [*receipt["runs"], receipt["secondary"]]:
        eligible = run is not receipt["secondary"]
        target = 10000 if eligible else budget["exposures"]
        if not eligible:
            require(
                (run["condition"], run["seed"]) == (budget["condition"], budget["seed"]),
                "wrong convergence control",
            )
        from bbox_training_summary import summarize, development

        summary = summarize(root, run)
        require(summary == run["log_summary"], "training summary differs from raw measurements")
        if run["condition"] in "CD":
            require(
                summary["background_anchors_or_cells"] > 0, "reviewed backgrounds never reached the loss"
            )
        if run["condition"] in "AB":
            require(summary["background_anchors_or_cells"] == 0, "unexpected negative supervision")
        condition = run["condition"]
        config = run["config"]
        settings = plan["primary_training_settings"]
        for key, value in [
            ("threads", settings["threads"]),
            ("device", settings["device"]),
            ("dtype", "F32"),
            ("effective_batch", settings["accumulation"] * settings["micro_batch"]),
            ("memory_mib", settings["memory_mib"]),
            ("warmup", settings["warmup"]),
            ("learning_rate", settings["learning_rate"]),
            ("order_seed", run["seed"]),
        ]:
            require(config[key] == value, f"changed training control: {key}")
        frozen = read(report / "data-lock.json")
        cohort = "D" if condition == "E" else condition
        require(config["dataset"] == frozen["training_inputs"][cohort], "wrong training cohort")
        initial = "b9089d92dfb69b8c0c303bd49a3c63ef086a01fda0124a07a42e5e15dc18fc3a"
        require(
            config.get("initial_anchor_sha256") == (None if condition == "E" else initial),
            "initialization changed",
        )
        count = 2000 if condition in ("A", "B", "C") else 10000
        dataset = json.loads(checked_bytes(root / run["dataset_path"], run["config"]["dataset"]))
        require(len(dataset["images"]) == count, "incorrect screen budget")
        cursor = updates = 0
        best_recall = None
        for boundary, segment in enumerate(run["segments"], 1):
            cursor, updates, _ = verify_segment(
                root / segment["path"], segment, run["config"], cursor, updates, count
            )
            dev = root / segment["path"]
            prediction_file = dev.parent / f"dev-{cursor}" / "predictions.jsonl"
            measured = [
                json.loads(line)
                for line in checked_bytes(prediction_file, segment["development_sha256"]).splitlines()
            ]
            require(
                len(measured) == 300
                and len({r["id"] for r in measured}) == 300
                and all(r["model_sha256"] == read(dev / "state.json")["weights"] for r in measured),
                "incomplete interval validation",
            )
            if cursor < target:
                from bbox_frozen import indexed
                from bbox_interval import count as center_hits

                dev_lock = read(report / "development-lock.json")
                truths = indexed(checked_bytes(report / "dev-truth.jsonl", dev_lock["truth_sha256"]))
                observed = {r["id"]: r for r in measured}
                require(
                    segment["center_hits"]
                    == center_hits(observed, truths, read(dev / "state.json")["weights"]),
                    "interval recall differs from proposals",
                )
            validation = json.loads(checked_bytes(dev / "validation.json", segment["validation_sha256"]))
            require(
                validation["state_sha256"] == segment["state_sha256"]
                and validation["rows_sha256"] == segment["development_sha256"]
                and validation["exposure"] == cursor,
                "validation state differs from checkpoint",
            )
            if cursor < target:
                metric = segment["center_hits"]
                if best_recall is None or metric > best_recall["center_hits"]:
                    best_recall = dict(
                        exposure=cursor, center_hits=metric, weights=read(dev / "state.json")["weights"]
                    )
            require(
                validation["best_intermediate_recall"] == best_recall, "best validation record changed"
            )
            require(cursor == 2000 * boundary, "missing validation boundary")
        require(
            cursor == target and updates > 0 and run["config"]["schedule_exposures"] == target,
            "incomplete training",
        )
        require(run["seed"] == run["config"]["seed"], "seed mismatch")
        if eligible:
            total += cursor
        frozen = read(report / "data-lock.json")
        truth = [
            json.loads(line)
            for line in checked_bytes(
                report / "dev-truth.jsonl", frozen["dev_truth_sha256"]
            ).splitlines()
        ]
        rows = [
            json.loads(line)
            for line in checked_bytes(
                report / run["development_path"], run["development_sha256"]
            ).splitlines()
        ]
        require(len(rows) == len(truth) == 300, "incomplete development measurements")
        hits, times = 0, []
        for row, item in zip(rows, truth):
            require(row["id"] == item["id"], "development ID mismatch")
            require(
                row["model_sha256"]
                == read(root / run["segments"][-1]["path"] / "state.json")["weights"],
                "development model mismatch",
            )
            x1, y1, x2, y2 = item["bbox_px"]
            point = row["click_px"]
            hits += bool(
                row["candidates"]
                and not row["error"]
                and point is not None
                and x1 <= point[0] <= x2
                and y1 <= point[1] <= y2
            )
            times.append(row["elapsed_ms"])
        require(all(math.isfinite(v) and v >= 0 for v in times), "invalid development timing")
        require(
            run["hits"] == hits and run["p95_ms"] == sorted(times)[284],
            "invalid development measurement",
        )
        if eligible:
            runs.append(
                dict(condition=condition, seed=run["seed"], hits=hits, p95_ms=sorted(times)[284])
            )
    require(development(runs) == receipt["development"], "incorrect across-seed statistics")
    representatives, winner = choose_representatives(runs)
    require(
        total == 150000
        and representatives == receipt["representatives"]
        and winner == receipt["winner"],
        "reported selection differs from observed development outcomes",
    )
    return dict(exposures=total, representatives=representatives, winner=winner)
