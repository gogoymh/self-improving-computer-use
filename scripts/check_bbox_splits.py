"""Reject any cross-split edge, including indirect leakage through a third screen."""

import gzip
import json
from pathlib import Path

import math
import re
from collections import defaultdict

from wcd90_paths import recorded_path
from bbox_frozen import checked_bytes


def audit(rows):
    exact = {}
    bands = defaultdict(list)
    counts = defaultdict(int)
    for row in rows:
        split = row["split"]
        if split not in ("history", "train", "dev", "test"):
            raise ValueError("unknown split")
        counts[split] += 1
        for field in ("id", "source_sha256", "rgb_sha256", "site", "template"):
            value = row[field]
            if field in ("site", "template") and not value:
                continue
            if not value or ("sha256" in field and not re.fullmatch(r"[a-f0-9]{64}", value)):
                raise ValueError("invalid identity")
            key = (field, value)
            prior = exact.setdefault(key, set())
            if field in ("id", "rgb_sha256", "source_sha256") and split in prior and split != "history":
                raise ValueError("duplicate screen")
            if prior - {split} and ({split} | prior) & {"dev", "test"}:
                raise ValueError(f"cross-split {field}")
            prior.add(split)
        aspect = row["aspect"]
        if not math.isfinite(aspect) or aspect <= 0 or not re.fullmatch(r"[a-f0-9]{16}", row["dhash"]):
            raise ValueError("invalid perceptual identity")
        bits = int(row["dhash"], 16)
        # Seven disjoint bands: at most six flipped bits leave at least one intact.
        keys = [(i, (bits >> (9 * i)) & (1023 if i == 6 else 511)) for i in range(7)]
        for key in keys:
            for other, ratio, old_split in bands[key]:
                if old_split == split or {split, old_split} == {"train", "history"}:
                    continue
                if 0.9 <= aspect / ratio <= 1 / 0.9 and bin(bits ^ other).count("1") <= 6:
                    raise ValueError("cross-split perceptual duplicate")
        for key in keys:
            bands[key].append((bits, aspect, split))
    return dict(counts)


def verify_data(report):
    lock = json.loads((report / "data-lock.json").read_bytes())
    rows = []
    for split in ("train", "dev", "test"):
        data = checked_bytes(report / f"{split}-identities.jsonl", lock["identity_sha256"][split])
        for line in data.splitlines():
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError("identity in wrong file")
            rows.append(row)
    counts = audit(rows)
    if counts != lock["counts"] or counts.get("train") != 10000 or counts.get("dev") != 300:
        raise ValueError("incomplete frozen split")
    if not 0 < lock["power"]["frozen_screens"] <= counts.get("test", 0):
        raise ValueError("incomplete history or power lock")
    from partition_bbox_screens import SimilarityIndex

    history = json.loads(
        gzip.decompress(checked_bytes(report / "historical-inventory.json.gz", lock["history_sha256"]))
    )
    if history["audit"]["historical_manifest_missing"] or not history["ids"] or not history["pixels"]:
        raise ValueError("incomplete historical catalog")
    index = SimilarityIndex()
    ids = set(history["ids"])
    raw = set(history["raw"])
    for key, (ratio, bits) in history["pixels"].items():
        index.add(ratio, bits, key)
    for row in rows:
        if row["split"] == "train":
            continue
        site = row["site"]
        if site and (site in history["sites"] or site.rsplit(".", 1)[0] in history["sites"]):
            raise ValueError("historical website overlap")
        if (
            row["id"] in ids
            or row.get("source_id") in ids
            or row["source_sha256"] in raw
            or row["rgb_sha256"] in history["pixels"]
            or index.matches(row["aspect"], int(row["dhash"], 16))
        ):
            raise ValueError("historical overlap")
    archive = recorded_path(lock["archive"])
    from run_bbox_blind import sha

    from freeze_bbox_data import power_for

    if (
        sha(archive / "test-pool-private.jsonl") != lock["reserve_sha256"]
        or sha(archive / "dev-private.jsonl") != lock["private_dev_sha256"]
    ):
        raise ValueError("pretraining evaluation reserve or development catalog changed")
    if power_for(archive, report, archive / "diagnostics/tuned/predictions.jsonl") != lock["power"]:
        raise ValueError("pretraining power estimate differs from development outcomes")
    final_lock = report / "test-lock.json"
    if final_lock.exists():
        final = json.loads(final_lock.read_bytes())
        arm, seed = final["winner"]
        expected = power_for(archive, report, report / "development" / f"{arm}-{seed}.jsonl")
        if expected != final["power"] or expected["powered"] != final["powered"]:
            raise ValueError("final power estimate differs from selected detector versus Tile")
        reserve = [
            json.loads(s)["id"] for s in (archive / "test-pool-private.jsonl").read_bytes().splitlines()
        ]
        observed = [
            json.loads(s)["id"]
            for s in checked_bytes(report / "inputs.jsonl", final["inputs_sha256"]).splitlines()
        ]
        if observed != reserve[: expected["frozen_screens"]]:
            raise ValueError("wrong final test IDs or ordering")
    source = json.loads((report / "training-source.json").read_bytes())
    if sha(archive / "training/identities.jsonl") != source["identity_sha256"]:
        raise ValueError("training identity inventory changed")
    import subprocess

    label_audit = json.loads(
        subprocess.check_output(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "pyarrow==26.0.1",
                "python",
                str(Path(__file__).with_name("verify_bbox_annotations.py")),
                str(archive),
            ]
        )
    )
    if label_audit != json.loads((report / "native-label-audit.json").read_bytes()):
        raise ValueError("upstream label audit differs from the recorded counts")
    questions = json.loads(
        subprocess.check_output(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "pyarrow==26.0.1",
                "python",
                str(Path(__file__).with_name("verify_bbox_questions.py")),
                str(archive),
            ]
        )
    )
    if sum(questions.values()) != counts["dev"] + counts["test"]:
        raise ValueError("upstream evaluation annotation coverage differs from the frozen splits")
    for shard, expected in source["source_shards"].items():
        if sha(archive / ("screenparse-" + Path(shard).name)) != expected:
            raise ValueError("pinned training shard changed")
    for row in rows:
        if (
            row["split"] == "train"
            and sha(archive / "training" / (row["rgb_sha256"] + ".image")) != row["source_sha256"]
        ):
            raise ValueError("training pixels do not match the pinned source")
    if (
        sha(archive / "showui.parquet")
        != "f1fb300ef9a46a10f4adf7d160b014bfb90c9544d888b24ef0d16513aede13b0"
    ):
        raise ValueError("evaluation annotation archive changed")
    from fetch_bbox_evaluation import SHA

    if sha(archive / "showui-images.tar.gz") != SHA:
        raise ValueError("evaluation image archive changed")
    for split, file in [
        ("dev", "dev-private.jsonl"),
        ("test", "test-pool-private.jsonl"),
    ]:
        expected = {r["id"] for r in rows if r["split"] == split}
        for line in (archive / file).read_bytes().splitlines():
            r = json.loads(line)
            if r["id"] in expected:
                if sha(archive / "evaluation-pool" / (r["id"] + ".png")) != r["png_sha256"]:
                    raise ValueError("evaluation pixels changed")
                expected.remove(r["id"])
        if expected:
            raise ValueError("evaluation images missing")
    datasets = {
        a: json.loads(checked_bytes(archive / "training" / (a + ".json"), lock["training_inputs"][a]))[
            "images"
        ]
        for a in "ABCD"
    }
    if [len(datasets[a]) for a in "ABCD"] != [2000, 2000, 2000, 10000] or datasets["C"] != datasets["D"][
        :2000
    ]:
        raise ValueError("training cohorts are not nested")
    for a, b, c in zip(datasets["A"], datasets["B"], datasets["C"]):
        if (
            a["review"]["ignore"] != b["review"]["ignore"]
            or b["review"]["ignore"] != c["review"]["ignore"]
        ):
            raise ValueError("ignored regions differ between controlled cohorts")
        if (
            len(a["boxes"]) != 1
            or a["boxes"][0] not in b["boxes"]
            or b["boxes"] != c["boxes"]
            or not a["image"] == b["image"] == c["image"]
        ):
            raise ValueError("invalid annotation comparison")
    decisions = json.loads(checked_bytes(report / "background-decisions.json", lock["review_sha256"]))
    if len(decisions) < 200 or not any(
        r["decision"] == "background" and r["reason"].strip() for r in decisions.values()
    ):
        raise ValueError("missing reviewed background evidence")
    checked_bytes(report / "source-audit.json", lock["sources_sha256"])
    checked_bytes(report / "supplemental-headers.json", lock["site_review_sha256"])
    admitted = json.loads(
        checked_bytes(archive / "evaluation-pool/admission.json", lock["admission_sha256"])
    )
    extra = json.loads(checked_bytes(report / "power-supply-audit.json", lock["supply_audit_sha256"]))
    supplement = json.loads(
        checked_bytes(report / "power-supplement.json", lock["supply_protocol_sha256"])
    )
    supply = archive / "visualwebbench"
    if sha(supply / "original-reserve.jsonl") != supplement["original_reserve_sha256"]:
        raise ValueError("original reserve differs from pre-expansion cohort")
    for name, expected_hash in extra["files"].items():
        if sha(supply / (name + ".parquet")) != expected_hash:
            raise ValueError("independent-site supply source changed")
    checked_bytes(supply / "reviewed-page-language.json", extra["visual_review_sha256"])
    accepted = checked_bytes(supply / "qualified.jsonl", extra["accepted_sha256"]).splitlines()
    if len(accepted) != extra["accepted"] or lock["counts"]["test"] != extra["new_reserve"]:
        raise ValueError("supplemental power counts differ from admitted rows")
    originals = list(map(json.loads, (supply / "original-reserve.jsonl").read_bytes().splitlines()))
    additions = list(map(json.loads, accepted))
    original_groups = {r["cluster"] for r in originals}
    original_sites = {r["site"] for r in originals}
    if any(r["site"] in original_sites or r["cluster"] in original_groups for r in additions):
        raise ValueError("extra supply reuses an original reserve group")
    from partition_bbox_screens import balanced

    source_groups = defaultdict(list)
    for item in originals + additions:
        source_groups[item["cluster"]].append(item)
    canonical = balanced(
        [source_groups[k] for k in sorted(source_groups)], len(originals) + len(additions)
    )
    recorded = list(map(json.loads, (archive / "test-pool-private.jsonl").read_bytes().splitlines()))
    if recorded != canonical:
        raise ValueError("supplemental cohort changed the original reserve or its balanced order")
    admitted.update(json.loads(checked_bytes(supply / "admission.json", extra["admission_sha256"])))
    if any(admitted.get(row["id"]) != "visible" for row in rows if row["split"] != "train"):
        raise ValueError("excluded language or illegible target entered evaluation")
    checked_bytes(archive / "partition-audit.json", lock["partition_sha256"])
    sample = json.loads(
        checked_bytes(archive / "training/review-sample.json", lock["random_sample_sha256"])
    )
    reviewed = json.loads(
        checked_bytes(archive / "review/candidates.json", lock["candidate_review_sha256"])
    )
    if len(set(sample)) != 200 or sample != [r["id"] for r in reviewed if r["section"] == "random"]:
        raise ValueError("random visual review missing or reordered")
    by_id = {r["id"]: r for r in rows if r["split"] == "train"}
    expected = defaultdict(list)
    for item in reviewed:
        verdict = decisions[str(item["index"])]
        if verdict["decision"] == "background":
            r = by_id[item["id"]]
            source = f"{item['source']}:{item['id']}:{item['annotation']}:{r['source_sha256']}"
            expected[r["rgb_sha256"] + ".image"].append(
                dict(bbox=item["bbox"], source=source, reason=verdict["reason"])
            )
    for r in datasets["D"]:
        if r["review"]["background"] != expected[r["image"]]:
            raise ValueError("training background differs from source review")
    for split in ("A", "B"):
        if any(r["review"]["background"] for r in datasets[split]):
            raise ValueError("uncontrolled background in positive-only condition")
    if not any(r["review"]["background"] for r in datasets["C"]):
        raise ValueError("2K cohort lacks reviewed backgrounds")
    return counts
