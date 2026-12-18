"""Offline checks for the WCD-90 experiment."""

import argparse
import gzip
import json

from bbox_frozen import ROOT, blind_input, checked_bytes, indexed, paired_endpoint, read_closed
from bbox_paired import compare, recommend
from check_wcd87 import ROOT as HISTORICAL, measurements, rows, validate_plan


def historical_baseline():
    validate_plan()
    truth = rows(HISTORICAL / "test.jsonl")
    predictions = json.loads(gzip.decompress((HISTORICAL / "predictions.json.gz").read_bytes()))
    ids = [item["id"] for item in truth]
    if len(ids) != 96 or len(set(ids)) != 96:
        raise ValueError("expected 96 distinct historical screens")
    metrics = {}
    for arm in ("initial", "tuned", "tile"):
        records = predictions[arm]
        if [record["id"] for record in records] != ids:
            raise ValueError(f"{arm} predictions differ from frozen screen order")
        metrics[arm] = [measurements(t, p) for t, p in zip(truth, records)]
    shared = [
        i
        for i in range(len(ids))
        if metrics["initial"][i]["available"] and metrics["tuned"][i]["available"]
    ]
    result = {
        "hits": [sum(row["hit"] for row in metrics[arm]) for arm in ("initial", "tuned", "tile")],
        "available": [sum(row["available"] for row in metrics[arm]) for arm in ("initial", "tuned")],
        "shared": len(shared),
        "shared_hits": [sum(metrics[arm][i]["hit"] for i in shared) for arm in ("initial", "tuned")],
    }
    if result != {"hits": [33, 28, 48], "available": [56, 56], "shared": 48, "shared_hits": [29, 24]}:
        raise ValueError(f"historical baseline mismatch: {result}")
    print(json.dumps(result))


def negative_tests():
    for delta, lower, powered, expected in [
        (5, 0.01, True, True),
        (4, 0.01, True, False),
        (5, 0, True, False),
        (5, -0.01, True, False),
        (5, 0.01, False, False),
    ]:
        if recommend(delta, 100, lower, powered) != expected:
            raise ValueError("adoption threshold mismatch")
    groups = {"a": "one", "b": "two", "c": "two"}
    a = {"a": True, "b": False, "c": False}
    b = {"a": False, "b": True, "c": True}
    result = compare(groups, a, b, True)
    if result["difference"] != -1 / 3 or result["ci95"] != [-1, 1] or result["recommend"]:
        raise ValueError("unequal cluster size changed the item-weighted endpoint")
    try:
        compare(groups, a, {"a": False}, True)
    except ValueError:
        pass
    else:
        raise ValueError("missing prediction was accepted")
    from check_bbox_runs import choose_representatives
    from check_bbox_splits import audit

    first = dict(
        id="a",
        source_sha256="a" * 64,
        rgb_sha256="b" * 64,
        site="a",
        template=None,
        dhash="0000000000000000",
        aspect=1.0,
        split="train",
    )
    other = dict(
        first,
        id="b",
        source_sha256="c" * 64,
        rgb_sha256="d" * 64,
        site="b",
        dhash="000000000000003f",
        split="test",
    )
    runs = [dict(condition=a, seed=s, hits=11, p95_ms=1) for a in "ABCDE" for s in (17, 42, 87)]
    if choose_representatives(runs) != ([17] * 5, ["A", 17]):
        raise ValueError("incorrect seed or condition tie break")
    invalid = [
        (choose_representatives, (runs[:-1],)),
        (audit, ([first, other],)),
        (indexed, (b'{"id":"00000000000000000000"}\n' * 2,)),
        (blind_input, (dict(id="0" * 20, png_sha256="a" * 64, instruction="Click", bbox=[0, 1, 2, 3]),)),
        (checked_bytes, (ROOT / "plan.json", "0" * 64)),
    ]
    for check, args in invalid:
        try:
            check(*args)
        except ValueError:
            continue
        raise ValueError(f"{check.__name__} accepted invalid evidence")
    from bbox_rejection_fixtures import exercise

    exercise()
    print("Paired endpoint, duplicate ID, leaked input and digest checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "baseline",
            "negative-tests",
            "blind",
            "results",
            "pilot",
            "docs",
            "hub",
            "data",
            "training",
            "diagnostics",
        ],
    )
    args = parser.parse_args()
    if args.command == "baseline":
        historical_baseline()
    elif args.command == "negative-tests":
        negative_tests()
    elif args.command == "blind":
        from bbox_frozen import verify_inference_inputs

        verify_inference_inputs(ROOT)
        read_closed(ROOT)
    elif args.command == "diagnostics":
        from check_bbox_diagnostics import verify_diagnostics

        print(json.dumps(verify_diagnostics(ROOT)))
    elif args.command == "training":
        from check_bbox_runs import verify_training

        print(json.dumps(verify_training(ROOT)))
    elif args.command == "data":
        from check_bbox_splits import verify_data

        print(json.dumps(verify_data(ROOT)))
    elif args.command == "pilot":
        from check_bbox_runs import verify_pilot

        print(json.dumps(verify_pilot(ROOT)))
    elif args.command == "hub":
        from publish_wcd87 import PACKAGES, verify_hub

        receipts = json.loads((ROOT / "hub.json").read_bytes())
        historical = json.loads((HISTORICAL / "hub.json").read_bytes())
        if set(receipts) != set(PACKAGES):
            raise ValueError("missing publication receipts")
        for repo, receipt in receipts.items():
            if (
                receipt["parent"] != historical[repo]["revision"]
                or receipt["parent"] == receipt["revision"]
            ):
                raise ValueError("unexpected publication parent or unchanged revision")
        verify_hub()
    elif args.command == "docs":
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, str(ROOT.parents[1] / "scripts/check_readme_comparisons.py")], check=True
        )
        actual = paired_endpoint(ROOT)
        fragment = json.loads((ROOT / "primary-result.json").read_bytes())
        if actual != fragment:
            raise ValueError("documentation inputs differ from paired endpoint")
        from publish_wcd87 import PACKAGES
        from render_bbox_report import render as render_details

        if (ROOT / "measurement-details.md").read_text() != render_details(ROOT):
            raise ValueError("detailed report differs from measurement logs")
        from render_bbox_cards import PRD, RELEASE_MANIFEST, manifest_measurement, prd_result, render
        from render_wcd87 import verify_docs

        verify_docs()
        if json.loads(RELEASE_MANIFEST.read_bytes()).get("experiments", {}).get("WCD-90") != manifest_measurement():
            raise ValueError("published 2B manifest differs from the measured procedure")
        if prd_result() not in PRD.read_text():
            raise ValueError("PRD differs from the sealed result")
        line = render()
        if (ROOT / "card-results.md").read_text() != line:
            raise ValueError("generated result fragment differs from measurements")
        for directory in [ROOT.parents[1], *PACKAGES.values()]:
            if line not in (directory / "README.md").read_text():
                raise ValueError(f"missing measured result in {directory}")
    else:
        from bbox_metrics import score

        lock, _, records = read_closed(ROOT)
        truth = indexed(checked_bytes(ROOT / "truth.jsonl", lock["truth_sha256"]))
        metrics = {arm: score(rows, truth) for arm, rows in records.items()}
        if metrics != json.loads((ROOT / "arm-results.json").read_bytes()):
            raise ValueError("reported method results differ from frozen rows")
        actual = paired_endpoint(ROOT)
        if actual != json.loads((ROOT / "primary-result.json").read_bytes()):
            raise ValueError("reported primary comparison differs from sealed predictions")
        print(json.dumps(actual))
