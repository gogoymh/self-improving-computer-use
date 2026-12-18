"""Pair two screen runs at the budget selected from WCD-81's public val."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from build_locate_report import (
    CHECKPOINT,
    ROOT,
    answers,
    metrics,
    paired,
    read_rows,
    score,
)

ENGINES = {"tesseract": "eng11", "paddle": "ppocrv6-small-1536"}


def budget():
    val = json.loads((ROOT / "val.json").read_text())
    if val["split"] != "val" or val["checkpoint"] != CHECKPOINT:
        raise ValueError("expected public v1 val")

    def rank(k):
        arm = val["results"][f"screen-{k}"]
        return arm["hits"], arm["covered"], -k

    return max((12, 48), key=rank)


def validate(row, engine, k):
    gate, result, ocr = row["gate"], row["result"], row["ocr"]
    procedure = (
        f"locate,screen={ENGINES[engine]}+edges1-3,budget={k};"
        "som=true,vision=true,profile=FastCpu,grounding=zoom_shortlist,"
        "zoom_w=0.70,zoom_k=8,early_exit=1.01,verify_cap=0.75"
    )
    if not (
        row["checkpoint"] == CHECKPOINT == gate["checkpoint"]
        and row["strategy"] == "screen"
        and row["budget"] == k
        and 2 <= len(row["candidates"]) <= k
        and 0 <= result["selected"] < result["proposals"]
        and gate["procedure"] == result["procedure"] == procedure
        and not gate["calibrated"]
        and round(gate["min_top1"], 6) == 0.9
        and round(gate["min_margin"], 6) == 0.3
        and ocr["engine"] == engine
        and 0 < ocr["ms"] <= result["generation_ms"] <= result["latency_ms"]
    ):
        raise ValueError(f"wrong {engine} configuration or timing")
    hold = None
    if all(p["source"] == "fallback_grid" for p in row["candidates"]):
        hold = "no_elements"
    elif result["confidence"] < gate["min_top1"]:
        hold = "low_confidence"
    elif result["margin"] < gate["min_margin"]:
        hold = "low_margin"
    if hold != row["hold"]:
        raise ValueError("gate decision mismatch")
    for label in ocr["labels"]:
        b = label["bbox"]
        if not (
            0 <= b["x1"] < b["x2"] <= 1
            and 0 <= b["y1"] < b["y2"] <= 1
            and 0 <= label["score"] <= 1
            and isinstance(label["text"], str)
        ):
            raise ValueError("invalid OCR label")


def compare(split, work):
    k = budget()
    inputs = ROOT / f"{split}.jsonl"
    rows = read_rows(inputs)
    targets = answers(split, rows)
    results, runs = {}, []
    for engine in ENGINES:
        path = work / f"{split}-{engine}-{k}.jsonl"
        predictions = read_rows(path)
        if [r["sample_id"] for r in predictions] != [i["sample_id"] for i in rows]:
            raise ValueError("mismatched inputs")
        for prediction in predictions:
            validate(prediction, engine, k)
        scored = [score(r, targets[r["sample_id"]]) for r in predictions]
        summary = metrics(scored)
        times = [p["ocr"]["ms"] for p in predictions]
        summary.update(
            ocr_ms=round(mean(times), 2),
            median_ocr_ms=round(median(times), 2),
            procedure=predictions[0]["result"]["procedure"],
            prediction_sha256=sha256(path.read_bytes()).hexdigest(),
        )
        results[engine] = summary
        runs.append(scored)
    return {
        "split": split,
        "checkpoint": CHECKPOINT,
        "budget": k,
        "results": results,
        "inputs_sha256": sha256(inputs.read_bytes()).hexdigest(),
        "targets_sha256": sha256(
            json.dumps(targets, sort_keys=True).encode()
        ).hexdigest(),
        "paddle_vs_tesseract": {
            field: paired(*runs, field) for field in ("covered", "hit")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "mobile", "budget"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.split == "budget":
        print(budget())
    else:
        if args.split == "mobile" and json.loads(
            (args.work / "val.json").read_text()
        ) != compare("val", args.work):
            raise ValueError("val changed before holdout")
        report = compare(args.split, args.work)
        (args.work / f"{args.split}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
