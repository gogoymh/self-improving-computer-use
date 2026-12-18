"""Score completed blind runs. Freeze the alternative on val before opening mobile."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from build_v2_report import mcnemar_exact_p

ROOT = Path("reports/locate")
CHECKPOINT = "124d90360b79124918c138681ca9ef9d7997c43f96017cfe6711b564a73587aa"
VAL = [(method, k) for method in ("tile", "screen", "icons") for k in (12, 48)]


def score(row, target):
    def inside(point):
        x, y = (v / 1000 for v in point)
        return target["x1"] <= x <= target["x2"] and target["y1"] <= y <= target["y2"]

    result, options = row["result"], row["candidates"]
    selected = options[result["selected"]]
    if selected["point"] != result["point"] or len(options) != result["proposals"]:
        raise ValueError("trace does not match final choice")
    matches = [p["source"] for p in options if inside(p["point"])]

    # Also count continuous centers before rounding to MCP click coordinates.
    def raw_center(p):
        box = p["bbox"]
        return inside([(box["x1"] + box["x2"]) * 500, (box["y1"] + box["y2"]) * 500])

    return {
        "raw_covered": any(raw_center(p) for p in options),
        "sample_id": row["sample_id"],
        "covered": bool(matches),
        "hit": inside(result["point"]),
        "empty": all(p["source"] == "fallback_grid" for p in options),
        "match_sources": matches,
        "choice": selected,
        "hold": row["hold"],
        "count": len(options),
        "latency_ms": result["latency_ms"],
        "generation_ms": result["generation_ms"],
    }


def metrics(rows):
    n = len(rows)
    covered = sum(r["covered"] for r in rows)
    hits = sum(r["hit"] for r in rows)
    wrong = [r for r in rows if not r["hit"] and r["covered"]]
    worst = max(wrong, key=lambda r: r["choice"]["probability"], default=None)
    held = Counter(r["hold"] for r in rows if r["hold"])
    sources = Counter(s for r in rows for s in sorted(set(r["match_sources"])))
    return {
        "n": n,
        "raw_covered": sum(r["raw_covered"] for r in rows),
        "element_covered": sum(any(s != "fallback_grid" for s in r["match_sources"]) for r in rows),
        "covered": covered,
        "hits": hits,
        "recall_pct": round(100 * covered / n, 2),
        "point_in_box_pct": round(100 * hits / n, 2),
        "selection_pct": round(100 * hits / covered, 2) if covered else None,
        "held": sum(held.values()),
        "mcp_holds": n,
        "reasons": held,
        "permitted_wrong": sum(not r["hold"] and not r["hit"] for r in rows),
        "empty_ids": [r["sample_id"] for r in rows if r["empty"]],
        "missed_ids": [r["sample_id"] for r in rows if not r["covered"]],
        "selection_errors": [r["sample_id"] for r in wrong],
        "worst_wrong": worst,
        "match_sources": sources,
        "actual_k": round(mean(r["count"] for r in rows), 2),
        "mean_ms": round(mean(r["latency_ms"] for r in rows), 2),
        "median_ms": round(median(r["latency_ms"] for r in rows), 2),
        "generation_ms": round(mean(r["generation_ms"] for r in rows), 2),
    }


def paired(base, other, field):
    gains = sum(b[field] and not a[field] for a, b in zip(base, other))
    losses = sum(a[field] and not b[field] for a, b in zip(base, other))
    return {"gains": gains, "losses": losses, "p": mcnemar_exact_p(gains, losses)}


def answers(split, inputs):
    ids = {r["sample_id"] for r in inputs}
    if len(ids) != 64 or len(inputs) != 64:
        raise ValueError("expected 64 distinct instructions per split")
    labels = json.loads((ROOT / "scoring" / f"{split}.json").read_text())
    if ids != labels.keys():
        raise ValueError("split mismatch")
    return labels


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def evaluate(split, arms, work):
    inputs = read_rows(ROOT / f"{split}.jsonl")
    targets = answers(split, inputs)
    runs, summary = {}, {}
    for method, k in arms:
        path = work / f"{split}-{method}-{k}.jsonl"
        predictions = read_rows(path)
        if [r["sample_id"] for r in predictions] != [i["sample_id"] for i in inputs]:
            raise ValueError(f"missing, reordered or duplicate prediction in {path}")
        for r in predictions:
            if (
                r["checkpoint"] != CHECKPOINT
                or r["strategy"] != method
                or r["budget"] != k
                or not 1 <= len(r["candidates"]) <= k
                or "grounding=zoom_shortlist" not in r["result"]["procedure"]
            ):
                raise ValueError(f"wrong configuration in {path}")
        scored = [score(r, targets[r["sample_id"]]) for r in predictions]
        runs[method, k] = scored
        m = metrics(scored)
        if method == "tile" and k == 48:
            m["mcp_holds"] = m["held"]
        m["procedure"] = predictions[0]["result"]["procedure"]
        if any(row["result"]["procedure"] != m["procedure"] for row in predictions):
            raise ValueError("mixed inference procedures")
        m["prediction_sha256"] = sha256(path.read_bytes()).hexdigest()
        if method != "tile":
            m["vs_tile"] = {f: paired(runs["tile", k], scored, f) for f in ("covered", "hit")}
        summary[f"{method}-{k}"] = m
    return {
        "checkpoint": CHECKPOINT,
        "split": split,
        "results": summary,
        "inputs_sha256": sha256((ROOT / f"{split}.jsonl").read_bytes()).hexdigest(),
        "targets_sha256": sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest(),
    }


def select(report):
    # Prioritize end-to-end accuracy, then recall, then lower cost. Never tune on mobile.
    if report["split"] != "val":
        raise ValueError("selection requires val")

    def key(arm):
        method, k = arm
        result = report["results"][f"{method}-{k}"]
        return result["hits"], result["covered"], -k

    return max((a for a in VAL if a[0] != "tile"), key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "mobile"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work
    if args.split == "val":
        report = evaluate("val", VAL, work)
        method, k = select(report)
        report["challenger"] = [method, k]
        print(method, k)
    else:
        frozen = json.loads((work / "val.json").read_text())
        method, k = select(frozen)
        if [method, k] != frozen["challenger"]:
            raise ValueError("selection changed")
        report = evaluate("mobile", [(m, k) for m in ("tile", "screen", "icons")], work)
        report["challenger"] = [method, k]
    (work / f"{args.split}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
