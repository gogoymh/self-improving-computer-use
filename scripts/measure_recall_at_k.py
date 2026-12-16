#!/usr/bin/env python3
"""Compute Stage-1 recall@1,2,3,4 per benchmark and overall from a wsp_probe JSON file."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    p = Path(sys.argv[1])
    data = json.loads(p.read_text(encoding="utf-8"))
    traces = data.get("traces", [])
    by_b = defaultdict(list)
    for t in traces:
        if "__rot" in t["sample_id"]:
            continue
        logits = t["logits"]
        gt = t["ground_truth_index"]
        gt_val = logits[gt]
        rank = sum(1 for v in logits if v > gt_val)
        by_b[t["benchmark"]].append(rank)

    out = {"per_benchmark": {}, "macro_avg": {}}
    for k in (1, 2, 3, 4):
        vals = []
        for b, ranks in sorted(by_b.items()):
            rec = 100.0 * sum(1 for r in ranks if r < k) / len(ranks)
            out["per_benchmark"].setdefault(b, {})[f"recall@{k}"] = round(rec, 2)
            vals.append(rec)
        out["macro_avg"][f"recall@{k}"] = round(sum(vals) / len(vals), 2) if vals else 0.0
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
