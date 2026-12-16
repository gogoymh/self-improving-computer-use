#!/usr/bin/env python3
"""Choose zoom-shortlist settings on val from a `WSP_VERIFY_DUMP` file, without rerunning the model.

The dump holds, per val sample, the Stage-1 logits of the full-screen question and the yes/no verify
margin of every visual candidate (written by `bench_eval --grounding-mode zoom-verify
--zoom-early-exit 1.01`). This script replays the Rust fusion of
`crates/sicu-bench/src/harness.rs::evaluate_single_sample` for any (early exit, k, verify cap)
policy and reports macro accuracy and mean forward passes. Only val samples are read.

Usage: tune_shortlist.py DUMP.jsonl [--out shortlist-tuning.json]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def softmax_top1(logits):
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    return max(e) / sum(e)


def replay(rec, mode, wz, early_exit, k_max, cap, mass=1.01):
    """Return (correct, forward_passes) for one sample under one policy (mirrors harness.rs)."""
    g = rec["stage1_logits"]
    n = len(g)
    if softmax_top1(g) >= early_exit:
        best = max(range(n), key=lambda i: g[i])
        return rec["correct"][best], 1
    visual = [i for i in range(n) if rec["visual"][i]]
    if mode == "short":
        visual = sorted(visual, key=lambda i: -g[i])[: max(1, k_max)]
    wg = 1.0 - wz
    verified = [False] * n
    vs = [0.0] * n
    best_fused = -math.inf
    passes = 1
    m = max(g)
    z = sum(math.exp(x - m) for x in g)
    covered = 0.0
    for idx in visual:
        if mode == "short" and math.isfinite(cap) and best_fused >= wg * g[idx] + wz * cap:
            break
        if mode == "short" and covered >= mass:
            break
        v = rec["verify"][idx]
        if v is None:  # not verified in the dump: cannot replay
            raise ValueError("dump was not written with every candidate verified")
        verified[idx] = True
        vs[idx] = v
        passes += 1
        best_fused = max(best_fused, wg * g[idx] + wz * v)
        covered += math.exp(g[idx] - m) / z
    vis_vals = [vs[i] for i in range(n) if verified[i]]
    v_mean = sum(vis_vals) / len(vis_vals) if vis_vals else 0.0
    max_vis = max(vis_vals) if vis_vals else -math.inf
    min_vis = min(vis_vals) if vis_vals else math.inf
    g_mean = sum(g) / n
    fused = []
    for i in range(n):
        gc = g[i] - g_mean
        if verified[i]:
            fused.append(wg * gc + wz * (vs[i] - v_mean))
        elif not rec["visual"][i]:
            fused.append(wg * gc + wz * (-max_vis - v_mean))
        else:
            fused.append(wg * gc + wz * (min_vis - v_mean - 2.0))
    best = max(range(n), key=lambda i: fused[i])  # first max, as Rust's argmax keeps the first
    return rec["correct"][best], passes


def evaluate(recs, **policy):
    by_b = defaultdict(list)
    passes = []
    for r in recs:
        c, p = replay(r, **policy)
        by_b[r["benchmark"]].append(c)
        passes.append(p)
    macro = sum(sum(v) / len(v) for v in by_b.values()) / len(by_b)
    return 100.0 * macro, sum(passes) / len(passes)


def recall_at_k(recs, ks=(1, 2, 3, 4, 5, 6)):
    by_b = defaultdict(list)
    for r in recs:
        g = r["stage1_logits"]
        order = sorted(range(len(g)), key=lambda i: -g[i])
        by_b[r["benchmark"]].append(next(j for j, i in enumerate(order) if r["correct"][i]) if any(r["correct"]) else 99)
    return {
        f"recall@{k}": round(100.0 * sum(sum(x < k for x in v) / len(v) for v in by_b.values()) / len(by_b), 2)
        for k in ks
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out")
    args = ap.parse_args()
    recs = [json.loads(l) for l in Path(args.dump).read_text().splitlines() if l.strip()]
    print(f"{len(recs)} val samples")
    ref = {
        "full_noexit": evaluate(recs, mode="full", wz=0.75, early_exit=1.01, k_max=99, cap=math.inf),
        "full_exit090": evaluate(recs, mode="full", wz=0.75, early_exit=0.90, k_max=99, cap=math.inf),
    }
    grid = []
    for wz in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8):
        for ee in (0.8, 0.9, 0.95, 1.01):
            for k in (3, 4, 5, 6, 8):
                for cap in (math.inf, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                  for mass in (0.95, 0.99, 1.01):
                    acc, fp = evaluate(recs, mode="short", wz=wz, early_exit=ee, k_max=k, cap=cap, mass=mass)
                    grid.append({"zoom_weight": wz, "early_exit": ee, "k": k, "mass": mass,
                                 "verify_cap": None if math.isinf(cap) else cap,
                                 "macro_pct": round(acc, 3), "avg_passes": round(fp, 3)})
    out = {"samples": len(recs), "stage1_recall": recall_at_k(recs),
           "reference": {k: {"macro_pct": round(a, 3), "avg_passes": round(p, 3)} for k, (a, p) in ref.items()},
           "grid": grid}
    print(json.dumps({k: out[k] for k in ("stage1_recall", "reference")}, indent=1))
    for limit in (3.0, 3.4, 3.7, 4.0):
        ok = [x for x in grid if x["avg_passes"] <= limit]
        ok.sort(key=lambda x: (-x["macro_pct"], x["avg_passes"]))
        print(f"best with avg passes <= {limit}:", ok[:5])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
