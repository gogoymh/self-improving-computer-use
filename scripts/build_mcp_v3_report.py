#!/usr/bin/env python3
"""Build reports/mcp-v3-report.json and recipes/gate-calibration.json from measured runs.

Inputs (written by the Rust CLI, never edited by hand):
  data/cache/mcp-v3/decide-val.jsonl      sicu mcp_measure --split val
  data/cache/mcp-v3/decide-confirm.jsonl  sicu mcp_measure --split confirm
  data/cache/mcp-v3/locate.jsonl          sicu locate --samples ... (ScreenSpot-v2, val side)

Gate thresholds are chosen on val only (highest coverage with precision >= 95%) and then
reported once on confirm. A missing input is reported with measured=false and the reason.

    python3 scripts/build_mcp_v3_report.py --checkpoint-name "computer-use-2b-v1 (published)"

Calibration entries are keyed by procedure and checkpoint fingerprint: entries of other
checkpoints are records and stay. When the fingerprint differs from the previous report, the
previous decision and gate figures are kept under `previous_checkpoint` for comparison, and a
locate run that was not repeated is carried over with the checkpoint it was measured on.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import struct
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

CACHE = Path("data/cache/mcp-v3")
OLD_GATE = (0.70, 0.15)
CONSERVATIVE_GATE = (0.90, 0.30)
TARGET_PRECISION = 0.95


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def read(path: Path) -> tuple[list[dict], dict | None]:
    rows, summary = [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("summary"):
            summary = r
        else:
            rows.append(r)
    return rows, summary


def accuracy(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["benchmark"]].append(r)
    per = {
        b: {"n": len(v), "correct": sum(r["correct"] for r in v),
            "accuracy_pct": round(100 * sum(r["correct"] for r in v) / len(v), 2)}
        for b, v in sorted(by.items())
    }
    k, n = sum(r["correct"] for r in rows), len(rows)
    lat = sorted(r["latency_ms"] for r in rows)
    return {
        "n": n,
        "correct": k,
        "macro_accuracy_pct": round(sum(p["accuracy_pct"] for p in per.values()) / len(per), 2),
        "micro_accuracy_pct": round(100 * k / n, 2),
        "wilson_95_micro": wilson(k, n),
        "avg_forward_passes": round(sum(r["forward_passes"] for r in rows) / n, 3),
        "avg_latency_ms": round(sum(lat) / n, 1),
        "p50_latency_ms": round(lat[n // 2], 1),
        "p90_latency_ms": round(lat[min(n - 1, int(0.9 * n))], 1),
        "boxes_widened_for_the_server": sum(r.get("widened_boxes", 0) for r in rows),
        "per_benchmark": per,
    }


def f32(x: float) -> float:
    """The value the server holds after parsing `x` into an f32."""
    return struct.unpack("f", struct.pack("f", x))[0]


def gate_stats(rows: list[dict], top1: float, margin: float) -> dict:
    # Same comparison as Gate::doubt: act when top1 >= t and margin >= m, in f32.
    top1, margin = f32(top1), f32(margin)
    acted = [r for r in rows if r["top1"] >= top1 and r["margin"] >= margin]
    k = sum(r["correct"] for r in acted)
    return {
        "acted": len(acted),
        "n": len(rows),
        "coverage_pct": round(100 * len(acted) / len(rows), 2),
        "precision_pct": round(100 * k / len(acted), 2) if acted else None,
        "precision_wilson_95": wilson(k, len(acted)),
    }


def calibrate(rows: list[dict]) -> tuple[float, float]:
    """Highest coverage with precision >= 95%; ties go to the stricter thresholds."""
    best = None
    grid = [i / 100 for i in range(0, 100)]
    for t in grid:
        for m in grid:
            acted = [r for r in rows if r["top1"] >= f32(t) and r["margin"] >= f32(m)]
            if not acted:
                continue
            prec = sum(r["correct"] for r in acted) / len(acted)
            if prec < TARGET_PRECISION:
                continue
            key = (len(acted), prec, t, m)
            if best is None or key > best[0]:
                best = (key, t, m)
    if best is None:
        return CONSERVATIVE_GATE
    return best[1], best[2]


def hardware() -> dict:
    def sysctl(name: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return ""

    mem = sysctl("hw.memsize")
    return {
        "machine": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(mem) / 2**30, 1) if mem.isdigit() else None,
        "os": f"{platform.system()} {platform.release()}",
        "device": "metal",
        "build": "cargo build --release --features metal",
        "image_profile": "fast-cpu (at most 262,144 pixels per image)",
    }


def oracle_note() -> dict:
    arms: dict[str, dict] = defaultdict(dict)
    for line in Path("reports/wsp-v2-predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        arms[r["arm"]][(r["benchmark"], r["sample_id"])] = r["correct"]
    full, vlx = arms["wsp_full"], arms["vlx_short"]
    keys = full.keys() & vlx.keys()
    pct = lambda f: round(100 * sum(f(k) for k in keys) / len(keys), 2)  # noqa: E731
    return {
        "source": "reports/wsp-v2-predictions.jsonl (confirm, 1,050 samples, 7 benchmarks)",
        "wsp_full_pct": pct(lambda k: full[k]),
        "vlx_short_pct": pct(lambda k: vlx[k]),
        "oracle_wsp_full_or_vlx_short_pct": pct(lambda k: full[k] or vlx[k]),
        "note": "The two models make complementary errors: an oracle that always picks the right "
                "one of the two would reach the figure above, against the best single arm. No "
                "ensemble was built: it would keep a second 2B model resident (about twice the "
                "memory), and a real selector reaches less than the oracle.",
    }


def data_check() -> dict:
    """The data on disk against reports/split-manifest-v2.json: ids per split and image hashes."""
    import hashlib

    m = json.loads(Path("reports/split-manifest-v2.json").read_text())
    want = {(e["benchmark"], e["sample_id"]): e["image_sha256"] for e in m["confirm"]}
    val_want = {(e["benchmark"], e["sample_id"]): e["image_sha256"]
                for e in m["tuning"] if e.get("role") in ("select", "gate")}
    seen = {"confirm": 0, "val": 0}
    bad: list[str] = []
    for d in sorted(Path("data/benchmarks_v2").iterdir()):
        f = d / "samples.jsonl"
        if not f.is_file() or d.name.endswith("-locate"):
            continue
        for line in f.read_text().splitlines():
            s = json.loads(line)
            split = s.get("dataset_split")
            ref = {"confirm": want, "val": val_want}.get(split)
            if ref is None:
                continue
            key = (s["benchmark"], s["sample_id"])
            sha = hashlib.sha256((d / s["image_path"]).read_bytes()).hexdigest()
            if ref.get(key) != sha:
                bad.append(f"{split}:{key}")
            seen[split] += 1
    return {
        "source": "data/benchmarks_v2 as already prepared by scripts/prepare_v2_dataset.py; "
                  "not downloaded again, checked instead",
        "confirm_samples_matching_manifest": seen["confirm"] - sum(b.startswith("confirm") for b in bad),
        "confirm_samples_in_manifest": len(want),
        "val_samples_matching_manifest": seen["val"] - sum(b.startswith("val") for b in bad),
        "val_samples_in_manifest": len(val_want),
        "mismatches": bad[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-name", default="computer-use-2b-v1 (published weights)",
                        help="how the measured checkpoint is described in the report")
    args = parser.parse_args()
    name = args.checkpoint_name
    report_path = Path("reports/mcp-v3-report.json")
    previous_report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    report: dict = {
        "schema_version": "sicu-mcp-report/3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware(),
        "ensemble_oracle_note": oracle_note(),
        "data": data_check(),
    }
    peaks = []
    val_path, confirm_path = CACHE / "decide-val.jsonl", CACHE / "decide-confirm.jsonl"
    calibration_entries = []
    if val_path.is_file() and confirm_path.is_file():
        val, val_sum = read(val_path)
        conf, conf_sum = read(confirm_path)
        assert val_sum and conf_sum, "a run did not finish (no summary line)"
        assert val_sum["checkpoint_sha256"] == conf_sum["checkpoint_sha256"]
        peaks += [val_sum["peak_rss_mb"], conf_sum["peak_rss_mb"]]
        arm = lambda rows, a: [r for r in rows if r["arm"] == a]  # noqa: E731
        decide = {
            "measured": True,
            "path": "sicu_mcp::decide::decide, the code behind cu_decide / cu_rank / "
                    "cu_choose_action / cu_run_task, with an EngineBackend (not the harness)",
            "checkpoint": name,
            "checkpoint_sha256": val_sum["checkpoint_sha256"],
            "procedures": val_sum["procedures"],
            "task": "choice between each sample's candidate boxes (up to 8), not the official "
                    "benchmark metrics",
        }
        for split, rows in (("val", val), ("confirm", conf)):
            decide[split] = {"single": accuracy(arm(rows, "single")),
                             "verified": accuracy(arm(rows, "verified"))}
            s, v = decide[split]["single"], decide[split]["verified"]
            decide[split]["verified_minus_single_macro_pp"] = round(
                v["macro_accuracy_pct"] - s["macro_accuracy_pct"], 2)
        report["mcp_decide"] = decide

        new_t, new_m = calibrate(arm(val, "verified"))
        single_t, single_m = calibrate(arm(val, "single"))
        gate = {
            "measured": True,
            "rule": "thresholds chosen on val only: the highest coverage with precision >= 95%; "
                    "confirm is measured once with the chosen thresholds",
            "old_single_pass_gate": {
                "thresholds": {"min_top1": OLD_GATE[0], "min_margin": OLD_GATE[1]},
                "origin": "512 train samples of base d3.1-nano, single pass",
                "val": gate_stats(arm(val, "single"), *OLD_GATE),
                "confirm": gate_stats(arm(conf, "single"), *OLD_GATE),
            },
            "new_verified_gate": {
                "thresholds": {"min_top1": new_t, "min_margin": new_m},
                "procedure": val_sum["procedures"]["verified"],
                "val": gate_stats(arm(val, "verified"), new_t, new_m),
                "confirm": gate_stats(arm(conf, "verified"), new_t, new_m),
            },
            "recalibrated_single_pass_gate": {
                "thresholds": {"min_top1": single_t, "min_margin": single_m},
                "procedure": val_sum["procedures"]["single"],
                "val": gate_stats(arm(val, "single"), single_t, single_m),
                "confirm": gate_stats(arm(conf, "single"), single_t, single_m),
            },
            "reference_old_thresholds_on_verified": {
                "val": gate_stats(arm(val, "verified"), *OLD_GATE),
                "confirm": gate_stats(arm(conf, "verified"), *OLD_GATE),
            },
            "conservative_fallback": {
                "thresholds": {"min_top1": CONSERVATIVE_GATE[0], "min_margin": CONSERVATIVE_GATE[1]},
                "when": "procedure or checkpoint without a calibration (cu_status shows a warning)",
                "confirm_on_verified": gate_stats(arm(conf, "verified"), *CONSERVATIVE_GATE),
            },
        }
        conf_prec = gate["new_verified_gate"]["confirm"]["precision_pct"]
        gate["target_check"] = {
            "confirm_precision_at_least_95": conf_prec is not None and conf_prec >= 95.0,
            "note": "precision was targeted on val; the confirm figure is reported as measured",
        }
        report["gate"] = gate
        for arm_name, (t, m), proc in (
            ("verified", (new_t, new_m), val_sum["procedures"]["verified"]),
            ("single", (single_t, single_m), val_sum["procedures"]["single"]),
        ):
            stats = gate_stats(arm(val, arm_name), t, m)
            calibration_entries.append({
                "procedure": proc,
                "checkpoint_sha256": val_sum["checkpoint_sha256"],
                "min_top1": t,
                "min_margin": m,
                "calibrated_on": "val",
                "samples": stats["n"],
                "val_precision_pct": stats["precision_pct"],
                "val_coverage_pct": stats["coverage_pct"],
                "note": f"{name}; reports/mcp-v3-report.json",
            })
    else:
        reason = "missing " + ", ".join(str(p) for p in (val_path, confirm_path) if not p.is_file())
        report["mcp_decide"] = {"measured": False, "reason": reason}
        report["gate"] = {"measured": False, "reason": reason}

    prev_sha = previous_report.get("mcp_decide", {}).get("checkpoint_sha256")
    new_sha = report["mcp_decide"].get("checkpoint_sha256")
    if prev_sha and new_sha and prev_sha != new_sha:
        report["previous_checkpoint"] = {
            "checkpoint": previous_report["mcp_decide"].get("checkpoint"),
            "checkpoint_sha256": prev_sha,
            "mcp_decide": {k: previous_report["mcp_decide"].get(k) for k in ("val", "confirm")},
            "new_verified_gate": previous_report.get("gate", {}).get("new_verified_gate"),
            "recalibrated_single_pass_gate":
                previous_report.get("gate", {}).get("recalibrated_single_pass_gate"),
        }
    elif "previous_checkpoint" in previous_report:
        report["previous_checkpoint"] = previous_report["previous_checkpoint"]

    loc_path = CACHE / "locate.jsonl"
    if not loc_path.is_file() and previous_report.get("locate", {}).get("measured"):
        report["locate"] = dict(previous_report["locate"])
        report["locate"]["carried_over"] = (
            "not measured again in this run; the figures are from the checkpoint named here")
        peaks.append(previous_report.get("peak_rss_mb") or 0)
    elif loc_path.is_file():
        rows, summary = read(loc_path)
        assert summary, "the locate run did not finish"
        peaks.append(summary["peak_rss_mb"])
        n, k = len(rows), sum(r["point_in_box"] for r in rows)
        acted = [r for r in rows if r["act"]]
        by_source = {}
        for src in sorted({r["source"] for r in rows}):
            sub = [r for r in rows if r["source"] == src]
            kk = sum(r["point_in_box"] for r in sub)
            by_source[src] = {"n": len(sub), "point_in_box_pct": round(100 * kk / len(sub), 2),
                              "wilson_95": wilson(kk, len(sub))}
        report["locate"] = {
            "measured": True,
            "benchmark": "ScreenSpot-v2",
            "metric": "official point-in-box: the click point lies inside the ground-truth box",
            "sample": "64 val samples (desktop + web) of the v2 split and 136 mobile samples "
                      "(seed 2026) that no v2 step used; no train or confirm sample",
            "checkpoint": name,
            "verify": summary["verify"],
            "n": n,
            "point_in_box": k,
            "point_in_box_pct": round(100 * k / n, 2),
            "wilson_95": wilson(k, n),
            "by_source": by_source,
            "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
            "avg_forward_passes": round(sum(r["forward_passes"] for r in rows) / n, 2),
            "avg_zoom_levels": round(sum(r["levels"] for r in rows) / n, 2),
            "avg_proposals": round(sum(r["proposals"] for r in rows) / n, 1),
            "gate": {
                "thresholds": {"min_top1": CONSERVATIVE_GATE[0], "min_margin": CONSERVATIVE_GATE[1]},
                "why": "no calibration exists for the locate procedure, so the conservative gate applies",
                "acted": len(acted),
                "coverage_pct": round(100 * len(acted) / n, 2),
                "precision_pct": round(100 * sum(r["point_in_box"] for r in acted) / len(acted), 2)
                if acted else None,
            },
        }
    else:
        report["locate"] = {"measured": False, "reason": f"missing {loc_path}"}

    report["peak_rss_mb"] = round(max(peaks), 1) if peaks else None
    report["measured"] = all(report[k].get("measured") for k in ("mcp_decide", "gate", "locate"))

    report_path.write_text(json.dumps(report, indent=1) + "\n")
    if calibration_entries:
        path = Path("recipes/gate-calibration.json")
        previous = json.loads(path.read_text()) if path.is_file() else {}
        # Keyed by procedure and checkpoint: other checkpoints' entries are records and stay.
        written = {(e["procedure"], e["checkpoint_sha256"]) for e in calibration_entries}
        kept = [e for e in previous.get("entries", [])
                if (e.get("procedure"), e.get("checkpoint_sha256")) not in written]
        book = {
            "schema": "sicu-gate-calibration/1",
            "entries": calibration_entries + kept,
            "risk": previous.get("risk", []),
        }
        path.write_text(json.dumps(book, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("measured", "peak_rss_mb")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
