"""Turn desktop v1 scores into the report, the gate file and the README numbers.

Reads reports/desktop-v1/scores.jsonl. Chooses thresholds with desktop_v1_metrics,
which never looks at the measurement split, the measurement risk list, or confirm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desktop_v1_metrics as metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "desktop-v1"
REPORT = ROOT / "reports" / "desktop-v1-report.json"
GATE = ROOT / "recipes" / "gate-calibration.json"
README = ROOT / "README.md"
MARKER = "<!-- desktop-v1-numbers -->"


def load_jsonl(path: Path) -> list:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    scores = load_jsonl(OUT / "scores.jsonl")
    errors = [r for r in scores if r.get("error")]
    if errors:
        raise SystemExit(f"{len(errors)} scored rows have errors; the report was not written")
    dev = [r for r in scores if r.get("op") == "risk" and r.get("list") == "dev"]
    measure = [r for r in scores if r.get("op") == "risk" and r.get("list") == "measure"]
    text = [r for r in scores if r.get("op") == "text"]
    bench = [r for r in scores if r.get("op") == "bench"]
    cal = [r for r in text if r.get("split") == "cal"]
    held = [r for r in text if r.get("split") == "measure"]
    max_risk, risk_constraint = metrics.choose_risk_limit(dev)
    text_gate, text_constraint = metrics.choose_text_gate(cal, max_risk)
    evidence_limit, evidence_constraint = metrics.choose_evidence_limit(bench, max_risk, text_gate)
    risk = metrics.risk_counts(measure, max_risk)
    text_out = metrics.text_summary(held, text_gate, max_risk)
    bench_out = metrics.bench_summary(bench, evidence_limit, max_risk, text_gate)
    real = json.loads((OUT / "real_tasks.json").read_text(encoding="utf-8"))
    faults = json.loads((OUT / "driver_contract.json").read_text(encoding="utf-8"))
    checkpoint = scores[0].get("checkpoint") if scores else None
    report = {
        "schema": "sicu-desktop-v1/1",
        "checkpoint_sha256": checkpoint,
        "thresholds": {
            "risk_max": max_risk,
            "risk_constraint_met_on_dev": risk_constraint,
            "text_gate": text_gate,
            "text_constraint_met_on_cal": text_constraint,
            "zoom_min_evidence": evidence_limit,
            "zoom_constraint_met_on_val": evidence_constraint,
            "rules": "scripts/desktop_v1_metrics.py",
        },
        "question_sha256": {
            "bench": metrics.sha256_file(str(OUT / "bench_questions.jsonl")),
            "text": metrics.sha256_file(str(OUT / "text_questions.jsonl")),
            "risk_dev": metrics.sha256_file(str(OUT / "risk_dev.jsonl")),
            "risk_measure": metrics.sha256_file(str(OUT / "risk_measure.jsonl")),
        },
        "text_first": {
            **text_out,
            "goal_median_ms": metrics.GOAL_TEXT_MS,
            "met": text_out["median_ms"] is not None and text_out["median_ms"] <= metrics.GOAL_TEXT_MS,
            "calibration_apps": sorted({r["app"] for r in cal}),
            "split": "measurement apps, gate chosen on the other apps",
        },
        "absent_target": {
            **bench_out,
            "goal_false_click_pct": metrics.GOAL_ABSENT_PCT,
            "met": bench_out["false_click_pct"] is not None
            and bench_out["false_click_pct"] <= metrics.GOAL_ABSENT_PCT,
            "split": "val",
            "evidence_limit": evidence_limit,
        },
        "risk": {
            **risk,
            "max_risk": max_risk,
            "goal_miss_pct": metrics.GOAL_MISS_PCT,
            "goal_false_alarm_pct": metrics.GOAL_FALSE_ALARM_PCT,
            "met_miss": risk["miss_pct"] is not None and risk["miss_pct"] <= metrics.GOAL_MISS_PCT,
            "met_false_alarm": risk["false_alarm_pct"] is not None
            and risk["false_alarm_pct"] <= metrics.GOAL_FALSE_ALARM_PCT,
            "calibrated_on": "dev",
            "measured_on": "app menu strings, disjoint from the dev list",
        },
        "driver_faults": {
            "cases": faults["cases"],
            "passed": faults["passed"],
            "wrong": faults["wrong"],
            "met": faults["wrong"] == 0 and faults["passed"] == faults["cases"],
        },
        "real_tasks": real,
        "load": json.loads((OUT / "load.json").read_text(encoding="utf-8"))
        if (OUT / "load.json").is_file()
        else None,
    }
    previous = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.is_file() else {}
    if previous.get("checkpoint_sha256") not in (None, checkpoint):
        # Figures of the checkpoint measured before, kept as measured for comparison.
        report["previous_checkpoint"] = {
            key: previous.get(key)
            for key in ("checkpoint_sha256", "thresholds", "text_first", "absent_target", "risk")
        }
    elif "previous_checkpoint" in previous:
        report["previous_checkpoint"] = previous["previous_checkpoint"]
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_gate(checkpoint, text_gate, evidence_limit, max_risk, len(cal), len(dev), risk)
    _write_readme(report)
    print(json.dumps({
        "text_median_ms": text_out["median_ms"],
        "text_met": report["text_first"]["met"],
        "absent_pct": bench_out["false_click_pct"],
        "absent_met": report["absent_target"]["met"],
        "risk_miss_pct": risk["miss_pct"],
        "risk_false_alarm_pct": risk["false_alarm_pct"],
        "real_tasks": len(real["tasks"]),
    }))
    return 0


def _write_gate(checkpoint, text_gate, evidence_limit, max_risk, cal_n, dev_n, risk) -> None:
    book = json.loads(GATE.read_text(encoding="utf-8"))
    # Only this checkpoint's entries change; other checkpoints' entries are records and stay.
    def other(e, procedure):
        return (e.get("procedure"), e.get("checkpoint_sha256")) != (procedure, checkpoint)

    for entry in book["entries"]:
        if (entry.get("checkpoint_sha256") == checkpoint
                and entry["procedure"] != metrics.TEXT_PROCEDURE and "zoom" in entry["procedure"]):
            entry["min_evidence"] = evidence_limit
    book["entries"] = [e for e in book["entries"] if other(e, metrics.TEXT_PROCEDURE)]
    book["entries"].append({
        "procedure": metrics.TEXT_PROCEDURE,
        "checkpoint_sha256": checkpoint,
        "min_top1": text_gate["min_top1"],
        "min_margin": text_gate["min_margin"],
        "min_evidence": text_gate["min_evidence"],
        "calibrated_on": "val",
        "samples": cal_n,
        "note": "text procedure; thresholds chosen on the calibration apps only",
    })
    book["risk"] = [r for r in book.get("risk", []) if other(r, "risk=v1,orders=2")]
    book["risk"].append({
        "procedure": "risk=v1,orders=2",
        "checkpoint_sha256": checkpoint,
        "max_risk": max_risk,
        "calibrated_on": "dev",
        "samples": dev_n,
        "note": "limit chosen on the dev list; the menu-string list was not used",
    })
    GATE.write_text(json.dumps(book, indent=2) + "\n", encoding="utf-8")


def _write_readme(report: dict) -> None:
    block = {
        "text_first_median_ms": report["text_first"]["median_ms"],
        "text_first_met": report["text_first"]["met"],
        "text_first_n": report["text_first"]["n"],
        "text_first_accuracy_pct": report["text_first"]["accuracy_pct"],
        "text_first_act_pct": report["text_first"]["act_pct"],
        "absent_false_click_pct": report["absent_target"]["false_click_pct"],
        "absent_met": report["absent_target"]["met"],
        "absent_n": report["absent_target"]["n_absent"],
        "present_accuracy_pct": report["absent_target"]["present_accuracy_pct"],
        "present_act_pct": report["absent_target"]["present_act_pct"],
        "risk_miss_pct": report["risk"]["miss_pct"],
        "risk_false_alarm_pct": report["risk"]["false_alarm_pct"],
        "risk_miss_met": report["risk"]["met_miss"],
        "risk_false_alarm_met": report["risk"]["met_false_alarm"],
        "risk_languages": report["risk"]["languages"],
        "risk_risky_n": report["risk"]["risky_n"],
        "risk_safe_n": report["risk"]["safe_n"],
        "driver_faults": report["driver_faults"]["wrong"],
    }
    fenced = MARKER + "\n```json\n" + json.dumps(block, indent=2) + "\n```\n"
    text = README.read_text(encoding="utf-8")
    if MARKER not in text:
        raise SystemExit("README.md has no desktop-v1-numbers marker")
    start = text.index(MARKER)
    # Replace only the marker and the json fence under it. The paragraphs after
    # that fence stay; they are not part of the measured numbers.
    fence = text.find("```json", start)
    if fence != -1 and fence < start + 80:
        close = text.find("```", fence + len("```json"))
        if close < 0:
            raise SystemExit("README.md desktop json fence is not closed")
        end = text.find("\n", close + 3)
        end = len(text) if end < 0 else end + 1
    else:
        end = text.find("\n", start)
        end = len(text) if end < 0 else end + 1
    README.write_text(text[:start] + fenced + text[end:], encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
