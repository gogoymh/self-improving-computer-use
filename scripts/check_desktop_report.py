"""Check that the desktop v1 raw scores, the report and the README name the same results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desktop_v1_metrics as metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "desktop-v1"
REPORT_PATH = ROOT / "reports" / "desktop-v1-report.json"
README = ROOT / "README.md"
MARKER = "<!-- desktop-v1-numbers -->"


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    scores = load_jsonl(OUT / "scores.jsonl")
    dev = [r for r in scores if r.get("op") == "risk" and r.get("list") == "dev"]
    measure = [r for r in scores if r.get("op") == "risk" and r.get("list") == "measure"]
    text = [r for r in scores if r.get("op") == "text"]
    bench = [r for r in scores if r.get("op") == "bench"]
    cal = [r for r in text if r.get("split") == "cal"]
    held = [r for r in text if r.get("split") == "measure"]
    max_risk, _ = metrics.choose_risk_limit(dev)
    text_gate, _ = metrics.choose_text_gate(cal, max_risk)
    evidence_limit, _ = metrics.choose_evidence_limit(bench, max_risk, text_gate)
    assert report["thresholds"]["risk_max"] == max_risk
    assert report["thresholds"]["text_gate"] == text_gate
    assert report["thresholds"]["zoom_min_evidence"] == evidence_limit
    assert report["text_first"]["median_ms"] == metrics.text_summary(held, text_gate, max_risk)["median_ms"]
    assert report["text_first"]["n"] == metrics.text_summary(held, text_gate, max_risk)["n"]
    assert report["text_first"]["met"] == (
        report["text_first"]["median_ms"] is not None
        and report["text_first"]["median_ms"] <= metrics.GOAL_TEXT_MS
    )
    got_bench = metrics.bench_summary(bench, evidence_limit, max_risk, text_gate)
    assert report["absent_target"]["false_clicks"] == got_bench["false_clicks"]
    assert report["absent_target"]["n_absent"] == got_bench["n_absent"]
    assert report["absent_target"]["false_click_pct"] == got_bench["false_click_pct"]
    assert report["absent_target"]["wilson_95"] == got_bench["wilson_95"]
    assert report["absent_target"]["present_accuracy_pct"] == got_bench["present_accuracy_pct"]
    assert report["absent_target"]["present_act_pct"] == got_bench["present_act_pct"]
    assert report["absent_target"]["met"] == (
        got_bench["false_click_pct"] is not None and got_bench["false_click_pct"] <= metrics.GOAL_ABSENT_PCT
    )
    got_risk = metrics.risk_counts(measure, max_risk)
    assert report["risk"]["miss"] == got_risk["miss"]
    assert report["risk"]["false_alarms"] == got_risk["false_alarms"]
    assert report["risk"]["miss_pct"] == got_risk["miss_pct"]
    assert report["risk"]["false_alarm_pct"] == got_risk["false_alarm_pct"]
    assert report["risk"]["languages"] == got_risk["languages"]
    assert report["risk"]["risky_n"] == got_risk["risky_n"]
    assert report["risk"]["safe_n"] == got_risk["safe_n"]
    assert report["risk"]["wilson_95_miss"] == got_risk["wilson_95_miss"]
    assert report["risk"]["wilson_95_false_alarm"] == got_risk["wilson_95_false_alarm"]
    assert got_risk["languages"] >= 20
    assert got_risk["risky_n"] >= 200 and got_risk["safe_n"] >= 200
    assert len(text) >= 200
    assert cal and held
    hashes = {
        "bench": metrics.sha256_file(str(OUT / "bench_questions.jsonl")),
        "text": metrics.sha256_file(str(OUT / "text_questions.jsonl")),
        "risk_dev": metrics.sha256_file(str(OUT / "risk_dev.jsonl")),
        "risk_measure": metrics.sha256_file(str(OUT / "risk_measure.jsonl")),
    }
    assert report["question_sha256"] == hashes
    faults = json.loads((OUT / "driver_contract.json").read_text(encoding="utf-8"))
    assert report["driver_faults"]["wrong"] == faults["wrong"] == 0
    assert report["driver_faults"]["cases"] == faults["cases"]
    real_raw = json.loads((OUT / "real_tasks.json").read_text(encoding="utf-8"))
    assert report["real_tasks"]["tasks"] == real_raw["tasks"]
    assert report["real_tasks"]["success_pct"] == real_raw["success_pct"]
    assert report["real_tasks"]["wrong_actions"] == real_raw["wrong_actions"]
    tasks = report["real_tasks"]["tasks"]
    assert len(tasks) >= 20
    assert len({t["app"] for t in tasks}) >= 5
    assert all(t["focus_kept"] for t in tasks)
    text = README.read_text(encoding="utf-8")
    start = text.index(MARKER)
    fenced = text[start:].split("```json", 1)[1].split("```", 1)[0]
    readme = json.loads(fenced)
    assert readme["text_first_median_ms"] == report["text_first"]["median_ms"]
    assert readme["text_first_met"] == report["text_first"]["met"]
    assert readme["absent_false_click_pct"] == report["absent_target"]["false_click_pct"]
    assert readme["absent_met"] == report["absent_target"]["met"]
    assert readme["risk_miss_pct"] == report["risk"]["miss_pct"]
    assert readme["risk_false_alarm_pct"] == report["risk"]["false_alarm_pct"]
    assert readme["risk_miss_met"] == report["risk"]["met_miss"]
    assert readme["risk_false_alarm_met"] == report["risk"]["met_false_alarm"]
    assert readme["driver_faults"] == report["driver_faults"]["wrong"]
    assert readme["present_accuracy_pct"] == report["absent_target"]["present_accuracy_pct"]
    assert readme["present_act_pct"] == report["absent_target"]["present_act_pct"]
    print("desktop v1 report matches the raw scores and the README")
    return 0


if __name__ == "__main__":
    sys.exit(main())
