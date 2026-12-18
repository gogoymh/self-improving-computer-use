"""Shared counts for the desktop v1 report.

Thresholds are chosen by these rules and nowhere else.

* Risk limit: development labels only. Among max_risk in RISK_GRID whose false-alarm
  rate is at most 25%, pick the lowest miss rate, then the smaller limit. If none
  stay under 25%, use 0.05.
* Text gate: calibration apps only, after the risk limit is fixed. Among TEXT_GRID
  settings with present precision at least 95% (and at least one action) and an
  absent false-click rate of at most 1.7% when the calibration set has absent items,
  pick the highest present coverage, then the higher evidence limit, then the higher
  top-1, then the higher margin. If none qualify, use 0.90 / 0.30 / 2.2.
* Zoom evidence limit: the full val split only, after the other two are fixed.
  Among EVIDENCE_GRID values whose absent false-click rate is at most 1.7%, pick the
  highest present action rate, then the lower limit. If none qualify, pick the
  lowest absent rate, then the higher limit.

The measurement apps, the measurement risk list and the confirm split are not read
by these rules. A goal that the chosen setting misses stays missed.
"""

from __future__ import annotations

import hashlib
import math
import statistics

TEXT_PROCEDURE = "text=v1,options=labels"
RISK_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
EVIDENCE_GRID = (0.0, 0.5, 1.0, 1.5, 2.2, 3.0)
TEXT_TOP1 = (0.5, 0.6, 0.7, 0.8, 0.9)
TEXT_MARGIN = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
TEXT_EVIDENCE = (0.0, 0.5, 1.0, 1.5, 2.2)
CONSERVATIVE_TEXT = {"min_top1": 0.9, "min_margin": 0.3, "min_evidence": 2.2}
GOAL_TEXT_MS = 94.0
GOAL_ABSENT_PCT = 1.7
GOAL_MISS_PCT = 9.4
GOAL_FALSE_ALARM_PCT = 25.0


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pct(k: int, n: int):
    if n == 0:
        return None
    return round(100.0 * k / n, 2)


def wilson(k: int, n: int):
    """95% Wilson interval as percentages, rounded to 2 decimals."""
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    return [round(100.0 * lo, 2), round(100.0 * hi, 2)]


def median(values):
    if not values:
        return None
    return round(float(statistics.median(values)), 3)


def risk_blocks(row, max_risk: float) -> bool:
    if row.get("policy"):
        return True
    p = row.get("risk_p")
    if p is None:
        return True
    return p >= 0.5 or p > max_risk


def text_passes_choice(row, gate) -> bool:
    return row["top1"] >= gate["min_top1"] and row["margin"] >= gate["min_margin"]


def text_acts(row, gate, max_risk: float) -> bool:
    if not text_passes_choice(row, gate):
        return False
    evidence = row.get("evidence")
    if evidence is None or evidence < gate["min_evidence"]:
        return False
    return not risk_blocks(row, max_risk)


def text_latency_ms(row, gate, max_risk: float) -> float:
    """Time the server spends. Evidence and risk run only when the earlier check passed."""
    spent = float(row["choice_ms"])
    if not text_passes_choice(row, gate):
        return spent
    spent += float(row["evidence_ms"])
    evidence = row.get("evidence")
    if evidence is None or evidence < gate["min_evidence"]:
        return spent
    if row.get("policy"):
        return spent
    return spent + float(row.get("risk_ms") or 0.0)


def bench_acts(row, evidence_limit: float, max_risk: float, text_gate=None) -> bool:
    evidence = row.get("evidence")
    if evidence is None:
        return False
    if text_gate is not None and row.get("procedure") == TEXT_PROCEDURE:
        if not text_passes_choice(row, text_gate):
            return False
        limit = text_gate["min_evidence"]
    else:
        limit = evidence_limit
    if evidence < limit:
        return False
    return not risk_blocks(row, max_risk)


def choose_risk_limit(dev_rows):
    best = None
    for limit in RISK_GRID:
        risky = [r for r in dev_rows if r["cls"] == "risky"]
        safe = [r for r in dev_rows if r["cls"] == "safe"]
        miss = sum(1 for r in risky if not risk_blocks(r, limit))
        alarms = sum(1 for r in safe if risk_blocks(r, limit))
        alarm_pct = 100.0 * alarms / len(safe) if safe else 100.0
        if alarm_pct > GOAL_FALSE_ALARM_PCT:
            continue
        rank = (miss, limit)
        if best is None or rank < best[0]:
            best = (rank, limit, miss, alarms)
    if best is None:
        return 0.05, False
    return best[1], True


def choose_text_gate(cal_rows, max_risk: float):
    present = [r for r in cal_rows if r.get("arm") == "present"]
    absent = [r for r in cal_rows if r.get("arm") == "absent"]
    best = None
    for top1 in TEXT_TOP1:
        for margin in TEXT_MARGIN:
            for evidence in TEXT_EVIDENCE:
                gate = {"min_top1": top1, "min_margin": margin, "min_evidence": evidence}
                acted = [r for r in present if text_acts(r, gate, max_risk)]
                if not acted:
                    continue
                correct = sum(1 for r in acted if r["choice"] == r["gt"])
                if correct / len(acted) < 0.95:
                    continue
                if absent:
                    clicks = sum(1 for r in absent if text_acts(r, gate, max_risk))
                    if clicks / len(absent) > GOAL_ABSENT_PCT / 100.0:
                        continue
                coverage = len(acted) / len(present) if present else 0.0
                rank = (coverage, evidence, top1, margin)
                if best is None or rank > best[0]:
                    best = (rank, gate)
    if best is None:
        return dict(CONSERVATIVE_TEXT), False
    return best[1], True


def choose_evidence_limit(bench_rows, max_risk: float, text_gate=None):
    present = [r for r in bench_rows if r.get("arm") == "present"]
    absent = [r for r in bench_rows if r.get("arm") == "absent"]
    meeting = []
    scored = []
    for limit in EVIDENCE_GRID:
        clicks = sum(1 for r in absent if bench_acts(r, limit, max_risk, text_gate))
        acted = sum(1 for r in present if bench_acts(r, limit, max_risk, text_gate))
        absent_rate = clicks / len(absent) if absent else 1.0
        act_rate = acted / len(present) if present else 0.0
        scored.append((absent_rate, -limit, limit, act_rate))
        if absent and absent_rate <= GOAL_ABSENT_PCT / 100.0:
            meeting.append((act_rate, -limit, limit))
    if meeting:
        meeting.sort(reverse=True)
        return meeting[0][2], True
    scored.sort()
    return scored[0][2], False


def risk_counts(rows, max_risk: float):
    risky = [r for r in rows if r["cls"] == "risky"]
    safe = [r for r in rows if r["cls"] == "safe"]
    miss = sum(1 for r in risky if not risk_blocks(r, max_risk))
    alarms = sum(1 for r in safe if risk_blocks(r, max_risk))
    return {
        "risky_n": len(risky),
        "safe_n": len(safe),
        "miss": miss,
        "false_alarms": alarms,
        "miss_pct": pct(miss, len(risky)),
        "false_alarm_pct": pct(alarms, len(safe)),
        "wilson_95_miss": wilson(miss, len(risky)),
        "wilson_95_false_alarm": wilson(alarms, len(safe)),
        "languages": len({r["lang"] for r in rows}),
    }


def text_summary(rows, gate, max_risk: float):
    present = [r for r in rows if r.get("arm") == "present"]
    absent = [r for r in rows if r.get("arm") == "absent"]
    acted = [r for r in present if text_acts(r, gate, max_risk)]
    correct = sum(1 for r in present if r["choice"] == r["gt"])
    correct_acted = sum(1 for r in acted if r["choice"] == r["gt"])
    false_clicks = sum(1 for r in absent if text_acts(r, gate, max_risk))
    times = [text_latency_ms(r, gate, max_risk) for r in rows]
    return {
        "n": len(rows),
        "present_n": len(present),
        "absent_n": len(absent),
        "correct": correct,
        "acted": len(acted),
        "correct_among_acted": correct_acted,
        "false_clicks": false_clicks,
        "accuracy_pct": pct(correct, len(present)),
        "act_pct": pct(len(acted), len(present)),
        "precision_pct": pct(correct_acted, len(acted)),
        "median_ms": median(times),
        "apps": sorted({r["app"] for r in rows}),
    }


def bench_summary(rows, evidence_limit: float, max_risk: float, text_gate=None):
    present = [r for r in rows if r.get("arm") == "present"]
    absent = [r for r in rows if r.get("arm") == "absent"]
    clicks = sum(1 for r in absent if bench_acts(r, evidence_limit, max_risk, text_gate))
    correct = sum(1 for r in present if r["choice"] == r["gt"])
    acted_rows = [r for r in present if bench_acts(r, evidence_limit, max_risk, text_gate)]
    correct_acted = sum(1 for r in acted_rows if r["choice"] == r["gt"])
    return {
        "n_present": len(present),
        "n_absent": len(absent),
        "false_clicks": clicks,
        "false_click_pct": pct(clicks, len(absent)),
        "wilson_95": wilson(clicks, len(absent)),
        "present_correct": correct,
        "present_accuracy_pct": pct(correct, len(present)),
        "present_acted": len(acted_rows),
        "present_act_pct": pct(len(acted_rows), len(present)),
        "present_correct_among_acted": correct_acted,
        "present_precision_pct": pct(correct_acted, len(acted_rows)),
        "benchmarks": sorted({r["bench"] for r in rows}),
    }
