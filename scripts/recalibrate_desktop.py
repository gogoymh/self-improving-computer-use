"""Score the desktop questions, write the text and risk gates, then score the benchmark.

    python3 scripts/recalibrate_desktop.py --model-dir <checkpoint>

Text questions and both risk lists are scored first. Their thresholds are written
into recipes/gate-calibration.json and the example is rebuilt, so the benchmark
uses the text gate that will ship. The zoom evidence limit is chosen afterwards
by scripts/build_desktop_v1_report.py from the recorded margins. The measurement
risk list and the confirm split are not used to choose a threshold.

Each finished file is written under reports/desktop-v1/partial-*.jsonl, so a
stopped run continues from the files that are already complete.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desktop_v1_metrics as metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "desktop-v1"
EXAMPLE = ROOT / "target/release/examples/desktop_measure"
GATE = ROOT / "recipes" / "gate-calibration.json"
KEEP = ("id", "op", "arm", "gt", "split", "app", "bench", "list", "cls", "lang")
BEFORE_BENCH = ("text_questions.jsonl", "risk_dev.jsonl", "risk_measure.jsonl")
BENCH = "bench_questions.jsonl"
RISK_PROCEDURE = "risk=v1,orders=2"


def score(binary: Path, model: str, questions: Path, device: str, dest: Path) -> list:
    done = _done(dest)
    pending = []
    for line in questions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        question = json.loads(line)
        if question.get("id") not in done:
            pending.append(question)
    rows = list(done.values())
    if not pending:
        print(f"{questions.name} already scored ({len(rows)})", file=sys.stderr, flush=True)
        return rows
    proc = subprocess.Popen(
        [str(binary), "--model-dir", model, "--device", device],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    ready_line = proc.stdout.readline()
    if not ready_line:
        _child_died("startup", proc.poll())
    ready = json.loads(ready_line)
    got = ready.get("device")
    if device != "auto" and got != device:
        raise SystemExit(
            f"scorer device is {got!r}, expected {device!r}; rebuild desktop_measure with that feature"
        )
    checkpoint = ready["checkpoint"]
    stale = {r.get("checkpoint") for r in rows} - {checkpoint}
    if stale:
        proc.kill()
        raise SystemExit(
            f"{dest} holds rows of another checkpoint {sorted(map(str, stale))}; "
            "move it away before scoring this checkpoint"
        )
    warmup = {
        "op": "text",
        "id": "warmup",
        "state": "Desktop app.",
        "instruction": "Click OK",
        "candidates": [
            {"id": "a", "label": "OK"},
            {"id": "b", "label": "Cancel"},
        ],
    }
    proc.stdin.write(json.dumps(warmup) + "\n")
    proc.stdin.flush()
    if not proc.stdout.readline():
        _child_died("warmup", proc.poll())
    dest.parent.mkdir(parents=True, exist_ok=True)
    asked = len(rows)
    with dest.open("a", encoding="utf-8") as handle:
        for question in pending:
            payload = {
                k: question[k]
                for k in ("op", "id", "state", "instruction", "image", "candidates", "label", "role")
                if k in question
            }
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                _child_died(f"after {asked} rows", proc.poll())
            answer = json.loads(line)
            if answer.get("error"):
                raise SystemExit(f"the scorer failed on {question.get('id')} ({question.get('op')})")
            merged = {k: question[k] for k in KEEP if k in question}
            merged.update(answer)
            merged["checkpoint"] = checkpoint
            handle.write(json.dumps(merged, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(merged)
            asked += 1
            if asked % 25 == 0:
                rss = _rss(proc.pid)
                print(f"scored {questions.name} {asked} rss_mb {rss}", file=sys.stderr, flush=True)
    proc.stdin.close()
    proc.wait(timeout=30)
    print(f"finished {questions.name} {len(rows)}", file=sys.stderr, flush=True)
    return rows


def _child_died(where: str, status: int | None) -> None:
    print(f"the scorer exited {where} with {status}", file=sys.stderr, flush=True)
    # 75 means the model process was signaled. Finished rows are on disk, so a
    # later run of this script continues. A wrong answer is exit 1.
    raise SystemExit(75 if status is not None and status < 0 else 1)


def _done(path: Path) -> dict:
    found = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id") and "error" not in row:
            found[row["id"]] = row
    return found


def _rss(pid: int):
    done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    try:
        return round(int(done.stdout.strip()) / 1024, 1)
    except ValueError:
        return None


def _record_load() -> None:
    done = subprocess.run(["ps", "-ax", "-o", "pid=,rss=,%cpu=,command="], capture_output=True, text=True)
    lines = []
    for line in done.stdout.splitlines():
        lower = line.lower()
        if "cargo" in lower or "lora" in lower or "sicu tune" in lower:
            lines.append(" ".join(line.split())[:180])
    (OUT / "load.json").write_text(
        json.dumps({"others_at_start": lines[:40]}, indent=2) + "\n", encoding="utf-8"
    )


def _install_text_risk_gate(rows: list) -> None:
    dev = [r for r in rows if r.get("op") == "risk" and r.get("list") == "dev"]
    cal = [r for r in rows if r.get("op") == "text" and r.get("split") == "cal"]
    checkpoint = next(r["checkpoint"] for r in rows if r.get("checkpoint"))
    max_risk, risk_ok = metrics.choose_risk_limit(dev)
    text_gate, text_ok = metrics.choose_text_gate(cal, max_risk)
    book = json.loads(GATE.read_text(encoding="utf-8"))
    # Keyed by procedure and checkpoint: other checkpoints' entries are records and stay.
    def other(e, procedure):
        return (e.get("procedure"), e.get("checkpoint_sha256")) != (procedure, checkpoint)

    book["entries"] = [e for e in book["entries"] if other(e, metrics.TEXT_PROCEDURE)]
    book["entries"].append({
        "procedure": metrics.TEXT_PROCEDURE,
        "checkpoint_sha256": checkpoint,
        "min_top1": text_gate["min_top1"],
        "min_margin": text_gate["min_margin"],
        "min_evidence": text_gate["min_evidence"],
        "calibrated_on": "val",
        "samples": len(cal),
        "note": "text procedure; thresholds chosen on the calibration apps only",
    })
    book["risk"] = [r for r in book.get("risk", []) if other(r, RISK_PROCEDURE)]
    book["risk"].append({
        "procedure": RISK_PROCEDURE,
        "checkpoint_sha256": checkpoint,
        "max_risk": max_risk,
        "calibrated_on": "dev",
        "samples": len(dev),
        "note": "limit chosen on the dev list; the menu-string list was not used",
    })
    GATE.write_text(json.dumps(book, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({
            "checkpoint": checkpoint,
            "max_risk": max_risk,
            "risk_constraint_met_on_dev": risk_ok,
            "text_gate": text_gate,
            "text_constraint_met_on_cal": text_ok,
            "cal": len(cal),
            "dev": len(dev),
        }),
        flush=True,
    )


def _rebuild() -> None:
    print("rebuilding desktop_measure so the text gate is compiled in", file=sys.stderr, flush=True)
    cmd = ["cargo", "build", "--release", "-p", "sicu-mcp", "--example", "desktop_measure"]
    # Without this feature, `--device metal` falls back to the CPU and the text
    # median is about a second. Linux and Windows builds leave the feature off.
    if sys.platform == "darwin":
        cmd.extend(["--features", "metal"])
    subprocess.run(cmd, check=True)


def _merge(names: list[str]) -> None:
    out = OUT / "scores.jsonl"
    count = 0
    with out.open("w", encoding="utf-8") as handle:
        for name in names:
            part = OUT / f"partial-{name}"
            for line in part.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    handle.write(line + "\n")
                    count += 1
    print(f"wrote {out} {count}", file=sys.stderr, flush=True)


def _on_signal(signum, _frame) -> None:
    print(f"signal {signum}", file=sys.stderr, flush=True)
    raise SystemExit(128 + signum)


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGHUP, _on_signal)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--binary", default=str(EXAMPLE))
    args = parser.parse_args()
    os.chdir(ROOT)
    binary = Path(args.binary)
    if not binary.is_file():
        raise SystemExit(f"missing {binary}; build it with cargo build --release -p sicu-mcp --examples")
    OUT.mkdir(parents=True, exist_ok=True)
    _record_load()
    early = []
    for name in BEFORE_BENCH:
        path = OUT / name
        if not path.is_file():
            raise SystemExit(f"missing {path}; run scripts/prepare_desktop_v1.py first")
        print(f"scoring {name}", file=sys.stderr, flush=True)
        early.extend(score(binary, args.model_dir, path, args.device, OUT / f"partial-{name}"))
    checkpoints = {r.get("checkpoint") for r in early}
    if len(checkpoints) != 1:
        raise SystemExit(f"scored rows come from several checkpoints {sorted(map(str, checkpoints))}")
    _install_text_risk_gate(early)
    _rebuild()
    bench = OUT / BENCH
    if not bench.is_file():
        raise SystemExit(f"missing {bench}; run scripts/prepare_desktop_v1.py first")
    print(f"scoring {BENCH}", file=sys.stderr, flush=True)
    bench_rows = score(binary, args.model_dir, bench, args.device, OUT / f"partial-{BENCH}")
    if {r.get("checkpoint") for r in bench_rows} != checkpoints:
        raise SystemExit("benchmark rows come from another checkpoint than the gate rows")
    _merge([*BEFORE_BENCH, BENCH])
    return 0


if __name__ == "__main__":
    sys.exit(main())
