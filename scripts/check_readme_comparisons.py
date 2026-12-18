#!/usr/bin/env python3
"""Fail when README.md or a model card drifts from the paper-style results tables.

Every file with a "What the weight edit adds" section, or with a results header, must hold exactly
two tables under MATRIX_HEADER (Macro Avg (7) with its 95% Wilson CI, then Holdout (3)). Columns are
inference procedures (MEMORY.md rule 6: scores are compared only within one procedure); rows are in
paper order, the comparison model first, then the base, then this model last under its public name,
with no Δ row. Every model is measured with every procedure: each model × procedure cell needs its
arm in the report, a blank cell (`–`) fails, and every cell must equal the report's arm at two
decimals, with the best of each column in bold.

Under the score table sits one per-benchmark table (`BENCH_HEADER`): a bold separator row per
procedure, then the same three models in the same order, each cell the report's accuracy % at one
decimal (Avg is Macro Avg (7)), the best of each column within a procedure in bold, no blank cell.
The line above it states n per benchmark; the holdout footnote and the GUI-360° line follow it.

Internal arm names (`wsp_single`, `base_full`, a row labelled `` `wsp` ``, ...) stay in
the JSON reports: any of them in a checked file fails. The model card generator
(`generate_model_card_v2` in crates/sicu-publish) writes the same tables.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "wsp-v2-report.json"
LORA_REPORT = ROOT / "reports" / "lora-v1-report.json"
MATRIX_HEADER = "| Model | One pass | Shortlist verification | Every candidate verified |"
MATRIX_ALIGN = "|---|---:|---:|---:|"
# Paper order: comparison model, base, ours last. (arm-name prefix, public label)
MATRIX_ROWS = (
    ("vlx", "VLX-Decide-2B"),
    ("base", "d3.1-nano (base)"),
    ("lora", "**computer-use-2b-v1 (ours)**"),
)
MATRIX_PROCEDURES = ("single", "short", "full")
# (report field, cells carry the Wilson CI): score, then holdout.
MATRICES = (("macro_overall_pct", True), ("macro_holdout_pct", False))
# Per-benchmark table: (report key, public name, holdout) in column order.
BENCH_COLUMNS = (
    ("ScreenSpotV2", "ScreenSpot-v2", False),
    ("ScreenSpotPro", "ScreenSpot-Pro", False),
    ("OSWorldG", "OSWorld-G", False),
    ("MultimodalMind2Web", "Mind2Web", False),
    ("UiVision", "UI-Vision", True),
    ("VenusBenchGd", "VenusBench-GD", True),
    ("OmniAct", "OmniAct", True),
)
BENCH_HEADER = ("| Model | " + " | ".join(f"{name}{'*' if hold else ''}" for _, name, hold in BENCH_COLUMNS)
                + " | Avg |")
BENCH_ALIGN = "|---|" + "---:|" * (len(BENCH_COLUMNS) + 1)
PROCEDURE_NAMES = {"single": "One pass", "short": "Shortlist verification", "full": "Every candidate verified"}
BENCH_FOOTNOTE = "\\* Holdout benchmark, never used for fitting the weights."
GUI360_NOTE = "GUI-360°, in the earlier `test` split, is not in the confirm split"
SECTION = re.compile(r"^#{2,3} What the weight edit adds\s*$")
INTERNAL_ROW = re.compile(r"^\|\s*`(?:base|wsp|v1|vlx)`")
ORDER = " → ".join(label for _, label in MATRIX_ROWS)
BLANK = "–"


def expected_cell(arms, arm, field, ci, best):
    """The cell the generator writes for one arm, or `–` when the arm was not run."""
    a = arms.get(arm)
    if a is None or a.get(field) is None:
        return "–"
    shown = f"{a[field]:.2f}"
    cell = f"**{shown}%**" if shown == best else f"{shown}%"
    if ci and a.get("wilson_low_pct") is not None and a.get("wilson_high_pct") is not None:
        cell += f" <sub>[{a['wilson_low_pct']:.1f}, {a['wilson_high_pct']:.1f}]</sub>"
    return cell


def missing_arms(arms):
    """Model × procedure cells of the tables whose arm the report lacks: each is a blank cell."""
    return [f"{w}_{p}" for w, _ in MATRIX_ROWS for p in MATRIX_PROCEDURES
            if any(arms.get(f"{w}_{p}", {}).get(f) is None for f, _ in MATRICES)]


def column_best(arms, proc, field):
    values = [arms[f"{w}_{proc}"][field] for w, _ in MATRIX_ROWS
              if arms.get(f"{w}_{proc}", {}).get(field) is not None]
    return f"{max(values):.2f}" if values else None


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def check_names(rel, lines, arms):
    """Internal arm names belong to the report, never to a public file."""
    names = re.compile(r"\b(" + "|".join(sorted(map(re.escape, arms), key=len, reverse=True)) + r")\b")
    problems = []
    for lineno, line in enumerate(lines, 1):
        found = sorted(set(names.findall(line)))
        if found:
            problems.append(f"{rel}:{lineno}: internal arm name(s) {', '.join(found)}; "
                            "write the model and procedure names")
        if INTERNAL_ROW.match(line):
            problems.append(f"{rel}:{lineno}: row labelled with an internal weights name; "
                            f"use the public names ({ORDER})")
    return problems


def check_matrices(rel, lines, report):
    """Problems with the results tables of one file (see the module docstring)."""
    arms = report["arms"]
    problems = []
    starts = [i for i, line in enumerate(lines) if line.strip() == MATRIX_HEADER]
    if not starts and not any(SECTION.match(line) for line in lines):
        return problems
    if len(starts) != len(MATRICES):
        problems.append(f"{rel}: expected {len(MATRICES)} results tables (Macro Avg (7), Holdout (3)) "
                        f"under `{MATRIX_HEADER}`, found {len(starts)}")
        return problems
    labels = [label for _, label in MATRIX_ROWS]
    for (field, ci), start in zip(MATRICES, starts):
        if start + 1 >= len(lines) or lines[start + 1].strip() != MATRIX_ALIGN:
            problems.append(f"{rel}:{start + 2}: table alignment row must be `{MATRIX_ALIGN}`")
            continue
        best = {p: column_best(arms, p, field) for p in MATRIX_PROCEDURES}
        rows = lines[start + 2:start + 2 + len(labels)]
        for offset, label in enumerate(labels):
            lineno = start + 3 + offset
            got = cells(rows[offset]) if offset < len(rows) else []
            if not got or got[0] != label:
                problems.append(f"{rel}:{lineno}: row {offset + 1} must start with `| {label} |` "
                                f"(order: {ORDER})")
                continue
            if len(got) != 1 + len(MATRIX_PROCEDURES):
                problems.append(f"{rel}:{lineno}: `{label}` row needs {len(MATRIX_PROCEDURES)} procedure cells")
                continue
            for proc, cell in zip(MATRIX_PROCEDURES, got[1:]):
                weights = MATRIX_ROWS[offset][0]
                if cell == BLANK:
                    problems.append(f"{rel}:{lineno}: `{label}` {proc} cell is blank (`{BLANK}`); "
                                    "measure every model with every procedure")
                    continue
                want = expected_cell(arms, f"{weights}_{proc}", field, ci, best[proc])
                if cell != want:
                    problems.append(f"{rel}:{lineno}: `{label}` {proc} {field} cell is {cell!r}, "
                                    f"report says {want!r}")
        after = start + 2 + len(labels)
        if after < len(lines) and lines[after].lstrip().startswith("|"):
            problems.append(f"{rel}:{after + 1}: a results table has exactly {len(labels)} rows "
                            f"({ORDER})")
    return problems


def bench_values(arms, arm):
    """Accuracy % per benchmark, then Avg (Macro Avg (7)), or None when the report lacks one."""
    a = arms.get(arm) or {}
    values = [(a.get("benchmarks") or {}).get(key, {}).get("accuracy_pct") for key, _, _ in BENCH_COLUMNS]
    values.append(a.get("macro_overall_pct"))
    return None if any(v is None for v in values) else values


def bench_sample_counts(arms):
    return {b.get("sample_count") for w, _ in MATRIX_ROWS for p in MATRIX_PROCEDURES
            for key, _, _ in BENCH_COLUMNS
            for b in [((arms.get(f"{w}_{p}") or {}).get("benchmarks") or {}).get(key, {})]}


def check_benchmark_table(rel, lines, report):
    """Problems with the per-benchmark table of one file (see the module docstring)."""
    arms = report["arms"]
    starts = [i for i, line in enumerate(lines) if line.strip() == BENCH_HEADER]
    if len(starts) != 1:
        return [f"{rel}: expected 1 per-benchmark table under `{BENCH_HEADER}`, found {len(starts)}"]
    start = starts[0]
    problems = []
    if start + 1 >= len(lines) or lines[start + 1].strip() != BENCH_ALIGN:
        return [f"{rel}:{start + 2}: per-benchmark alignment row must be `{BENCH_ALIGN}`"]
    counts = bench_sample_counts(arms)
    intro = lines[start - 2] if start >= 2 else ""
    if len(counts) != 1 or f"n = {next(iter(counts))} per benchmark" not in intro:
        problems.append(f"{rel}:{start - 1}: the line above the per-benchmark table must state "
                        f"`n = <count> per benchmark` from the report (counts: {sorted(map(str, counts))})")
    i = start + 2
    for proc in MATRIX_PROCEDURES:
        sep = f"| **{PROCEDURE_NAMES[proc]}** |"
        if i >= len(lines) or not lines[i].strip().startswith(sep) or any(cells(lines[i])[1:]):
            problems.append(f"{rel}:{i + 1}: per-benchmark separator row must be `{sep}` with empty cells "
                            "(groups: " + ", ".join(PROCEDURE_NAMES[p] for p in MATRIX_PROCEDURES) + ")")
            return problems
        i += 1
        values = {w: bench_values(arms, f"{w}_{proc}") for w, _ in MATRIX_ROWS}
        for w, v in values.items():
            if v is not None and abs(sum(v[:-1]) / len(BENCH_COLUMNS) - v[-1]) > 0.01:
                problems.append(f"{LORA_REPORT.name if w == 'lora' else REPORT.name}: arms.{w}_{proc} macro_overall_pct {v[-1]} is not the mean "
                                "of its benchmark accuracies")
        measured = [v for v in values.values() if v is not None]
        best = [f"{max(v[c] for v in measured):.1f}" for c in range(len(BENCH_COLUMNS) + 1)] if measured else []
        for weights, label in MATRIX_ROWS:
            got = cells(lines[i]) if i < len(lines) and lines[i].lstrip().startswith("|") else []
            if not got or got[0] != label:
                problems.append(f"{rel}:{i + 1}: per-benchmark row in {PROCEDURE_NAMES[proc]} must start "
                                f"with `| {label} |` (order: {ORDER})")
                return problems
            if len(got) != len(BENCH_COLUMNS) + 2:
                problems.append(f"{rel}:{i + 1}: `{label}` per-benchmark row needs "
                                f"{len(BENCH_COLUMNS) + 1} cells")
            elif any(c in ("", BLANK) for c in got[1:]):
                problems.append(f"{rel}:{i + 1}: `{label}` {PROCEDURE_NAMES[proc]} per-benchmark row has a "
                                f"blank cell; measure every model with every procedure")
            elif values[weights] is None:
                problems.append(f"{rel}:{i + 1}: report lacks per-benchmark scores of `{weights}_{proc}`")
            else:
                for c, (cell, v) in enumerate(zip(got[1:], values[weights])):
                    shown = f"{v:.1f}"
                    want = f"**{shown}**" if shown == best[c] else shown
                    name = BENCH_COLUMNS[c][1] if c < len(BENCH_COLUMNS) else "Avg"
                    if cell != want:
                        problems.append(f"{rel}:{i + 1}: `{label}` {PROCEDURE_NAMES[proc]} {name} cell is "
                                        f"{cell!r}, report says {want!r}")
            i += 1
    if i < len(lines) and lines[i].lstrip().startswith("|"):
        problems.append(f"{rel}:{i + 1}: the per-benchmark table has exactly "
                        f"{len(MATRIX_PROCEDURES) * (len(MATRIX_ROWS) + 1)} rows")
    tail = lines[i:i + 6]
    if not any(line.strip().startswith(BENCH_FOOTNOTE) for line in tail):
        problems.append(f"{rel}:{i + 1}: the holdout footnote `{BENCH_FOOTNOTE}` must follow the "
                        "per-benchmark table")
    if not any(line.startswith(GUI360_NOTE) for line in tail):
        problems.append(f"{rel}:{i + 1}: say under the per-benchmark table that GUI-360° is not in the "
                        "confirm split and why")
    return problems


def default_files():
    return [ROOT / "README.md"] + sorted(ROOT.glob("artifacts/*/README.md"))


def check(files, report):
    problems, tables = [], 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        problems += check_names(rel, lines, report["arms"])
        problems += check_matrices(rel, lines, report)
        if any(line.strip() == MATRIX_HEADER for line in lines) or any(
                line.strip() == BENCH_HEADER for line in lines):
            problems += check_benchmark_table(rel, lines, report)
        tables += sum(line.strip() == MATRIX_HEADER for line in lines)
    return problems, tables


def main(argv):
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    lora = json.loads(LORA_REPORT.read_text(encoding="utf-8"))
    report["arms"].update({name: arm for name, arm in lora["arms"].items()
                           if name.startswith("lora_")})
    files = [Path(p).resolve() for p in argv] or default_files()
    problems, tables = check(files, report)
    if tables:
        problems += [f"{REPORT.relative_to(ROOT)}: arms.{arm} is missing, so its table cell would be blank; "
                     "run it with `sicu confirm_eval` (resume runs only missing arms)"
                     for arm in missing_arms(report["arms"])]
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check_readme_comparisons: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"check_readme_comparisons: {len(files)} file(s), no internal arm names; "
          f"{tables} results tables and their per-benchmark tables match the report, ours last")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
