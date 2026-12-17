#!/usr/bin/env python3
"""Fail when README.md or a model card drifts from the paper-style results tables.

Every file with a "What the weight edit adds" section, or with a results header, must hold exactly
two tables under MATRIX_HEADER (Macro Avg (7) with its 95% Wilson CI, then Holdout (3)). Columns are
inference procedures (MEMORY.md rule 6: scores are compared only within one procedure); rows are in
paper order, the comparison model first, then the base, then this model last under its public name,
then the Δ row (this model minus the base per column, `†` where the paired exact McNemar test of the
score table has p < 0.05). Every cell must equal the report's arm at two decimals, `–` for an arm that
was not run, with the best of each column in bold.

Internal arm names (`wsp_single`, `base_full`, a row labelled `` `wsp` ``, ...) stay in
reports/wsp-v2-report.json: any of them in a checked file fails. The model card generator
(`generate_model_card_v2` in crates/sicu-publish) writes the same tables.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "wsp-v2-report.json"
MATRIX_HEADER = "| Model | One pass | Shortlist verification | Every candidate verified |"
MATRIX_ALIGN = "|---|---:|---:|---:|"
# Paper order: comparison model, base, ours last. (arm-name prefix, public label)
MATRIX_ROWS = (
    ("vlx", "VLX-Decide-2B"),
    ("base", "d3.1-nano (base)"),
    ("wsp", "**computer-use-2b-v1 (ours)**"),
)
OURS, BASE = "wsp", "base"
DELTA_LABEL = "Δ vs. d3.1-nano"
MATRIX_PROCEDURES = ("single", "short", "full")
# (report field, cells carry the Wilson CI, Δ carries the significance mark): score, then holdout.
MATRICES = (("macro_overall_pct", True, True), ("macro_holdout_pct", False, False))
SECTION = re.compile(r"^#{2,3} What the weight edit adds\s*$")
INTERNAL_ROW = re.compile(r"^\|\s*`(?:base|wsp|v1|vlx)`")
ORDER = " → ".join(label for _, label in MATRIX_ROWS) + f" → {DELTA_LABEL}"


def fmt_signed(v):
    s = f"{abs(v):.2f}"
    return f"−{s}" if v < 0 and s != "0.00" else f"+{s}"


def expected_cell(arms, arm, field, ci, best):
    """The cell the generator writes for one arm, or `–` when the arm was not run."""
    a = arms.get(arm)
    if a is None or a.get(field) is None:
        return "–"
    shown = f"{a[field]:.2f}"
    cell = f"**{shown}%**" if shown == best else f"{shown}%"
    if ci and a.get("wilson_low_pct") is not None and a.get("wilson_high_pct") is not None:
        cell += f" <sub>{a['wilson_low_pct']:.1f}–{a['wilson_high_pct']:.1f}</sub>"
    return cell


def expected_delta(report, proc, field, tested):
    arms = report["arms"]
    ours, base = arms.get(f"{OURS}_{proc}", {}).get(field), arms.get(f"{BASE}_{proc}", {}).get(field)
    if ours is None or base is None:
        return "–"
    mark = ""
    if tested:
        for c in report.get("paired_comparisons", []):
            if (c.get("baseline"), c.get("candidate")) == (f"{BASE}_{proc}", f"{OURS}_{proc}") \
                    and c.get("p_value", 1.0) < 0.05:
                mark = "†"
    return fmt_signed(ours - base) + mark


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
    labels = [label for _, label in MATRIX_ROWS] + [DELTA_LABEL]
    for (field, ci, tested), start in zip(MATRICES, starts):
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
                if label == DELTA_LABEL:
                    want = expected_delta(report, proc, field, tested)
                else:
                    weights = MATRIX_ROWS[offset][0]
                    want = expected_cell(arms, f"{weights}_{proc}", field, ci, best[proc])
                if cell != want:
                    problems.append(f"{rel}:{lineno}: `{label}` {proc} {field} cell is {cell!r}, "
                                    f"report says {want!r}")
        after = start + 2 + len(labels)
        if after < len(lines) and lines[after].lstrip().startswith("|"):
            problems.append(f"{rel}:{after + 1}: a results table has exactly {len(labels)} rows "
                            f"({ORDER})")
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
        tables += sum(line.strip() == MATRIX_HEADER for line in lines)
    return problems, tables


def main(argv):
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    files = [Path(p).resolve() for p in argv] or default_files()
    problems, tables = check(files, report)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check_readme_comparisons: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"check_readme_comparisons: {len(files)} file(s), no internal arm names; "
          f"{tables} results tables match the report, ours last")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
