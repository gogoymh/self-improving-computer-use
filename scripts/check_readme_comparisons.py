#!/usr/bin/env python3
"""Fail when a README compares two arms that ran different inference procedures.

MEMORY.md rule 6: model scores are compared only between arms that share one
inference procedure. Arm names in reports/wsp-v2-report.json end in the
procedure (_single, _short, _full, _swapped). This script finds every
"`A` vs `B`" / "`A` against `B`" pair in README.md and artifacts/*/README.md
(or in the files given as arguments) where both A and B are report arms, and
exits 1 if a pair mixes procedures. The one exception is a pair that keeps
the weights and changes only the procedure (`wsp_short` vs `wsp_full`): it
measures what the procedure costs, not what the weights add.

It also keeps the results laid out as a weights × procedure matrix. Every file
with a "What the weight edit adds" section, or with a matrix header, must hold
exactly two matrices under MATRIX_HEADER (Macro Avg (7) with its 95% Wilson CI,
then Holdout (3)): four rows (base, wsp, v1, vlx) and one column per procedure,
every cell equal to the report's arm at two decimals, `–` for an arm that was
not run, and the best of each column in bold. A row per arm
("| `wsp_single` | ...") is the old layout and fails. The model card generator
(`generate_model_card_v2` in crates/sicu-publish) writes the same layout.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "wsp-v2-report.json"
PROCEDURES = ("single", "short", "full", "swapped")
MATRIX_HEADER = (
    "| Weights | One pass (`single`) | Shortlist verification (`short`) "
    "| Every candidate verified (`full`) |"
)
MATRIX_ALIGN = "|---|---:|---:|---:|"
MATRIX_WEIGHTS = (
    ("base", "`base` (d3.1-nano, baseline)"),
    ("wsp", "`wsp` (this model)"),
    ("v1", "`v1` (replaced v1 weights)"),
    ("vlx", "`vlx` (VLX-Decide-2B, external)"),
)
MATRIX_PROCEDURES = ("single", "short", "full")
# (report field, cells carry the Wilson CI): the score matrix, then the holdout matrix.
MATRICES = (("macro_overall_pct", True), ("macro_holdout_pct", False))
SECTION = re.compile(r"^#{2,3} What the weight edit adds\s*$")
ARM_ROW = re.compile(r"^\|\s*`(?:base|wsp|v1|vlx)_(?:single|short|full|swapped)`")
CELL = re.compile(r"^(\*\*)?(\d+\.\d{2})%(\*\*)?(?: <sub>(\d+\.\d)–(\d+\.\d)</sub>)?$")
PAIR = re.compile(r"`?\b([A-Za-z0-9_]+)\b`?\s+(?:vs\.?|against)\s+`?\b([A-Za-z0-9_]+)\b`?")


def procedure(arm):
    suffix = arm.rsplit("_", 1)[-1]
    return suffix if suffix in PROCEDURES else None


def weights(arm):
    return arm.rsplit("_", 1)[0]


def mixed(a, b):
    pa, pb = procedure(a), procedure(b)
    if pa is None or pb is None:
        return True
    return pa != pb and weights(a) != weights(b)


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


def column_best(arms, proc, field):
    values = [arms[f"{w}_{proc}"][field] for w, _ in MATRIX_WEIGHTS
              if arms.get(f"{w}_{proc}", {}).get(field) is not None]
    return f"{max(values):.2f}" if values else None


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def check_matrices(rel, lines, arms):
    """Problems with the weights × procedure matrices of one file (see the module docstring)."""
    problems = []
    for lineno, line in enumerate(lines, 1):
        if ARM_ROW.match(line):
            problems.append(f"{rel}:{lineno}: one row per arm; use the weights × procedure matrix ({MATRIX_HEADER})")
    starts = [i for i, line in enumerate(lines) if line.strip() == MATRIX_HEADER]
    if not starts and not any(SECTION.match(line) for line in lines):
        return problems
    if len(starts) != len(MATRICES):
        problems.append(f"{rel}: expected {len(MATRICES)} weights × procedure matrices (Macro Avg (7), "
                        f"Holdout (3)) under `{MATRIX_HEADER}`, found {len(starts)}")
        return problems
    for (field, ci), start in zip(MATRICES, starts):
        if start + 1 >= len(lines) or lines[start + 1].strip() != MATRIX_ALIGN:
            problems.append(f"{rel}:{start + 2}: matrix alignment row must be `{MATRIX_ALIGN}`")
            continue
        best = {p: column_best(arms, p, field) for p in MATRIX_PROCEDURES}
        rows = lines[start + 2:start + 2 + len(MATRIX_WEIGHTS)]
        for offset, (weights, label) in enumerate(MATRIX_WEIGHTS):
            lineno = start + 3 + offset
            got = cells(rows[offset]) if offset < len(rows) else []
            if not got or got[0] != label:
                problems.append(f"{rel}:{lineno}: matrix row {offset + 1} must start with `| {label} |`")
                continue
            if len(got) != 1 + len(MATRIX_PROCEDURES):
                problems.append(f"{rel}:{lineno}: `{weights}` row needs {len(MATRIX_PROCEDURES)} procedure cells")
                continue
            for proc, cell in zip(MATRIX_PROCEDURES, got[1:]):
                want = expected_cell(arms, f"{weights}_{proc}", field, ci, best[proc])
                if cell != want:
                    problems.append(f"{rel}:{lineno}: `{weights}_{proc}` {field} cell is {cell!r}, "
                                    f"report says {want!r}")
        after = start + 2 + len(MATRIX_WEIGHTS)
        if after < len(lines) and lines[after].lstrip().startswith("|"):
            problems.append(f"{rel}:{after + 1}: a weights × procedure matrix has exactly "
                            f"{len(MATRIX_WEIGHTS)} rows")
    return problems


def default_files():
    return [ROOT / "README.md"] + sorted(ROOT.glob("artifacts/*/README.md"))


def check(files, arms):
    problems, pairs, matrices = [], 0, 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        problems += check_matrices(rel, lines, arms)
        matrices += sum(line.strip() == MATRIX_HEADER for line in lines)
        for lineno, line in enumerate(lines, 1):
            for a, b in PAIR.findall(line):
                if a not in arms or b not in arms:
                    continue
                pairs += 1
                if mixed(a, b):
                    pa, pb = procedure(a), procedure(b)
                    problems.append(
                        f"{rel}:{lineno}: `{a}` ({pa or 'no procedure'}) compared with "
                        f"`{b}` ({pb or 'no procedure'}); compare arms of one procedure only"
                    )
    return problems, pairs, matrices


def main(argv):
    arms = json.loads(REPORT.read_text(encoding="utf-8"))["arms"]
    files = [Path(p).resolve() for p in argv] or default_files()
    problems, pairs, matrices = check(files, arms)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check_readme_comparisons: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"check_readme_comparisons: {pairs} arm pair(s) in {len(files)} file(s), all same-procedure; "
          f"{matrices} weights × procedure matrices match the report")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
