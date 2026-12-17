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
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "wsp-v2-report.json"
PROCEDURES = ("single", "short", "full", "swapped")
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


def default_files():
    return [ROOT / "README.md"] + sorted(ROOT.glob("artifacts/*/README.md"))


def check(files, arms):
    problems, pairs = [], 0
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for a, b in PAIR.findall(line):
                if a not in arms or b not in arms:
                    continue
                pairs += 1
                if mixed(a, b):
                    pa, pb = procedure(a), procedure(b)
                    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
                    problems.append(
                        f"{rel}:{lineno}: `{a}` ({pa or 'no procedure'}) compared with "
                        f"`{b}` ({pb or 'no procedure'}); compare arms of one procedure only"
                    )
    return problems, pairs


def main(argv):
    arms = set(json.loads(REPORT.read_text(encoding="utf-8"))["arms"])
    files = [Path(p).resolve() for p in argv] or default_files()
    problems, pairs = check(files, arms)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check_readme_comparisons: {len(problems)} mixed-procedure pair(s)", file=sys.stderr)
        return 1
    print(f"check_readme_comparisons: {pairs} arm pair(s) in {len(files)} file(s), all same-procedure")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
