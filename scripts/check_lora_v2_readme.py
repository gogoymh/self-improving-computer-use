#!/usr/bin/env python3
"""README states the lora-v2 val measurements that reports/lora-v2-report.json records.

The published comparison tables stay on scripts/check_readme_comparisons.py. This check is the
part that did not exist before the scale sweep: every merge-scale attempt's Shortlist and
swapped-instruction accuracy appears in README.md, and the publish flag matches that file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "lora-v2-report.json"
README = ROOT / "README.md"


def main() -> int:
    report = json.loads(REPORT.read_text())
    text = README.read_text()
    publish = report["publish"]
    required = {
        "val_gate_adopted",
        "shortcut_detected",
        "confirm_comparison_met",
        "published",
        "reasons",
    }
    missing = required - set(publish)
    if missing:
        print(f"check_lora_v2_readme: publish is missing {sorted(missing)}", file=sys.stderr)
        return 1
    scales = [a for a in report["attempts"] if a.get("kind") == "merge_scale"]
    if len(scales) < 3:
        print(f"check_lora_v2_readme: {len(scales)} merge scales, want the 0.25, 0.5 and 0.75 runs", file=sys.stderr)
        return 1
    for attempt in scales:
        for key in ("shortlist", "swapped"):
            token = f"{attempt[key]['candidate_pct']:.2f}"
            if token not in text:
                print(f"check_lora_v2_readme: README has no {token} from {attempt['name']} {key}", file=sys.stderr)
                return 1
    consistent = publish["published"] == (
        publish["val_gate_adopted"]
        and not publish["shortcut_detected"]
        and publish["confirm_comparison_met"]
    )
    if not consistent:
        print("check_lora_v2_readme: published does not match the three publish rules", file=sys.stderr)
        return 1
    if not publish["published"] and "not published" not in text.lower():
        print("check_lora_v2_readme: the report did not publish, and README does not say so", file=sys.stderr)
        return 1
    print(
        f"check_lora_v2_readme: ok, {len(scales)} merge scales in README, "
        f"published={publish['published']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
