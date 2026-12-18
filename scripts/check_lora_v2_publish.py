#!/usr/bin/env python3
"""The lora-v2 publish decision matches its rule, and README says whether it shipped.

Run scripts/check_hf_sync.py --require-network in front of this. Hugging Face stays equal to
artifacts/v1 either way; what the base commit does not have is this report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    report = json.loads((ROOT / "reports" / "lora-v2-report.json").read_text())
    readme = (ROOT / "README.md").read_text().lower()
    publish = report["publish"]
    rule = (
        publish["val_gate_adopted"]
        and not publish["shortcut_detected"]
        and publish["confirm_comparison_met"]
    )
    if publish["published"] != rule:
        print(
            "check_lora_v2_publish: published="
            f"{publish['published']} but the three rules are {rule}",
            file=sys.stderr,
        )
        return 1
    if publish["published"]:
        if "not published" in readme and "none is published" not in readme:
            print("check_lora_v2_publish: report published, README still says it did not", file=sys.stderr)
            return 1
    elif "not published" not in readme:
        print("check_lora_v2_publish: report kept the model private, README does not say so", file=sys.stderr)
        return 1
    print(f"check_lora_v2_publish: ok, published={publish['published']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
