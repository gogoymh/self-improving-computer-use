#!/usr/bin/env python3
"""Record the exact model, protocol and input identities before inference."""
import json
from pathlib import Path
import sys

from check_wcd87 import BBOX, ROOT, V1, digest, fingerprint, rows

work, base = map(Path, sys.argv[1:])
paths = [
    ROOT / name for name in ("protocol.md", "audit.json", "dev.jsonl", "test.jsonl")
] + [
    Path(name) for name in (
        "scripts/prepare_wcd87.py", "scripts/check_wcd87.py", "scripts/run_wcd87.sh",
        "crates/sicu-cli/examples/blind_locate.rs", "reports/lora-v1-report.json",
        "reports/split-manifest-v2.json", "recipes/gate-calibration.json", "Cargo.lock",
        "artifacts/screen-bbox-v1/BENCHMARK.json", "artifacts/screen-bbox-v1/PROVENANCE.json",
    )
]
lock = {
    "inputs": {str(path): digest(path) for path in paths},
    "v1": fingerprint(V1),
    "base": fingerprint(base),
    "detectors": {"initial": digest(work / "initial.safetensors"),
                  "tuned": digest(BBOX / "model.safetensors")},
    "pixels": {row["id"]: digest(work / split / (row["id"] + ".png"))
               for split in ("dev", "test") for row in rows(ROOT / f"{split}.jsonl")},
}
with (ROOT / "lock.json").open("x") as out:
    json.dump(lock, out, indent=2, sort_keys=True)
    out.write("\n")
