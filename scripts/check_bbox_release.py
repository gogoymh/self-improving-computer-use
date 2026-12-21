#!/usr/bin/env python3
"""Verify the screen-bbox-v1 release package and its Hugging Face copy.

  package               data/cache/screen-bbox-v1-release/: every file, MODEL_MANIFEST.json
                        SHA-256 and bytes, the committed metadata mirror in reports/yolox-release/,
                        BENCHMARK.json rescored from the sealed predictions, README.md generated
                        from BENCHMARK.json, and the weights reloaded for inference.
  hub [--require-network]
                        the latest commit of preconquer/screen-bbox-v1: file list, sizes, LFS
                        SHA-256 and README.md bytes against MODEL_MANIFEST.json and the
                        reports/yolox-release/hub.json receipt.

Exit 0 when everything matches (hub without network prints "skip" unless --require-network).
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_hf_sync import Offline, fetch, git_blob_id, hub_tree, sha256_path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "data/cache/screen-bbox-v1-release"
PUBLIC = ROOT / "reports/yolox-release"
REPO_ID = "preconquer/screen-bbox-v1"
FILES = {"model.safetensors", "MODEL_MANIFEST.json", "PROVENANCE.json", "BENCHMARK.json", "README.md", "LICENSE", "NOTICE"}
MIRRORED = ("MODEL_MANIFEST.json", "PROVENANCE.json", "BENCHMARK.json", "README.md", "NOTICE")
FORBIDDEN = re.compile(r"\bFree\b|\bC-\d+\b|\bwcd\d+|\bwsp_|\bvlx_|\bv1_|\barm\b", re.I)


def fail(errors):
    for error in errors:
        print(f"FAIL {error}")
    if errors:
        sys.exit(1)


def load(path):
    return json.loads(Path(path).read_bytes())


def binary(name):
    for path in (ROOT / "data/cache/wcd103/bin" / name, ROOT / "target/release" / name,
                 ROOT / "target/release/examples" / name):
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def check_package():
    errors = []
    if not RELEASE.is_dir():
        fail([f"{RELEASE} is missing; run scripts/run_yolox_release.py package"])
    present = {p.name for p in RELEASE.iterdir()}
    if present != FILES:
        errors.append(f"package files {sorted(present)} != {sorted(FILES)}")
    manifest = load(RELEASE / "MODEL_MANIFEST.json")
    if manifest.get("repo_id") != REPO_ID or manifest.get("license") != "apache-2.0":
        errors.append("manifest repo_id or license")
    listed = set(manifest["files_sha256"])
    if listed != FILES - {"MODEL_MANIFEST.json"} or listed != set(manifest["files_bytes"]):
        errors.append(f"manifest lists {sorted(listed)}")
    for name in sorted(listed & present):
        path = RELEASE / name
        if path.stat().st_size != manifest["files_bytes"][name]:
            errors.append(f"{name}: {path.stat().st_size} bytes, manifest says {manifest['files_bytes'][name]}")
        if sha256_path(path) != manifest["files_sha256"][name]:
            errors.append(f"{name}: SHA-256 differs from the manifest")
    for name in MIRRORED:
        if (PUBLIC / name).read_bytes() != (RELEASE / name).read_bytes():
            errors.append(f"reports/yolox-release/{name} differs from the package")

    weights = manifest["files_sha256"]["model.safetensors"]
    benchmark = load(RELEASE / "BENCHMARK.json")
    provenance = load(RELEASE / "PROVENANCE.json")
    if benchmark["model"]["weights_sha256"] != weights:
        errors.append("BENCHMARK.json scores other weights")
    if provenance["files"]["model.safetensors"]["sha256"] != weights or provenance["architecture"] != "yolox_s_ui_v2":
        errors.append("PROVENANCE.json describes other weights")
    if provenance["license"] != "apache-2.0" or "Apache License" not in (RELEASE / "LICENSE").read_text():
        errors.append("license")
    if "Megvii" not in (RELEASE / "NOTICE").read_text():
        errors.append("NOTICE lacks the YOLOX attribution")

    import run_yolox_release as release  # noqa: E402
    from run_bbox_repair import digest, rows  # noqa: E402

    for cohort, recorded in benchmark["cohorts"].items():
        path = ROOT / release.CACHE / f"epoch{benchmark['model']['epoch']}-{cohort}.jsonl"
        if not path.is_file() or digest(path) != recorded["predictions_sha256"]:
            errors.append(f"{cohort}: sealed predictions missing or changed")
            continue
        measured = release.inference(rows(path), release.truth(cohort), weights, cohort)
        if any(recorded[k] != v for k, v in measured.items()):
            errors.append(f"{cohort}: BENCHMARK.json differs from the sealed predictions")

    card = (RELEASE / "README.md").read_text()
    if card != release.card(benchmark, provenance):
        errors.append("README.md is not the card generated from BENCHMARK.json and PROVENANCE.json")
    if "Apache 2.0" not in card or "license: apache-2.0" not in card:
        errors.append("README.md must state Apache 2.0")
    for match in FORBIDDEN.finditer(card):
        errors.append(f"README.md contains internal or forbidden name {match.group(0)!r}")

    errors += check_inference(benchmark, weights)
    fail(errors)
    print("package OK")


def check_inference(benchmark, weights):
    """Reload the packaged weights and reproduce three sealed development predictions."""
    import run_yolox_release as release
    from run_bbox_repair import rows

    errors = []
    sealed = rows(ROOT / release.CACHE / f"epoch{benchmark['model']['epoch']}-development.jsonl")[:3]
    inputs = {r["id"]: r for r in rows(ROOT / release.COHORTS["development"])}
    with tempfile.TemporaryDirectory() as tmp:
        subset = Path(tmp) / "inputs.jsonl"
        subset.write_text("".join(json.dumps(inputs[r["id"]]) + "\n" for r in sealed))
        out = Path(tmp) / "out.jsonl"
        subprocess.run(
            [str(binary("bbox_standalone")), "--checkpoint", str(RELEASE / "model.safetensors"),
             "--device", "metal", "--inputs", str(subset), "--output", str(out), "--tiled", "false"],
            check=True, capture_output=True,
        )
        again = rows(out)
    for old, new in zip(sealed, again):
        if new["checkpoint"] != weights or not new["boxes"] or len(new["boxes"]) > 48:
            errors.append(f"reloaded model output invalid for {old['id']}")
        elif [b["bbox"] for b in new["boxes"]] != [b["bbox"] for b in old["boxes"]]:
            errors.append(f"reloaded model boxes differ from the sealed prediction for {old['id']}")
    return errors


def check_hub(endpoint, require_network):
    try:
        tree = hub_tree(endpoint, REPO_ID)
        head = json.loads(fetch(f"{endpoint}/api/models/{REPO_ID}/revision/main")[0])["sha"]
        card = fetch(f"{endpoint}/{REPO_ID}/resolve/main/README.md")[0]
    except Offline as exc:
        print(f"skip: {exc}")
        sys.exit(1 if require_network else 0)
    errors = []
    manifest_path = PUBLIC / "MODEL_MANIFEST.json"
    manifest = load(manifest_path)
    receipt = load(PUBLIC / "hub.json")
    expected = set(manifest["files_sha256"]) | {"MODEL_MANIFEST.json"}
    for path in sorted(set(tree) - expected - {".gitattributes"}):
        errors.append(f"{path}: on the Hub but not in MODEL_MANIFEST.json")
    for path in sorted(expected - set(tree)):
        errors.append(f"{path}: in MODEL_MANIFEST.json but not on the Hub")
    for path in sorted(set(manifest["files_sha256"]) & set(tree)):
        entry, size, sha = tree[path], manifest["files_bytes"][path], manifest["files_sha256"][path]
        lfs = entry.get("lfs")
        hub_size = lfs.get("size", entry.get("size")) if lfs else entry.get("size")
        if hub_size != size:
            errors.append(f"{path}: {hub_size} bytes on the Hub, manifest says {size}")
        if lfs:
            if lfs.get("oid") != sha:
                errors.append(f"{path}: Hub LFS sha256 {lfs.get('oid')}, manifest says {sha}")
        else:
            body, _ = fetch(f"{endpoint}/{REPO_ID}/resolve/main/{urllib.parse.quote(path)}")
            if hashlib.sha256(body).hexdigest() != sha:
                errors.append(f"{path}: Hub content sha256 differs from the manifest")
    if path_entry := tree.get("MODEL_MANIFEST.json"):
        if path_entry.get("oid") != git_blob_id(manifest_path.read_bytes()):
            errors.append("MODEL_MANIFEST.json on the Hub differs from reports/yolox-release")
    if "model.safetensors" in tree and not tree["model.safetensors"].get("lfs"):
        errors.append("model.safetensors is not stored with LFS")
    if card != (PUBLIC / "README.md").read_bytes():
        errors.append(f"README.md on the Hub ({len(card)} bytes) differs from reports/yolox-release/README.md")
    if receipt.get("repo_id") != REPO_ID or receipt.get("commit") != head:
        errors.append(f"hub.json receipt commit {receipt.get('commit')} is not Hub main {head}")
    for path, entry in tree.items():
        lfs = entry.get("lfs")
        recorded = receipt["files"].get(path)
        size = lfs.get("size", entry.get("size")) if lfs else entry.get("size")
        if recorded is None or recorded["bytes"] != size or recorded["lfs_sha256"] != (lfs or {}).get("oid"):
            errors.append(f"{path}: hub.json receipt differs from the Hub")
    if set(receipt["files"]) != set(tree):
        errors.append("hub.json receipt lists other files than the Hub")
    fail(errors)
    print(f"hub OK: {REPO_ID}@{head}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["package", "hub"])
    parser.add_argument("--require-network", action="store_true")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    import os

    os.chdir(ROOT)
    if args.mode == "package":
        check_package()
    else:
        check_hub(args.endpoint.rstrip("/"), args.require_network)
