#!/usr/bin/env python3
"""Fail when the published Hugging Face model drifts from the package in artifacts/v1.

The one published model is preconquer/computer-use-2b-v1. This compares its main branch with the package:

- the Hub card README.md is the local card byte for byte, and every local image it references (the
  banner) is in the Hub repository;
- with a MODEL_MANIFEST.json in the package: the Hub file list is the manifest's plus MODEL_MANIFEST.json
  and .gitattributes, nothing more or less; every size matches the manifest; every LFS file's SHA-256 (the
  Hub's LFS oid) matches it, and every other file's content does too (through its git blob id when the
  local copy matches the manifest, otherwise downloaded); MODEL_MANIFEST.json and .gitattributes are the
  local files byte for byte.

After changing the weights, the card or the banner, upload artifacts/v1 again (`sicu model_publish`) and
rerun this script.

Exit codes: 0 in sync (or no network: prints "skip"; `--require-network` makes that 1), 1 drift.

Options:
  --repo-id ID       Hugging Face repository (default preconquer/computer-use-2b-v1)
  --package DIR      package to compare (default artifacts/v1)
  --card PATH        local card to compare (default <package>/README.md)
  --endpoint URL     Hugging Face endpoint (default $HF_ENDPOINT or https://huggingface.co)
  --require-network  fail instead of skipping when the Hub cannot be reached
"""

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = re.compile(r"""<img\s[^>]*?src=["']([^"']+)["']|!\[[^\]]*\]\(([^)\s]+)""", re.I)
TIMEOUT = 30


class Offline(Exception):
    pass


def fetch(url):
    """(body, headers) of a GET; Offline when the Hub cannot be reached at all."""
    req = urllib.request.Request(url, headers={"User-Agent": "sicu-check-hf-sync"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.read(), resp.headers
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as exc:
        raise Offline(f"{url}: {exc}") from exc


def hub_tree(endpoint, repo_id):
    """Every file of the repo's main branch: path -> {size, oid, lfs}."""
    files = {}
    url = f"{endpoint}/api/models/{repo_id}/tree/main?recursive=true"
    while url:
        body, headers = fetch(url)
        for entry in json.loads(body):
            if entry.get("type", "file") == "file":
                files[entry["path"]] = entry
        url = None
        for part in (headers.get("Link") or "").split(","):
            if 'rel="next"' in part:
                url = part[part.index("<") + 1 : part.index(">")]
    return files


def local_images(card_text):
    refs = []
    for m in IMAGE.finditer(card_text):
        ref = (m.group(1) or m.group(2)).split("#")[0].split("?")[0]
        if not re.match(r"^[a-z][a-z0-9+.-]*:|^//", ref, re.I):
            refs.append(ref.lstrip("./"))
    return sorted(set(refs))


def git_blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_card(repo_id, card, remote, tree):
    errors = []
    local = card.read_bytes()
    if remote != local:
        errors.append(
            f"README.md on {repo_id} ({len(remote)} bytes) differs from {card} ({len(local)} bytes)"
        )
    images = local_images(local.decode("utf-8"))
    for ref in images:
        if ref not in tree:
            errors.append(f"card references {ref}, which is not in {repo_id}")
    if not images:
        errors.append("card references no local banner image")
    return errors, images


def check_manifest(endpoint, repo_id, package, tree):
    manifest_path = package / "MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sizes, hashes = manifest["files_bytes"], manifest["files_sha256"]
    errors = []
    if manifest.get("repo_id") != repo_id:
        errors.append(f"MODEL_MANIFEST.json names {manifest.get('repo_id')!r}, not {repo_id!r}")
    if set(sizes) != set(hashes):
        errors.append("MODEL_MANIFEST.json lists different files in files_bytes and files_sha256")

    exact = {"MODEL_MANIFEST.json": manifest_path, ".gitattributes": package / ".gitattributes"}
    expected = set(hashes) | set(exact)
    for path in sorted(set(tree) - expected):
        errors.append(f"{path}: on the Hub but not in MODEL_MANIFEST.json")
    for path in sorted(expected - set(tree)):
        errors.append(f"{path}: in MODEL_MANIFEST.json but not on the Hub")

    for path, local in exact.items():
        entry = tree.get(path)
        if entry is None or not local.is_file():
            continue
        data = local.read_bytes()
        if entry.get("size") != len(data) or entry.get("oid") != git_blob_id(data):
            errors.append(f"{path}: the Hub copy differs from the local {path}")

    for path in sorted(set(hashes) & set(tree)):
        entry, size, sha = tree[path], sizes.get(path), hashes[path]
        lfs = entry.get("lfs")
        hub_size = lfs.get("size", entry.get("size")) if lfs else entry.get("size")
        if hub_size != size:
            errors.append(f"{path}: {hub_size} bytes on the Hub, manifest says {size}")
            continue
        if lfs:
            if lfs.get("oid") != sha:
                errors.append(f"{path}: Hub LFS sha256 {lfs.get('oid')}, manifest says {sha}")
            continue
        local = package / path
        if local.is_file() and local.stat().st_size == size and sha256_path(local) == sha:
            if entry.get("oid") != git_blob_id(local.read_bytes()):
                errors.append(f"{path}: Hub content differs from the manifest")
            continue
        body, _ = fetch(f"{endpoint}/{repo_id}/resolve/main/{urllib.parse.quote(path)}")
        if hashlib.sha256(body).hexdigest() != sha:
            errors.append(f"{path}: Hub content sha256 differs from the manifest")
    return errors


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-id", default="preconquer/computer-use-2b-v1")
    ap.add_argument("--package", type=Path, default=ROOT / "artifacts" / "v1")
    ap.add_argument("--card", type=Path)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--require-network", action="store_true")
    args = ap.parse_args(argv)
    endpoint = args.endpoint.rstrip("/")
    package = args.package.resolve()
    card = args.card or package / "README.md"
    with_manifest = (package / "MODEL_MANIFEST.json").is_file()

    try:
        remote, _ = fetch(f"{endpoint}/{args.repo_id}/raw/main/README.md")
        tree = hub_tree(endpoint, args.repo_id)
        errors, images = check_card(args.repo_id, card, remote, tree)
        if with_manifest:
            errors += check_manifest(endpoint, args.repo_id, package, tree)
    except Offline as exc:
        print(f"check_hf_sync: skip, Hugging Face is unreachable ({exc})")
        return 1 if args.require_network else 0
    except urllib.error.HTTPError as exc:
        print(f"check_hf_sync: FAIL {exc.url} returned HTTP {exc.code}")
        return 1

    if errors:
        for e in errors:
            print(f"check_hf_sync: FAIL {e}")
        print("check_hf_sync: upload artifacts/v1 again (sicu model_publish), then rerun this script")
        return 1
    files = f"{len(tree)} files, sizes and sha256 match MODEL_MANIFEST.json; " if with_manifest else ""
    print(
        f"check_hf_sync: ok, {args.repo_id} card matches ({len(card.read_bytes())} bytes); "
        f"{files}images present: {', '.join(images)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
