#!/usr/bin/env python3
"""Check that the Hugging Face model repository holds exactly the package in artifacts/v1.

The one published model is preconquer/computer-use-2b-v1. This compares its files on the Hub (main branch)
with artifacts/v1/MODEL_MANIFEST.json:

- the file list is the manifest's, plus MODEL_MANIFEST.json and .gitattributes, nothing more or less;
- every size matches the manifest;
- every LFS file's SHA-256 (the Hub's LFS oid) matches the manifest; every other file's content does too
  (compared through its git blob id when the local copy matches the manifest, otherwise downloaded);
- MODEL_MANIFEST.json and .gitattributes are the local files byte for byte;
- the Hub README.md (the model card) is artifacts/v1/README.md byte for byte.

Without network access it prints that it skipped the check and exits 0; `--require-network` makes that a
failure. Usage: python3 scripts/check_hf_sync.py [--repo-id ID] [--package DIR] [--require-network]
"""

import argparse
import hashlib
import json
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUB = "https://huggingface.co"
TIMEOUT = 30


class Offline(Exception):
    pass


def fetch(url):
    """(body, headers) of a GET; Offline when the Hub cannot be reached at all."""
    request = urllib.request.Request(url, headers={"User-Agent": "sicu-check-hf-sync"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.read(), response.headers
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as exc:
        raise Offline(str(exc)) from exc


def hub_tree(repo_id):
    """Every file of the repo's main branch: path -> {size, oid, lfs}."""
    files = {}
    url = f"{HUB}/api/models/{repo_id}/tree/main?recursive=true&expand=false"
    while url:
        body, headers = fetch(url)
        for entry in json.loads(body):
            if entry.get("type") == "file":
                files[entry["path"]] = entry
        url = None
        for part in (headers.get("Link") or "").split(","):
            if 'rel="next"' in part:
                url = part[part.index("<") + 1 : part.index(">")]
    return files


def git_blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_url(repo_id, path):
    return f"{HUB}/{repo_id}/resolve/main/{urllib.parse.quote(path)}"


def compare(repo_id, package, tree):
    manifest_path = package / "MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sizes, hashes = manifest["files_bytes"], manifest["files_sha256"]
    problems = []
    if manifest.get("repo_id") != repo_id:
        problems.append(f"MODEL_MANIFEST.json names {manifest.get('repo_id')!r}, not {repo_id!r}")
    if set(sizes) != set(hashes):
        problems.append("MODEL_MANIFEST.json lists different files in files_bytes and files_sha256")

    exact = {"MODEL_MANIFEST.json": manifest_path, ".gitattributes": package / ".gitattributes"}
    expected = set(hashes) | set(exact)
    for path in sorted(set(tree) - expected):
        problems.append(f"{path}: on the Hub but not in MODEL_MANIFEST.json")
    for path in sorted(expected - set(tree)):
        problems.append(f"{path}: in MODEL_MANIFEST.json but not on the Hub")

    for path, local in exact.items():
        entry = tree.get(path)
        if entry is None:
            continue
        data = local.read_bytes()
        if entry.get("size") != len(data) or entry.get("oid") != git_blob_id(data):
            problems.append(f"{path}: the Hub copy differs from {local.relative_to(ROOT)}")

    for path in sorted(set(hashes) & set(tree)):
        entry, size, sha = tree[path], sizes.get(path), hashes[path]
        lfs = entry.get("lfs")
        hub_size = lfs.get("size", entry.get("size")) if lfs else entry.get("size")
        if hub_size != size:
            problems.append(f"{path}: {hub_size} bytes on the Hub, manifest says {size}")
            continue
        if lfs:
            if lfs.get("oid") != sha:
                problems.append(f"{path}: Hub LFS sha256 {lfs.get('oid')}, manifest says {sha}")
            continue
        local = package / path
        if local.is_file() and local.stat().st_size == size and sha256_path(local) == sha:
            if entry.get("oid") != git_blob_id(local.read_bytes()):
                problems.append(f"{path}: Hub content differs from the manifest")
            continue
        body, _ = fetch(resolve_url(repo_id, path))
        if hashlib.sha256(body).hexdigest() != sha:
            problems.append(f"{path}: Hub content sha256 differs from the manifest")

    card, _ = fetch(resolve_url(repo_id, "README.md"))
    if card != (package / "README.md").read_bytes():
        problems.append("README.md: the Hub model card is not artifacts/v1/README.md byte for byte")
    return problems, len(tree)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default="preconquer/computer-use-2b-v1")
    parser.add_argument("--package", default=str(ROOT / "artifacts" / "v1"))
    parser.add_argument("--require-network", action="store_true")
    args = parser.parse_args(argv)
    package = Path(args.package).resolve()
    try:
        tree = hub_tree(args.repo_id)
        problems, count = compare(args.repo_id, package, tree)
    except Offline as exc:
        message = f"check_hf_sync: cannot reach {HUB} ({exc})"
        if args.require_network:
            print(f"{message}; --require-network makes this a failure", file=sys.stderr)
            return 1
        print(f"{message}; skipped")
        return 0
    except urllib.error.HTTPError as exc:
        print(f"check_hf_sync: {exc.url}: HTTP {exc.code}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"check_hf_sync: {problem}", file=sys.stderr)
    if problems:
        print(f"check_hf_sync: {args.repo_id} differs from {package} in {len(problems)} place(s); "
              "upload artifacts/v1 again with `sicu model_publish`", file=sys.stderr)
        return 1
    print(f"check_hf_sync: {args.repo_id} matches {package.relative_to(ROOT) if package.is_relative_to(ROOT) else package} "
          f"({count} files, sizes, sha256 and the card)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
