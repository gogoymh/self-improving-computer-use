#!/usr/bin/env python3
"""Fail when the published Hugging Face model card drifts from the repository.

The card on https://huggingface.co/preconquer/computer-use-2b-v1 must be
byte-identical to artifacts/v1/README.md, and every local image the card
references (the banner) must exist in the Hugging Face repository. After
changing the card or the banner, upload them again and rerun this script.

Exit codes: 0 in sync (or no network: prints "skip"), 1 drift.

Options:
  --repo-id ID       Hugging Face repository (default preconquer/computer-use-2b-v1)
  --card PATH        local card to compare (default artifacts/v1/README.md)
  --endpoint URL     Hugging Face endpoint (default $HF_ENDPOINT or https://huggingface.co)
"""

import argparse
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = re.compile(r"""<img\s[^>]*?src=["']([^"']+)["']|!\[[^\]]*\]\(([^)\s]+)""", re.I)
TIMEOUT = 15


class Offline(Exception):
    pass


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sicu-check-hf-sync"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.read()
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as exc:
        raise Offline(f"{url}: {exc}") from exc


def local_images(card_text):
    refs = []
    for m in IMAGE.finditer(card_text):
        ref = (m.group(1) or m.group(2)).split("#")[0].split("?")[0]
        if not re.match(r"^[a-z][a-z0-9+.-]*:|^//", ref, re.I):
            refs.append(ref.lstrip("./"))
    return sorted(set(refs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-id", default="preconquer/computer-use-2b-v1")
    ap.add_argument("--card", type=Path, default=ROOT / "artifacts" / "v1" / "README.md")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = ap.parse_args()
    endpoint = args.endpoint.rstrip("/")

    local = args.card.read_bytes()
    try:
        remote = fetch(f"{endpoint}/{args.repo_id}/raw/main/README.md")
        info = json.loads(fetch(f"{endpoint}/api/models/{args.repo_id}"))
    except Offline as exc:
        print(f"check_hf_sync: skip, Hugging Face is unreachable ({exc})")
        return 0
    except urllib.error.HTTPError as exc:
        print(f"check_hf_sync: FAIL {exc.url} returned HTTP {exc.code}")
        return 1

    files = {s["rfilename"] for s in info.get("siblings", [])}
    errors = []
    if remote != local:
        errors.append(
            f"README.md on {args.repo_id} ({len(remote)} bytes) differs from "
            f"{args.card} ({len(local)} bytes)"
        )
    images = local_images(local.decode("utf-8"))
    for ref in images:
        if ref not in files:
            errors.append(f"card references {ref}, which is not in {args.repo_id}")
    if not images:
        errors.append("card references no local banner image")

    if errors:
        for e in errors:
            print(f"check_hf_sync: FAIL {e}")
        print("check_hf_sync: upload the card and banner again, then rerun this script")
        return 1
    print(f"check_hf_sync: ok, {args.repo_id} card matches ({len(local)} bytes); images present: {', '.join(images)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
