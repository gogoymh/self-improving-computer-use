"""Build a supplemental private pool from source-authored GUIAct web-single questions."""

import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image
import pyarrow.parquet as pq

from fetch_bbox_shards import digest
from prepare_wcd87 import signature

REVISION = "9f3341d4670624aa6bf4a6eb71544d1b09961c0e"
FILES = {
    "test_data.json": "cf5db9ced9f76fa99ee3709153d88d1e58ab4b4ce5c08abdb51353a6cda436e4",
    "test_images.parquet": "d8f51702a7afb004ebc9b15a14180bc9ced11e131d020fc98f85efc9b7d679e3",
    "train_data.json": "ec435a8f62e6bd9633a8a989239a9c7fb70a25202f76e713534d413ddfe1c3a2",
    "train_images.parquet": "56fb63c216d155fa4f7d2f6be7c135d8b7aeb1413cf48bca9df4e4fa80e1e617",
}
# Each conjunction identifies a navigation layout whose header and wordmark were
# reviewed in the original screenshots. Generic framework roots alone are insufficient.
HEADERS = {
    "ebay.com": ["gh-eb-My", "gh-cat"],
    "nytimes.com": ["desktop-sections-button", "app"],
    "theguardian.com": ["bannerandheader"],
    "arxiv.org": ["support-ack", "header"],
    "bodybuilding.com": ["BbHeader"],
    "toptal.com": ["navbar-actions-toolbar", "page-root"],
    "consumerreports.org": ["g-nav-new-container", "navbarCollapse"],
    "microsoft.com": ["wcpConsentBannerCtrl", "uhfLogo"],
    "academia.edu": ["nav_log_in", "main-header-container"],
    "khanacademy.org": ["top-header-container", "login-or-signup"],
    "futurelearn.com": ["fl-canvas", "sale-terms-and-conditions-link"],
    "deviantart.com": ["site-header-submit-button", "app-root-0"],
    "trello.com": ["BXP-APP", "skip-target"],
    "reutersagency.com": ["menu-item-204877", "et-secondary-nav"],
    "hubspot.com": ["hsg-nav__logo", "hs-eu-policy-wording"],
    "codecademy.com": ["menu-containerCommunity", "branded-banner"],
    "edx.org": ["sitewide-banner", "nav-search-desktop-search-submit"],
    "flexjobs.com": ["search-loc-wrapper", "nav-main"],
    "mdlive.com": ["block-mdlive-main-menu", "block-headerbuttons"],
    "dropbox.com": ["arbor-nav-menu-button0", "arbor-nav-menu-button2"],
    "slack.com": ["enterprise", "solutions", "features", "pricing", "resources"],
    "bbc.com": ["bbccookies-settings", "orb-header"],
}
ENGLISH = re.compile(
    r"\b(the|for|to|of|in|and|your|my|more|all|search|view|show|next|save|open|add|select|sign|account|home|menu|new|back|buy|about|contact)\b",
    re.I,
)
COORDINATES = re.compile(r"<box>|\bcoordinates?\b|\(\s*\d+\s*,\s*\d+\s*\)", re.I)


def rank(value):
    return sha256(("wcd90/guiact/" + value).encode()).hexdigest()


def questions(path):
    grouped = defaultdict(list)
    for row in json.loads(path.read_bytes()):
        grouped[row["image_id"]].append(row)
    selected = {}
    for key, rows in grouped.items():
        counts = Counter(" ".join(r["question"].lower().split()) for r in rows)
        eligible = []
        for r in rows:
            text = r["question"]
            actions = r["actions_label"]
            if (
                len(actions) != 1
                or actions[0]["name"] != "click"
                or not text.isascii()
                or not ENGLISH.search(text)
                or COORDINATES.search(text)
                or "://" in text
                or counts[" ".join(text.lower().split())] > 1
            ):
                continue
            element = actions[0].get("element") or {}
            match = re.fullmatch(
                r"<box>(\d+),\s*(\d+),\s*(\d+),\s*(\d+)</box>", element.get("absolute", "")
            )
            if not match:
                continue
            w, h = (r["image_size"][k] for k in ("width", "height"))
            x, y, right, bottom = map(int, match.groups())
            if 0 <= x < right <= w and 0 <= y < bottom <= h:
                eligible.append((rank(key + "/" + text), r, [x / w, y / h, right / w, bottom / h]))
        if eligible:
            _, question, box = min(eligible, key=lambda v: v[0])
            selected[key] = (question, box)
    return selected


def reviewed_site(elements):
    roots = set()
    labels = []
    for e in elements:
        rect = e["rect"]
        if rect["top"] < 140 and rect["bottom"] > 0:
            match = re.match(r'id\("([^"]+)"\)', e["xpath"])
            if match:
                roots.add(match[1])
        if rect["top"] >= 0 and e["text"]:
            labels.append(e["text"])
    sites = [name for name, anchors in HEADERS.items() if roots.issuperset(anchors)]
    visible = " ".join(labels[:70])
    if (
        len(sites) != 1
        or len(ENGLISH.findall(visible)) < 5
        or sum(ord(c) > 255 for c in visible) > 0.05 * len(visible)
    ):
        return None
    return sites[0]


def prepare(cache, splits):
    archive = cache / "guiact"
    dest = cache / "evaluation-pool"
    dest.mkdir(exist_ok=True)
    groups = defaultdict(list)
    counts = Counter()
    for split in splits:
        files = [split + "_data.json", split + "_images.parquet"]
        if any(digest(archive / f) != FILES[f] for f in files):
            raise ValueError("supplemental source differs from its pinned release")
        selected = questions(archive / files[0])
        parquet = pq.ParquetFile(archive / files[1])
        for batch in parquet.iter_batches(columns=["elements", "__index_level_0__"], batch_size=32):
            for r in batch.to_pylist():
                key = r["__index_level_0__"]
                if key not in selected:
                    continue
                row, box = selected[key]
                site = reviewed_site(r["elements"])
                if not site:
                    counts["unknown_header_or_language"] += 1
                    continue
                groups[site].append((rank(key), key, split, row, box))
    wanted = {
        k: (site, split, r, b)
        for site, g in groups.items()
        for _, k, split, r, b in sorted(g, key=lambda v: v[0])[:240]
    }
    records = []
    for split in splits:
        for batch in pq.ParquetFile(archive / (split + "_images.parquet")).iter_batches(
            columns=["base64", "__index_level_0__"], batch_size=4
        ):
            for r in batch.to_pylist():
                key = r["__index_level_0__"]
                if key not in wanted or wanted[key][1] != split:
                    continue
                site, _, row, box = wanted.pop(key)
                raw = base64.b64decode(r["base64"], validate=True)
                with Image.open(BytesIO(raw)) as src:
                    if src.size != (row["image_size"]["width"], row["image_size"]["height"]):
                        raise ValueError("supplemental target viewport differs from screenshot")
                    if "A" in src.getbands() and src.getchannel("A").getextrema() != (255, 255):
                        counts["ambiguous_transparency"] += 1
                        continue
                    im = src.convert("RGB")
                pixels, (aspect, bits) = signature(im)
                ident = rank("anonymous/" + key)[:24]
                path = dest / (ident + ".png")
                Image.frombytes("RGB", im.size, im.tobytes()).save(path, compress_level=2)
                records.append(
                    dict(
                        id=ident,
                        source_id=key,
                        source_split=split,
                        dataset="guiact",
                        site=site,
                        instruction=row["question"],
                        role="clickable",
                        bbox=box,
                        width=im.width,
                        height=im.height,
                        aspect=aspect,
                        dhash=f"{bits:016x}",
                        rgb_sha256=pixels,
                        source_sha256=sha256(raw).hexdigest(),
                        png_sha256=digest(path),
                    )
                )
    if wanted:
        raise ValueError("supplemental images missing")
    (dest / "guiact.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r["id"]))
    )
    print(
        json.dumps(
            dict(
                available=len(records), sites=dict(Counter(r["site"] for r in records)), excluded=counts
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--splits", nargs="+", choices=["test", "train"], default=["test", "train"])
    args = parser.parse_args()
    prepare(args.cache, args.splits)
