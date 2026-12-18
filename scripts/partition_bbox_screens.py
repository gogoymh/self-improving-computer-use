"""Group evaluation screens before model inference; propagate exclusions to whole groups."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import argparse


class SimilarityIndex:
    def __init__(self):
        self.bands = defaultdict(list)

    @staticmethod
    def keys(bits):
        return [(i, (bits >> (i * 9)) & (1023 if i == 6 else 511)) for i in range(7)]

    def matches(self, aspect, bits):
        found = set()
        for key in self.keys(bits):
            for ratio, value, index in self.bands[key]:
                if 0.9 <= aspect / ratio <= 1 / 0.9 and bin(bits ^ value).count("1") <= 6:
                    found.add(index)
        return found

    def add(self, aspect, bits, index):
        for key in self.keys(bits):
            self.bands[key].append((aspect, bits, index))


def partition(pool, train, history, admission=None):
    parents = list(range(len(pool)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        if a != b:
            parents[max(a, b)] = min(a, b)

    old = SimilarityIndex()
    for key, (ratio, bits) in history["pixels"].items():
        old.add(ratio, bits, key)
    excluded_ids = set(history["ids"])
    excluded_raw = set(history["raw"])
    excluded_rgb = set(history["pixels"])
    excluded_sites = set()
    for row in train:
        old.add(row["aspect"], int(row["dhash"], 16), row["id"])
        excluded_ids.add(row["id"])
        excluded_raw.add(row["source_sha256"])
        excluded_rgb.add(row["rgb_sha256"])
        excluded_sites.add(row["site"])
    shared = {}
    known = SimilarityIndex()
    bad = {}
    for i, row in enumerate(pool):
        reasons = []
        bits = int(row["dhash"], 16)
        if old.matches(row["aspect"], bits):
            reasons.append("historical_or_training_perceptual_match")
        if (
            row["source_id"] in excluded_ids
            or row["id"] in excluded_ids
            or row["source_sha256"] in excluded_raw
            or row["rgb_sha256"] in excluded_rgb
        ):
            reasons.append("historical_or_training_identity")
        site = row["site"]
        if site and (site in history["sites"] or site.rsplit(".", 1)[0] in history["sites"]):
            reasons.append("historical_website")
        if site and site in excluded_sites:
            reasons.append("training_site")
        if reasons:
            bad[i] = reasons
        for field in ("site", "template", "source_sha256", "rgb_sha256", "source_id"):
            if row.get(field):
                union(i, shared.setdefault((field, row[field]), i))
        for j in known.matches(row["aspect"], bits):
            union(i, j)
        known.add(row["aspect"], bits, i)
    blocked = {root(i) for i in bad}
    groups = defaultdict(list)
    seen_pixels = set()
    for i, row in enumerate(pool):
        if (
            root(i) in blocked
            or row["rgb_sha256"] in seen_pixels
            or (admission is not None and admission[row["id"]] != "visible")
        ):
            continue
        seen_pixels.add(row["rgb_sha256"])
        groups[root(i)].append(row)
    clusters = []
    for members in groups.values():
        sites = sorted({r["site"] for r in members if r["site"]})
        identity = "/".join(sites) if sites else "visual/" + min(r["id"] for r in members)
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        for row in members:
            row["cluster"] = key
        clusters.append((key, members))
    clusters.sort()
    dev_groups = []
    n = 0
    # Use at least six groups for estimating within-site disagreement correlation.
    for _, members in clusters:
        if len(dev_groups) >= 6 and n >= 300:
            break
        dev_groups.append(members)
        n += len(members)
    dev = balanced(dev_groups, 300)
    test_groups = [members for _, members in clusters[len(dev_groups) :]]
    test = balanced(test_groups, sum(map(len, test_groups)))
    audit = dict(
        pool=len(pool),
        blocked_groups=len(blocked),
        direct_overlaps=len(bad),
        eligible_groups=len(groups),
        development=len(dev),
        test_pool=len(test),
        excluded_reasons=dict(Counter(s for why in bad.values() for s in why)),
    )
    return dev, test, audit


def balanced(groups, limit):
    rows = []
    ordered = [sorted(g, key=lambda r: r["id"]) for g in groups]
    for index in range(max(map(len, ordered), default=0)):
        for group in ordered:
            if index < len(group):
                rows.append(group[index])
                if len(rows) == limit:
                    return rows
    return rows


def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def main(cache, include_reserve=False):
    history = json.loads((cache / "history.json").read_bytes())
    for split in ("dev", "test"):
        for row in lines(Path("reports/wcd87") / (split + ".jsonl")):
            history["ids"].append(row["id"])
            history["raw"].append(row["source_sha256"])
            history["pixels"][row["rgb_sha256"]] = [
                row["aspect"],
                int(row["dhash"], 16),
            ]
    train = lines(cache / "training/identities.jsonl")
    pool = lines(cache / "evaluation-pool/pool.jsonl")
    if include_reserve:
        pool.extend(lines(cache / "evaluation-pool/guiact.jsonl"))
    admission = None
    if include_reserve:
        admission = json.loads((cache / "evaluation-pool/admission.json").read_bytes())
        if set(admission) != {r["id"] for r in pool}:
            raise ValueError("incomplete language and visibility audit")
    dev, test, audit = partition(pool, train, history, admission)
    if admission is not None:
        audit["page_and_target_review"] = dict(Counter(admission.values()))
    audit["sources"] = {
        name: dict(Counter(r.get("dataset", "showui") for r in subset))
        for name, subset in (("pool", pool), ("development", dev), ("test_pool", test))
    }
    (cache / "partition-audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    write(cache / "dev-private.jsonl", dev)
    write(cache / "test-pool-private.jsonl", test)
    if len(dev) < 300 or not test:
        raise ValueError(f"insufficient independent pool: {audit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--include-reserve", action="store_true")
    args = parser.parse_args()
    main(args.cache, args.include_reserve)
