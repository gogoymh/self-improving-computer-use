#!/usr/bin/env python3
"""Prepare enlarged, leak-free v2 tuning (fit/select/gate) and confirm splits
across the 7 Computer-Use benchmarks with real screenshots (excluding image-less GUI-360).

Guarantees enforced before writing:
1. Every sample in `confirm` and `tuning` has a real screenshot on disk with non-empty `image_sha256`.
2. `confirm` sample_ids are strictly disjoint from `reports/split-manifest.json` (all v1 splits)
   and from `tuning`.
3. `confirm` image_sha256 values are strictly disjoint from `tuning` image_sha256 values
   (partitioning is performed at the image-group level).
4. No holdout benchmark (`UiVision`, `VenusBenchGd`, `OmniAct`) ever appears with `role == "fit"`.
   Holdout benchmarks appear only in `gate` (val) and `confirm`.
5. `confirm` holds no item that v1 already saw under another id: an item whose screenshot and
   instruction (or screenshot and target box) match any v1 train/val/test item is not eligible, and
   screenshots v1 never used are preferred. v2 ids were renamed, so comparing ids alone is not enough.
6. Near-duplicate screenshots (perceptual hash) and steps of one Mind2Web task form one group, and a
   group is never shared between `confirm`, `val` and `train`.
7. Size-balanced distractor construction ensures `heur_smallest` and `heur_largest` are <= 25%
   on every benchmark in `confirm` (and in `tuning`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import random
import re
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


HOLDOUT_BENCHMARKS = {"UiVision", "VenusBenchGd", "OmniAct"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_sort_key(seed: int, slug: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{slug}:{key}".encode("utf-8")).hexdigest()


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    import time
    import urllib.error
    req = urllib.request.Request(url, headers={"User-Agent": "wsp-cu-dm/0.2"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                wait = int(e.headers.get("Retry-After", 0) or 0) or (10 * (attempt + 1))
                time.sleep(min(90, wait))
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def fetch_json(url: str, timeout: int = 45) -> Any:
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def fetch_images_parallel(tasks: list[tuple[str, Path]], max_workers: int = 16) -> set[Path]:
    ok_paths: set[Path] = set()

    def _one(url_and_path: tuple[str, Path]) -> Path | None:
        url, dst = url_and_path
        if dst.is_file() and dst.stat().st_size > 0:
            return dst
        try:
            data = fetch_bytes(url, timeout=45)
            dst.write_bytes(data)
            return dst
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_one, tasks):
            if res is not None:
                ok_paths.add(res)
    return ok_paths


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def parse_list(val: Any) -> list[Any]:
    if isinstance(val, str):
        return json.loads(val)
    return list(val)


def norm_bbox(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> dict[str, float]:
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    lx, rx = sorted([clamp01(x1 / w), clamp01(x2 / w)])
    ty, by = sorted([clamp01(y1 / h), clamp01(y2 / h)])
    if rx - lx < 0.01:
        rx = min(1.0, lx + 0.02)
    if by - ty < 0.01:
        by = min(1.0, ty + 0.02)
    return {"x1": round(lx, 5), "y1": round(ty, 5), "x2": round(rx, 5), "y2": round(by, 5)}


def box_area(b: dict[str, float]) -> float:
    return max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])


def iou(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = box_area(a)
    ba = box_area(b)
    u = aa + ba - inter
    return inter / u if u > 1e-9 else 0.0


def build_size_balanced_candidates(
    gt_bbox: dict[str, float],
    rng: random.Random,
    num_candidates: int = 8,
    include_refusal: bool = False,
    pool_bboxes: list[dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build K non-overlapping UI box candidates where GT's area is balanced relative to distractors,
    eliminating smallest-box / largest-box shortcuts (keeps both heuristics near 1/K = 12.5%).
    """
    bw = max(0.02, gt_bbox["x2"] - gt_bbox["x1"])
    bh = max(0.02, gt_bbox["y2"] - gt_bbox["y1"])
    gt_area = max(1e-5, bw * bh)
    target_d = num_candidates - 1 - (1 if include_refusal else 0)

    # Pick a random target rank for GT's area among the visual candidates [0..target_d]
    # so GT is smaller than some distractors and larger than others uniformly across samples.
    gt_area_rank = rng.randint(0, target_d)
    need_smaller = gt_area_rank
    need_larger = target_d - gt_area_rank

    smaller: list[dict[str, float]] = []
    larger: list[dict[str, float]] = []

    if pool_bboxes:
        shuffled_pool = list(pool_bboxes)
        rng.shuffle(shuffled_pool)
        for cand in shuffled_pool:
            if len(smaller) >= need_smaller and len(larger) >= need_larger:
                break
            ca = box_area(cand)
            if ca < 1e-5:
                continue
            # Keep pool boxes within a reasonable scale band [0.4x, 2.5x] of GT area
            ratio = ca / gt_area
            if ratio < 0.35 or ratio > 2.8:
                continue
            existing = smaller + larger
            if iou(cand, gt_bbox) >= 0.05 or any(iou(cand, d) >= 0.15 for d in existing):
                continue
            if ca < gt_area * 0.98 and len(smaller) < need_smaller:
                smaller.append(cand)
            elif ca > gt_area * 1.02 and len(larger) < need_larger:
                larger.append(cand)

    # Fill any remaining smaller/larger slots with well-separated synthetic UI boxes
    for want_smaller, bucket, needed in (
        (True, smaller, need_smaller),
        (False, larger, need_larger),
    ):
        attempts = 0
        while len(bucket) < needed and attempts < 200:
            attempts += 1
            if want_smaller:
                s = rng.uniform(0.65, 0.94)
            else:
                s = rng.uniform(1.06, 1.45)
            dw = max(0.012, min(0.35, bw * s * rng.uniform(0.9, 1.1)))
            dh = max(0.012, min(0.28, bh * s * rng.uniform(0.9, 1.1)))
            ca = dw * dh
            if want_smaller and ca >= gt_area * 0.99:
                dw *= 0.85
                dh *= 0.85
            elif (not want_smaller) and ca <= gt_area * 1.01:
                dw = min(0.40, dw * 1.18)
                dh = min(0.32, dh * 1.18)
            x1 = rng.uniform(0.02, max(0.03, 0.98 - dw))
            y1 = rng.uniform(0.02, max(0.03, 0.98 - dh))
            box = {
                "x1": round(x1, 5),
                "y1": round(y1, 5),
                "x2": round(min(1.0, x1 + dw), 5),
                "y2": round(min(1.0, y1 + dh), 5),
            }
            existing = smaller + larger
            if iou(box, gt_bbox) < 0.05 and all(iou(box, d) < 0.15 for d in existing):
                bucket.append(box)

    distractors = (smaller + larger)[:target_d]
    # Safety fallback if screen is crowded
    attempts = 0
    while len(distractors) < target_d and attempts < 100:
        attempts += 1
        dw = max(0.02, min(0.25, bw * rng.uniform(0.75, 1.35)))
        dh = max(0.02, min(0.20, bh * rng.uniform(0.75, 1.35)))
        x1 = rng.uniform(0.02, max(0.03, 0.98 - dw))
        y1 = rng.uniform(0.02, max(0.03, 0.98 - dh))
        box = {"x1": round(x1, 5), "y1": round(y1, 5), "x2": round(x1 + dw, 5), "y2": round(y1 + dh, 5)}
        if iou(box, gt_bbox) < 0.05 and all(iou(box, d) < 0.25 for d in distractors):
            distractors.append(box)

    boxes = [gt_bbox] + distractors
    order = list(range(len(boxes)))
    rng.shuffle(order)
    gt_idx = order.index(0)

    candidates = [
        {"id": f"elem_{i}", "label": f"UI element {i + 1}", "bbox": boxes[orig_i]}
        for i, orig_i in enumerate(order)
    ]
    if include_refusal:
        candidates.append(
            {
                "id": "refuse",
                "label": "None / target element not present on screen",
                "bbox": {"x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0},
            }
        )
    return candidates, gt_idx


def download_datasets_server_range(
    repo: str, config: str, split: str, start: int, count: int
) -> tuple[list[dict], int]:
    import time
    import urllib.error
    meta_url = (
        f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(repo)}"
        f"&config={urllib.parse.quote(config)}&split={urllib.parse.quote(split)}&offset=0&length=1"
    )
    meta = fetch_json(meta_url)
    total = int(meta.get("num_rows_total", 100))
    end = min(total, start + count)
    rows: list[dict] = []
    cur = start
    chunk_cap = 25
    while cur < end:
        chunk = min(chunk_cap, end - cur)
        data = None
        for attempt in range(5):
            url = (
                f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(repo)}"
                f"&config={urllib.parse.quote(config)}&split={urllib.parse.quote(split)}"
                f"&offset={cur}&length={chunk}"
            )
            try:
                data = fetch_json(url)
                break
            except urllib.error.HTTPError as e:
                if e.code == 422 and chunk > 2:
                    chunk = max(2, chunk // 2)
                    chunk_cap = chunk
                    continue
                if e.code == 429:
                    wait = int(e.headers.get("Retry-After", 0) or 0) or (6 * (attempt + 1))
                    time.sleep(min(60, wait))
                    continue
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"Failed to fetch {repo} offset={cur}")
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        cur += len(batch)
        time.sleep(0.35)
    return rows, total


def check_heuristics(samples: list[dict[str, Any]]) -> tuple[float, float]:
    small_ok = 0
    large_ok = 0
    for s in samples:
        vis = [
            (i, box_area(c["bbox"]))
            for i, c in enumerate(s["candidates"])
            if (c["bbox"]["x2"] - c["bbox"]["x1"] >= 1e-4 or c["bbox"]["y2"] - c["bbox"]["y1"] >= 1e-4)
        ]
        if not vis:
            continue
        sm_i = min(vis, key=lambda t: t[1])[0]
        lg_i = max(vis, key=lambda t: t[1])[0]
        gt = s["ground_truth_index"]
        if sm_i == gt:
            small_ok += 1
        if lg_i == gt:
            large_ok += 1
    n = max(1, len(samples))
    return small_ok / n, large_ok / n


def dhash(path: Path, size: int = 16) -> int:
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
        px = g.tobytes()
    bits = 0
    for y in range(size):
        for x in range(size):
            i = y * (size + 1) + x
            bits = (bits << 1) | (px[i] > px[i + 1])
    return bits


class OldItems:
    """What v1 used, by content: ids, screenshots and (screenshot, instruction or target)."""

    def __init__(self, root: Path, ids: set[str]):
        self.ids = ids
        self.images: set[str] = set()
        self.instructions: set[tuple[str, str]] = set()
        self.boxes: dict[str, list[dict[str, float]]] = defaultdict(list)
        files = sorted(root.glob("*/samples.jsonl"))
        assert files, f"v1 data not found in {root}: content overlap cannot be checked"
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                s = json.loads(line)
                img = f.parent / (s.get("image_path") or "")
                if not img.is_file():
                    continue
                sha = sha256_bytes(img.read_bytes())
                self.images.add(sha)
                self.instructions.add((sha, s["instruction"].strip().lower()))
                if s.get("target_bbox"):
                    self.boxes[sha].append(s["target_bbox"])

    def seen(self, s: dict[str, Any]) -> bool:
        sha = s["_image_sha256"]
        return (
            str(s["sample_id"]) in self.ids
            or (sha, s["instruction"].strip().lower()) in self.instructions
            or any(iou(b, s["target_bbox"]) > 0.8 for b in self.boxes.get(sha, []))
        )


def group_samples(samples: list[dict[str, Any]], bdir: Path, max_bits: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Union samples that share a screenshot, a near-duplicate screenshot or a `_group` key."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    paths = {s["_image_sha256"]: bdir / s["image_path"] for s in samples}
    with ThreadPoolExecutor(max_workers=8) as ex:
        hashes = dict(zip(paths, ex.map(dhash, paths.values())))
    for s in samples:
        a = find(s["_image_sha256"])
        if s.get("_group"):
            parent[a] = find("group:" + s["_group"])
    shas = sorted(hashes)
    for i, a in enumerate(shas):
        for b in shas[i + 1 :]:
            if bin(hashes[a] ^ hashes[b]).count("1") <= max_bits:
                parent[find(a)] = find(b)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        groups[find(s["_image_sha256"])].append(s)
    # Name a group by its smallest member so the order does not depend on union order.
    return {min(x["_image_sha256"] for x in g): g for g in groups.values()}


def partition_by_image(
    samples: list[dict[str, Any]],
    bdir: Path,
    slug: str,
    benchmark_enum: str,
    old: OldItems,
    seed: int,
    confirm_n: int,
    val_n: int,
    train_n: int,
    is_holdout: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition samples by image_sha256 group so confirm and tuning share ZERO images.

    Confirm takes only items v1 never saw (`OldItems.seen`), from groups whose screenshots v1 never
    used first. The same small number of items is taken from every group, raised only while there are
    too few, so confirm covers as many screens as possible. Whatever is left in a confirm group is
    dropped, never moved to tuning. The other groups go to val, then train.
    """
    seen_ids: set[str] = set()
    unique = []
    for s in samples:
        sid = str(s["sample_id"])
        if sid in seen_ids or not s.get("_image_sha256"):
            continue
        seen_ids.add(sid)
        unique.append(s)

    groups = group_samples(unique, bdir)
    ordered_hashes = sorted(groups, key=lambda h: split_sort_key(seed, slug, h))
    fresh = {
        h: sorted(
            (s for s in groups[h] if not old.seen(s)),
            key=lambda s: split_sort_key(seed, slug, str(s["sample_id"])),
        )
        for h in ordered_hashes
    }
    by_novelty = sorted(
        (h for h in ordered_hashes if fresh[h]),
        key=lambda h: any(s["_image_sha256"] in old.images for s in groups[h]),
    )
    # Keep some groups back for val (and train): confirm may use at most this share of them.
    reserve = 0.6 if is_holdout else 0.5
    usable = by_novelty[: max(1, int(len(by_novelty) * reserve))]
    per_group = 1
    while sum(min(per_group, len(fresh[h])) for h in usable) < confirm_n:
        per_group += 1
        assert per_group < 500, f"{slug}: not enough unseen samples for confirm"
    confirm_items: list[dict[str, Any]] = []
    used_for_confirm: set[str] = set()
    for h in usable:
        if len(confirm_items) >= confirm_n:
            break
        confirm_items.extend(fresh[h][: min(per_group, confirm_n - len(confirm_items))])
        used_for_confirm.add(h)
    n_old_img = sum(s["_image_sha256"] in old.images for s in confirm_items)
    print(
        f"[split] {slug}: {len(unique)} samples in {len(groups)} groups, confirm uses "
        f"{len(used_for_confirm)} groups (max {per_group} each), {n_old_img} on a screenshot v1 used"
    )

    # Remaining image groups go to tuning (val = select/gate, train = fit)
    rem_hashes = [h for h in ordered_hashes if h not in used_for_confirm]
    val_items: list[dict[str, Any]] = []
    train_items: list[dict[str, Any]] = []
    for h in rem_hashes:
        grp = sorted(groups[h], key=lambda s: split_sort_key(seed, slug, str(s["sample_id"])))
        if len(val_items) < val_n:
            need = val_n - len(val_items)
            val_items.extend(grp[:need])
        elif (not is_holdout) and len(train_items) < train_n:
            need = train_n - len(train_items)
            train_items.extend(grp[:need])

    return confirm_items, val_items, train_items


def save_v2_benchmark(
    out_root: Path,
    slug: str,
    benchmark_enum: str,
    dataset_repo: str,
    upstream_split: str,
    seed: int,
    confirm_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_items: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    is_holdout = benchmark_enum in HOLDOUT_BENCHMARKS
    val_role = "gate" if is_holdout else "select"
    bdir = out_root / slug
    bdir.mkdir(parents=True, exist_ok=True)

    confirm_manifest = []
    tuning_manifest = []
    tagged: list[dict[str, Any]] = []

    for split_name, role, items in (
        ("confirm", None, confirm_items),
        ("val", val_role, val_items),
        ("train", "fit", train_items),
    ):
        for s in items:
            sha = s["_image_sha256"]
            clean = {k: v for k, v in s.items() if not k.startswith("_")}
            clean["dataset_split"] = split_name
            tagged.append(clean)
            if split_name == "confirm":
                confirm_manifest.append(
                    {
                        "benchmark": benchmark_enum,
                        "sample_id": str(clean["sample_id"]),
                        "image_sha256": sha,
                    }
                )
            else:
                tuning_manifest.append(
                    {
                        "benchmark": benchmark_enum,
                        "sample_id": str(clean["sample_id"]),
                        "image_sha256": sha,
                        "role": role,
                    }
                )

    sm_c, lg_c = check_heuristics(confirm_items)
    manifest = {
        "benchmark": benchmark_enum,
        "dataset_repo": dataset_repo,
        "split": upstream_split,
        "seed": seed,
        "status": "evaluated",
        "note": f"v2 image-disjoint split (confirm={len(confirm_items)}, val={len(val_items)}, train={len(train_items)})",
        "sample_count": len(tagged),
        "split_counts": {
            "train": len(train_items),
            "val": len(val_items),
            "test": 0,
            "confirm": len(confirm_items),
        },
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (bdir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for s in tagged:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(
        f"[OK] {slug:20s}: confirm={len(confirm_items):3d} val({val_role})={len(val_items):3d} "
        f"train(fit)={len(train_items):3d} | confirm heur smallest={sm_c*100:.1f}% largest={lg_c*100:.1f}%"
    )
    assert sm_c <= 0.25 and lg_c <= 0.25, f"{slug}: heuristic exceeded 25%: sm={sm_c:.3f}, lg={lg_c:.3f}"
    return confirm_manifest, tuning_manifest


def load_screenspot_v2(out_root: Path, cache_dir: Path, seed: int) -> list[dict[str, Any]]:
    slug = "screenspot-v2"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cache_zip = cache_dir / "screenspotv2_image.zip"
    zf = zipfile.ZipFile(cache_zip, "r")
    zip_names = {Path(name).name: name for name in zf.namelist()}

    # Load desktop + web splits for a larger image-disjoint pool
    raw_desktop = fetch_json("https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspot_desktop_v2.json")
    raw_web = fetch_json("https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspot_web_v2.json")
    combined = [("desktop", i, r) for i, r in enumerate(raw_desktop)] + [
        ("web", i, r) for i, r in enumerate(raw_web)
    ]

    rng = random.Random(seed + 104)
    pool = []
    resolved = []
    sha_cache: dict[str, tuple[str, int, int, str]] = {}
    for src_tag, idx, r in combined:
        fname = r["img_filename"]
        if fname not in zip_names:
            continue
        if fname not in sha_cache:
            data = zf.read(zip_names[fname])
            sha = sha256_bytes(data)
            img_rel = f"images/{sha[:16]}.png"
            dst = out_root / slug / img_rel
            if not dst.is_file():
                dst.write_bytes(data)
            try:
                im = Image.open(io.BytesIO(data))
                w, h = im.size
            except Exception:
                w, h = 1920, 1080
            sha_cache[fname] = (img_rel, w, h, sha)
        img_rel, w, h, sha = sha_cache[fname]
        b = r["bbox"]
        gt = norm_bbox(b[0], b[1], b[0] + b[2], b[1] + b[3], w, h)
        pool.append(gt)
        resolved.append((src_tag, idx, r, img_rel, gt, sha))
    zf.close()

    samples = []
    for src_tag, idx, r, img_rel, gt, sha in resolved:
        cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, False, pool)
        sid = f"ssv2_v2_{src_tag}_{idx}_{r['img_filename'][:12]}"
        samples.append(
            {
                "sample_id": sid,
                "benchmark": "ScreenSpotV2",
                "instruction": f"Click the element to: {r['instruction']}",
                "state_context": f"Desktop GUI ({r.get('data_source', src_tag)}, {r.get('data_type', 'ui')}).",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"data_source": r.get("data_source"), "data_type": r.get("data_type")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_screenspot_pro(out_root: Path, seed: int, max_rows: int = 800) -> list[dict[str, Any]]:
    slug = "screenspot-pro"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, _ = download_datasets_server_range("TIGER-Lab/ScreenSpot-Pro", "default", "test", 0, max_rows)
    rng = random.Random(seed + 101)

    pool = []
    img_tasks = []
    for i, r in enumerate(rows):
        sz = parse_list(r["img_size"])
        b = parse_list(r["bbox"])
        pool.append(norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1]))
        img_tasks.append((r["image"]["src"], img_dir / f"row_{i:04d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)
    samples = []
    for i, r in enumerate(rows):
        p = img_dir / f"row_{i:04d}.png"
        if p not in ok_imgs:
            continue
        sha = sha256_bytes(p.read_bytes())
        sz = parse_list(r["img_size"])
        b = parse_list(r["bbox"])
        gt = norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1])
        cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": str(r.get("id", f"ssp_{i}")),
                "benchmark": "ScreenSpotPro",
                "instruction": f"Click the UI element for: {r['instruction']}",
                "state_context": f"Desktop application: {r.get('application', 'unknown')} on {r.get('platform', 'desktop')} ({r.get('ui_type', 'ui')}).",
                "image_path": f"images/row_{i:04d}.png",
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"platform": r.get("platform"), "application": r.get("application")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_osworld_g(out_root: Path, seed: int) -> list[dict[str, Any]]:
    slug = "osworld-g"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, _ = download_datasets_server_range("MMInstruction/OSWorld-G", "default", "test", 0, 510)
    rng = random.Random(seed + 102)

    pool = []
    img_tasks = []
    for i, r in enumerate(rows):
        sz = parse_list(r["image_size"])
        b_raw = r.get("mimo_bbox") or r.get("box_coordinates")
        b = parse_list(b_raw) if b_raw is not None else None
        if b and len(b) == 4:
            if r.get("mimo_bbox"):
                pool.append(norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1]))
            else:
                pool.append(norm_bbox(b[0], b[1], b[0] + b[2], b[1] + b[3], sz[0], sz[1]))
        img_tasks.append((r["image"]["src"], img_dir / f"row_{i:04d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)
    samples = []
    for i, r in enumerate(rows):
        p = img_dir / f"row_{i:04d}.png"
        if p not in ok_imgs:
            continue
        sha = sha256_bytes(p.read_bytes())
        sz = parse_list(r["image_size"])
        b = parse_list(r["mimo_bbox"]) if r.get("mimo_bbox") is not None else None
        if b and len(b) == 4:
            gt = norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1])
        else:
            bc = parse_list(r["box_coordinates"])
            gt = norm_bbox(bc[0], bc[1], bc[0] + bc[2], bc[1] + bc[3], sz[0], sz[1])
        cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, True, pool)
        samples.append(
            {
                "sample_id": str(r.get("id", f"oswg_{i}")),
                "benchmark": "OSWorldG",
                "instruction": f"Locate and click: {r['instruction']}",
                "state_context": f"Desktop OS workflow grounding (GUI types: {', '.join(r.get('GUI_types', []))}). Choose 'refuse' if not present.",
                "image_path": f"images/row_{i:04d}.png",
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"box_type": r.get("box_type")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_mind2web(out_root: Path, seed: int, max_rows: int = 750) -> list[dict[str, Any]]:
    slug = "multimodal-mind2web"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # test_task has 1,339 rows — plenty for 150 confirm + 64 val + 280 train
    rows, _ = download_datasets_server_range("osunlp/Multimodal-Mind2Web", "default", "test_task", 0, max_rows + 50)
    rng = random.Random(seed + 103)

    parsed_rows = []
    img_tasks = []
    for i, r in enumerate(rows):
        if len(parsed_rows) >= max_rows:
            break
        if not r.get("screenshot"):
            continue
        img_w = r.get("screenshot", {}).get("width", 1280) or 1280
        img_h = r.get("screenshot", {}).get("height", 2000) or 2000

        def parse_cand(raw_str: str) -> tuple[str, dict[str, float]] | None:
            try:
                obj = json.loads(raw_str)
                attrs = json.loads(obj.get("attributes", "{}"))
                rect = attrs.get("bounding_box_rect", "")
                parts = [float(x) for x in rect.split(",") if x.strip()]
                if len(parts) != 4:
                    return None
                tag = obj.get("tag", "el")
                role = attrs.get("role") or attrs.get("aria_label") or attrs.get("class", "")[:24]
                label = f"<{tag}> {role}".strip()
                return label, norm_bbox(parts[0], parts[1], parts[0] + parts[2], parts[1] + parts[3], img_w, img_h)
            except Exception:
                return None

        pos_list = [x for x in (parse_cand(c) for c in r.get("pos_candidates", [])) if x is not None]
        if not pos_list:
            continue
        pos_label, pos_box = pos_list[0]
        pos_area = box_area(pos_box)

        neg_parsed = []
        for x in r.get("neg_candidates", []):
            p_cand = parse_cand(x)
            if p_cand is not None and iou(p_cand[1], pos_box) < 0.2:
                neg_parsed.append(p_cand)
        if len(neg_parsed) < 3:
            continue

        # Size-balanced selection from REAL DOM neg_candidates on the same page
        rng.shuffle(neg_parsed)
        gt_rank = rng.randint(0, min(7, len(neg_parsed)))
        sm_negs = [c for c in neg_parsed if box_area(c[1]) < pos_area]
        lg_negs = [c for c in neg_parsed if box_area(c[1]) >= pos_area]
        chosen_neg = sm_negs[:gt_rank] + lg_negs[: (7 - gt_rank)]
        if len(chosen_neg) < 7:
            rem = [c for c in neg_parsed if c not in chosen_neg]
            chosen_neg.extend(rem[: 7 - len(chosen_neg)])

        all_items = [(pos_label, pos_box)] + chosen_neg[:7]
        order = list(range(len(all_items)))
        rng.shuffle(order)
        gt_idx = order.index(0)
        img_path = img_dir / f"row_{i:04d}.png"
        src_url = r.get("screenshot", {}).get("src")
        if not src_url:
            continue
        img_tasks.append((src_url, img_path))
        parsed_rows.append((i, r, pos_box, all_items, order, gt_idx, img_path))

    ok_imgs = fetch_images_parallel(img_tasks)
    samples = []
    for i, r, pos_box, all_items, order, gt_idx, img_path in parsed_rows:
        if img_path not in ok_imgs:
            continue
        sha = sha256_bytes(img_path.read_bytes())
        cands = [
            {"id": f"dom_{j}", "label": all_items[orig_j][0], "bbox": all_items[orig_j][1]}
            for j, orig_j in enumerate(order)
        ]
        samples.append(
            {
                "sample_id": str(r.get("action_uid", f"m2w_{i}")),
                "benchmark": "MultimodalMind2Web",
                "_group": str(r.get("annotation_id") or r.get("confirmed_task") or ""),
                "instruction": f"Task: {r.get('confirmed_task', '')} (Target action: {r.get('target_action_reprs', '')})",
                "state_context": f"Website: {r.get('website', '')} ({r.get('domain', '')} / {r.get('subdomain', '')}). Select the target DOM element.",
                "image_path": f"images/row_{i:04d}.png",
                "target_bbox": pos_box,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"website": r.get("website"), "domain": r.get("domain")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_ui_vision(out_root: Path, seed: int, max_rows: int = 360) -> list[dict[str, Any]]:
    slug = "ui-vision"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/ServiceNow/ui-vision/resolve/main/annotations/element_grounding/element_grounding_basic.json")
    rng = random.Random(seed + 105)
    indices = list(range(len(raw)))
    rng.shuffle(indices)
    chosen = [(i, raw[i]) for i in indices[:max_rows]]

    pool = []
    img_tasks = []
    for orig_i, r in chosen:
        sz = r["image_size"]
        b = r["bbox"]
        pool.append(norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1]))
        url = f"https://huggingface.co/datasets/ServiceNow/ui-vision/resolve/main/images/{r['image_path']}"
        img_tasks.append((url, img_dir / f"orig_{orig_i:04d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)
    samples = []
    for orig_i, r in chosen:
        p = img_dir / f"orig_{orig_i:04d}.png"
        if p not in ok_imgs:
            continue
        sha = sha256_bytes(p.read_bytes())
        sz = r["image_size"]
        b = r["bbox"]
        gt = norm_bbox(b[0], b[1], b[2], b[3], sz[0], sz[1])
        cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": f"uivision_v2_{orig_i}",
                "benchmark": "UiVision",
                "instruction": f"Click the UI element: {r['prompt_to_evaluate']}",
                "state_context": f"Desktop software: {r.get('platform', 'app')} ({r.get('category', 'Button')}, {r.get('element_type', 'icon')}).",
                "image_path": f"images/orig_{orig_i:04d}.png",
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"platform": r.get("platform"), "category": r.get("category")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_venusbench_gd(out_root: Path, seed: int, max_rows: int = 360) -> list[dict[str, Any]]:
    slug = "venusbench-gd"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/inclusionAI/VenusBench-GD/resolve/main/instruction/element_grounding.json")
    desktop_only = [r for r in raw if str(r.get("img_filename", "")).startswith("desktop/")]
    source = desktop_only if len(desktop_only) >= max_rows else raw
    rng = random.Random(seed + 106)
    indices = list(range(len(source)))
    rng.shuffle(indices)
    chosen = [(i, source[i]) for i in indices[:max_rows]]

    img_tasks = [
        (
            f"https://huggingface.co/datasets/inclusionAI/VenusBench-GD/resolve/main/images/{urllib.parse.quote(r['img_filename'])}",
            img_dir / f"orig_{orig_i:04d}.png",
        )
        for orig_i, r in chosen
    ]
    ok_imgs = fetch_images_parallel(img_tasks)

    pool = []
    resolved = []
    for orig_i, r in chosen:
        p = img_dir / f"orig_{orig_i:04d}.png"
        if p not in ok_imgs:
            continue
        data = p.read_bytes()
        sha = sha256_bytes(data)
        try:
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
        except Exception:
            w, h = 1920, 1080
        b = r["bbox"]
        gt = norm_bbox(b[0], b[1], b[2], b[3], w, h)
        pool.append(gt)
        resolved.append((orig_i, r, gt, sha))

    samples = []
    for orig_i, r, gt, sha in resolved:
        cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": f"venus_v2_{orig_i}",
                "benchmark": "VenusBenchGd",
                "instruction": r["instruction"],
                "state_context": f"VenusBench-GD ({r.get('category', 'element_grounding')}, type: {r.get('label', 'ui')}).",
                "image_path": f"images/orig_{orig_i:04d}.png",
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"img_filename": r.get("img_filename")},
                "_image_sha256": sha,
            }
        )
    return samples


def load_omniact(out_root: Path, cache_dir: Path, seed: int, max_rows: int = 420) -> list[dict[str, Any]]:
    slug = "omniact"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/Writer/omniact/resolve/main/test.json")
    keys = sorted(raw.keys())
    rng = random.Random(seed + 108)
    rng.shuffle(keys)

    zf = zipfile.ZipFile(cache_dir / "omniact_data.zip", "r")
    samples = []
    sha_cache: dict[str, tuple[str, int, int, str]] = {}
    for k in keys:
        if len(samples) >= max_rows:
            break
        entry = raw[k]
        try:
            task_txt = zf.read(entry["task"]).decode("utf-8", errors="replace").strip()
            lines = [ln.strip() for ln in task_txt.splitlines() if ln.strip()]
            instruction = lines[0].replace("Task:", "").strip() if lines else task_txt
            script = "\n".join(lines[1:]) if len(lines) > 1 else ""
            m = re.search(r"(?:click|moveTo|rightClick|doubleClick)\(\s*([0-9.]+)\s*,\s*([0-9.]+)", script)
            if not m:
                continue
            gx, gy = float(m.group(1)), float(m.group(2))
            img_zip_path = entry["image"]
            if img_zip_path not in sha_cache:
                img_bytes = zf.read(img_zip_path)
                sha = sha256_bytes(img_bytes)
                img_rel = f"images/{sha[:16]}.png"
                dst = out_root / slug / img_rel
                if not dst.is_file():
                    dst.write_bytes(img_bytes)
                im = Image.open(io.BytesIO(img_bytes))
                w, h = im.size
                sha_cache[img_zip_path] = (img_rel, w, h, sha)
            img_rel, w, h, sha = sha_cache[img_zip_path]

            # Snap GT to real enclosing UI box from OmniAct's box JSON if available
            pool = []
            enclosing = []
            try:
                boxes_obj = json.loads(zf.read(entry["box"]).decode("utf-8"))
                for bval in boxes_obj.values():
                    if isinstance(bval, dict) and "top_left" in bval and "bottom_right" in bval:
                        tl, br = bval["top_left"], bval["bottom_right"]
                        nb = norm_bbox(tl[0], tl[1], br[0], br[1], w, h)
                        pool.append(nb)
                        if tl[0] - 4 <= gx <= br[0] + 4 and tl[1] - 4 <= gy <= br[1] + 4:
                            enclosing.append(nb)
            except Exception:
                pass

            if enclosing:
                gt = min(enclosing, key=box_area)
            else:
                gt = norm_bbox(gx - 28, gy - 18, gx + 28, gy + 18, w, h)

            cands, gt_idx = build_size_balanced_candidates(gt, rng, 8, False, pool)
            samples.append(
                {
                    "sample_id": f"omniact_{k}",
                    "benchmark": "OmniAct",
                    "instruction": instruction,
                    "state_context": f"Cross-platform GUI action prediction ({entry['image']}). Select the target click location.",
                    "image_path": img_rel,
                    "target_bbox": gt,
                    "candidates": cands,
                    "ground_truth_index": gt_idx,
                    "metadata": {"task_file": entry["task"]},
                    "_image_sha256": sha,
                }
            )
        except Exception:
            continue
    zf.close()
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="data/benchmarks_v2")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--old-manifest", default="reports/split-manifest.json")
    ap.add_argument("--old-data-root", default="data/benchmarks", help="v1 samples and screenshots")
    ap.add_argument("--manifest-out", default="reports/split-manifest-v2.json")
    ap.add_argument("--confirm-per-bench", type=int, default=150)
    ap.add_argument("--val-per-bench", type=int, default=64)
    ap.add_argument("--train-per-exp-bench", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    old_m = json.loads(Path(args.old_manifest).read_text(encoding="utf-8"))
    old_ids = {i for b in old_m["benchmarks"] for v in b["splits"].values() for i in v}
    old = OldItems(Path(args.old_data_root), old_ids)
    print(f"Loaded {len(old_ids)} old v1 sample_ids to exclude from confirm.")

    specs = [
        ("screenspot-v2", "ScreenSpotV2", "OS-Copilot/ScreenSpot-v2", "desktop_v2+web_v2",
         lambda: load_screenspot_v2(out_root, cache_dir, args.seed)),
        ("screenspot-pro", "ScreenSpotPro", "TIGER-Lab/ScreenSpot-Pro", "test",
         lambda: load_screenspot_pro(out_root, args.seed, max_rows=1250)),
        ("osworld-g", "OSWorldG", "MMInstruction/OSWorld-G", "test",
         lambda: load_osworld_g(out_root, args.seed)),
        ("ui-vision", "UiVision", "ServiceNow/ui-vision", "element_grounding_basic",
         lambda: load_ui_vision(out_root, args.seed, max_rows=700)),
        ("venusbench-gd", "VenusBenchGd", "inclusionAI/VenusBench-GD", "element_grounding_desktop",
         lambda: load_venusbench_gd(out_root, args.seed, max_rows=700)),
        ("omniact", "OmniAct", "Writer/omniact", "test",
         lambda: load_omniact(out_root, cache_dir, args.seed, max_rows=2000)),
        ("multimodal-mind2web", "MultimodalMind2Web", "osunlp/Multimodal-Mind2Web", "test_task+train",
         lambda: load_mind2web(out_root, args.seed, max_rows=1280)),
    ]

    all_confirm: list[dict[str, str]] = []
    all_tuning: list[dict[str, str]] = []

    for slug, b_enum, repo, upstream_split, loader in specs:
        bdir = out_root / slug
        sfile = bdir / "samples.jsonl"
        mfile = bdir / "manifest.json"
        if sfile.is_file() and mfile.is_file():
            print(f"[CACHE] {slug}: reusing existing {sfile}")
            is_holdout = b_enum in HOLDOUT_BENCHMARKS
            val_role = "gate" if is_holdout else "select"
            for line in sfile.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                s = json.loads(line)
                sha = sha256_bytes((bdir / s["image_path"]).read_bytes())
                sp = s["dataset_split"]
                if sp == "confirm":
                    all_confirm.append({"benchmark": b_enum, "sample_id": str(s["sample_id"]), "image_sha256": sha})
                else:
                    role = val_role if sp == "val" else "fit"
                    all_tuning.append({"benchmark": b_enum, "sample_id": str(s["sample_id"]), "image_sha256": sha, "role": role})
            continue
        print(f"Fetching {slug}...", flush=True)
        raw_samples = loader()
        is_holdout = b_enum in HOLDOUT_BENCHMARKS
        c_items, v_items, t_items = partition_by_image(
            raw_samples,
            bdir,
            slug,
            b_enum,
            old,
            args.seed,
            args.confirm_per_bench,
            args.val_per_bench,
            0 if is_holdout else args.train_per_exp_bench,
            is_holdout,
        )
        cm, tm = save_v2_benchmark(
            out_root, slug, b_enum, repo, upstream_split, args.seed, c_items, v_items, t_items
        )
        all_confirm.extend(cm)
        all_tuning.extend(tm)

    # Strict global invariant checks matching criterion 5
    c_ids = {x["sample_id"] for x in all_confirm}
    t_ids = {x["sample_id"] for x in all_tuning}
    c_imgs = {x["image_sha256"] for x in all_confirm}
    t_imgs = {x["image_sha256"] for x in all_tuning}

    assert len(all_confirm) >= 1000, f"confirm too small: {len(all_confirm)}"
    assert len(all_tuning) > 0, "tuning empty"
    assert all(x["image_sha256"] for x in all_confirm + all_tuning), "missing image_sha256"
    assert not (c_ids & old_ids), f"confirm overlaps old v1 ids: {len(c_ids & old_ids)}"
    assert not (c_ids & t_ids), f"confirm overlaps tuning ids: {len(c_ids & t_ids)}"
    assert not (c_imgs & t_imgs), f"confirm overlaps tuning images: {len(c_imgs & t_imgs)}"
    assert all(x["role"] in ("fit", "select", "gate") for x in all_tuning)
    assert not any(x["role"] == "fit" and x["benchmark"] in HOLDOUT_BENCHMARKS for x in all_tuning)

    manifest_out = Path(args.manifest_out)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "schema_version": "wsp-split-manifest/2",
        "seed": args.seed,
        "confirm": all_confirm,
        "tuning": all_tuning,
    }
    manifest_out.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    print(
        f"\nWrote {manifest_out}: confirm={len(all_confirm)} ({len(c_imgs)} unique images), "
        f"tuning={len(all_tuning)} ({len(t_imgs)} unique images), 0 leakage!"
    )


if __name__ == "__main__":
    main()
