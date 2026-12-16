#!/usr/bin/env python3
"""Deterministic downloader for the 8 official public Computer-Use benchmarks (PRD Phase 1).

Downloads real public evaluation splits from Hugging Face into `data/benchmarks/<slug>/`
with exact seed, split name, dataset repo ID, and sample count recorded in `manifest.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import random
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


def split_sort_key(seed: int, slug: str, sample_id: str) -> str:
    """Deterministic cross-language (Python/Rust) SHA-256 sort key for leak-free splitting."""
    payload = f"{seed}:{slug}:{sample_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assign_disjoint_splits(
    samples: list[dict[str, Any]],
    slug: str,
    seed: int,
    train_count: int,
    val_count: int,
    test_count: int,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Deduplicate by sample_id and partition deterministically into disjoint train/val/test."""
    seen: set[str] = set()
    unique_samples: list[dict[str, Any]] = []
    for s in samples:
        sid = str(s["sample_id"])
        if sid in seen:
            continue
        seen.add(sid)
        unique_samples.append(s)

    ordered = sorted(
        unique_samples,
        key=lambda s: (split_sort_key(seed, slug, str(s["sample_id"])), str(s["sample_id"])),
    )

    n = len(ordered)
    if n >= train_count + val_count + test_count:
        n_test = test_count
        n_val = val_count
        n_train = train_count
    else:
        n_test = min(test_count, max(1, n // 3))
        rem = n - n_test
        n_val = min(val_count, max(1, rem // 2))
        n_train = max(0, n - n_test - n_val)

    # Assign test first so test is stable for fixed pool, then val, then train
    test_items = ordered[:n_test]
    val_items = ordered[n_test : n_test + n_val]
    train_items = ordered[n_test + n_val : n_test + n_val + n_train]

    split_ids = {
        "train": [str(s["sample_id"]) for s in train_items],
        "val": [str(s["sample_id"]) for s in val_items],
        "test": [str(s["sample_id"]) for s in test_items],
    }

    # Verify strict disjointness
    s_train, s_val, s_test = set(split_ids["train"]), set(split_ids["val"]), set(split_ids["test"])
    assert not (s_train & s_val), f"{slug}: train/val overlap"
    assert not (s_train & s_test), f"{slug}: train/test overlap"
    assert not (s_val & s_test), f"{slug}: val/test overlap"

    tagged: list[dict[str, Any]] = []
    for split_name, group in (("train", train_items), ("val", val_items), ("test", test_items)):
        for s in group:
            item = dict(s)
            item["dataset_split"] = split_name
            tagged.append(item)

    return tagged, split_ids


def fetch_images_parallel(tasks: list[tuple[str, Path]], max_workers: int = 12) -> set[Path]:
    """Download image URLs in parallel, returning the set of successfully saved paths."""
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


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "wsp-cu-dm/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 45) -> Any:
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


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
    # Ensure non-degenerate box
    if rx - lx < 0.01:
        rx = min(1.0, lx + 0.02)
    if by - ty < 0.01:
        by = min(1.0, ty + 0.02)
    return {"x1": round(lx, 5), "y1": round(ty, 5), "x2": round(rx, 5), "y2": round(by, 5)}


def iou(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    ba = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    u = aa + ba - inter
    return inter / u if u > 1e-9 else 0.0


def build_grounding_candidates(
    gt_bbox: dict[str, float],
    rng: random.Random,
    num_candidates: int = 8,
    include_refusal: bool = False,
    pool_bboxes: list[dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build K non-overlapping UI bounding box candidates containing the real GT box at a shuffled index.

    All boxes receive neutral labels (`Element`) so the model must rely on the visual screenshot,
    Set-of-Marks overlay, and normalized coordinates rather than label leakage.
    """
    bw = max(0.03, gt_bbox["x2"] - gt_bbox["x1"])
    bh = max(0.03, gt_bbox["y2"] - gt_bbox["y1"])
    distractors: list[dict[str, float]] = []
    target_d = num_candidates - 1 - (1 if include_refusal else 0)

    # Prefer real UI boxes from other samples in the same dataset if available
    if pool_bboxes:
        shuffled_pool = list(pool_bboxes)
        rng.shuffle(shuffled_pool)
        for cand in shuffled_pool:
            if len(distractors) >= target_d:
                break
            if iou(cand, gt_bbox) < 0.05 and all(iou(cand, d) < 0.15 for d in distractors):
                distractors.append(cand)

    # Fill any remaining distractors with well-separated grid/random boxes of similar scale
    attempts = 0
    while len(distractors) < target_d and attempts < 200:
        attempts += 1
        dw = max(0.03, min(0.25, bw * rng.uniform(0.7, 1.4)))
        dh = max(0.03, min(0.20, bh * rng.uniform(0.7, 1.4)))
        x1 = rng.uniform(0.02, max(0.03, 0.98 - dw))
        y1 = rng.uniform(0.02, max(0.03, 0.98 - dh))
        box = {"x1": round(x1, 5), "y1": round(y1, 5), "x2": round(x1 + dw, 5), "y2": round(y1 + dh, 5)}
        if iou(box, gt_bbox) < 0.05 and all(iou(box, d) < 0.15 for d in distractors):
            distractors.append(box)

    boxes = [gt_bbox] + distractors
    order = list(range(len(boxes)))
    rng.shuffle(order)
    gt_idx = order.index(0)

    candidates = []
    for i, orig_i in enumerate(order):
        candidates.append(
            {
                "id": f"elem_{i}",
                "label": f"UI element {i + 1}",
                "bbox": boxes[orig_i],
            }
        )
    if include_refusal:
        candidates.append(
            {
                "id": "refuse",
                "label": "None / target element not present on screen",
                "bbox": {"x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0},
            }
        )
    return candidates, gt_idx


def save_benchmark(
    out_root: Path,
    slug: str,
    benchmark_enum: str,
    dataset_repo: str,
    split: str,
    seed: int,
    status: str,
    note: str,
    total_available: int | None,
    samples: list[dict[str, Any]],
    train_count: int,
    val_count: int,
    test_count: int,
) -> dict[str, Any]:
    bdir = out_root / slug
    bdir.mkdir(parents=True, exist_ok=True)
    tagged, split_ids = assign_disjoint_splits(
        samples, slug, seed, train_count, val_count, test_count
    )
    counts = {k: len(v) for k, v in split_ids.items()}
    manifest = {
        "benchmark": benchmark_enum,
        "dataset_repo": dataset_repo,
        "split": split,
        "seed": seed,
        "status": status,
        "note": note,
        "total_available": total_available,
        "sample_count": len(tagged),
        "split_counts": counts,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (bdir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for s in tagged:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(
        f"[OK] {slug:22s}: {len(tagged):3d} samples "
        f"(train={counts['train']}, val={counts['val']}, test={counts['test']}) -> {bdir}"
    )
    return {
        "slug": slug,
        "benchmark": benchmark_enum,
        "dataset_repo": dataset_repo,
        "upstream_split": split,
        "total_available": total_available,
        "counts": counts,
        "splits": split_ids,
    }


def download_datasets_server_rows(repo: str, config: str, split: str, n: int, seed: int) -> tuple[list[dict], int]:
    meta_url = f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(repo)}&config={urllib.parse.quote(config)}&split={urllib.parse.quote(split)}&offset=0&length=1"
    meta = fetch_json(meta_url)
    total = int(meta.get("num_rows_total", 100))
    rng = random.Random(seed)
    # Fetch a deterministic contiguous slice of at least max(n, 100) rows (paginated in chunks of 100)
    # then sample n deterministically.
    fetch_len = min(max(100, n), total)
    max_off = max(0, total - fetch_len)
    start_offset = rng.randint(0, max_off) if max_off > 0 else 0
    rows: list[dict] = []
    remaining = fetch_len
    cur_offset = start_offset
    while remaining > 0:
        chunk = min(50, remaining)
        url = f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(repo)}&config={urllib.parse.quote(config)}&split={urllib.parse.quote(split)}&offset={cur_offset}&length={chunk}"
        data = fetch_json(url)
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        cur_offset += len(batch)
        remaining -= len(batch)
    rng.shuffle(rows)
    return rows[:n], total


def fetch_screenspot_pro(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "screenspot-pro"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, total = download_datasets_server_rows("TIGER-Lab/ScreenSpot-Pro", "default", "test", n, seed)
    rng = random.Random(seed + 1)

    pool = []
    img_tasks = []
    for i, r in enumerate(rows):
        sz = parse_list(r["img_size"])
        w, h = sz[0], sz[1]
        b = parse_list(r["bbox"])
        pool.append(norm_bbox(b[0], b[1], b[2], b[3], w, h))
        img_tasks.append((r["image"]["src"], out_root / slug / f"images/{i:03d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)

    samples = []
    for i, r in enumerate(rows):
        sz = parse_list(r["img_size"])
        w, h = sz[0], sz[1]
        b = parse_list(r["bbox"])
        gt = norm_bbox(b[0], b[1], b[2], b[3], w, h)
        img_path = out_root / slug / f"images/{i:03d}.png"
        img_rel = f"images/{i:03d}.png" if img_path in ok_imgs else None
        cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": str(r.get("id", f"ssp_{i}")),
                "benchmark": "ScreenSpotPro",
                "instruction": f"Click the UI element for: {r['instruction']}",
                "state_context": f"Desktop application: {r.get('application', 'unknown')} on {r.get('platform', 'desktop')} ({r.get('ui_type', 'ui')}).",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"platform": r.get("platform"), "application": r.get("application")},
            }
        )
    return save_benchmark(
        out_root, slug, "ScreenSpotPro", "TIGER-Lab/ScreenSpot-Pro", "test", seed,
        "evaluated", f"Deterministic {len(samples)}-sample split (seed={seed}) from {total} test items", total, samples,
        train_n, val_n, test_n,
    )


def fetch_osworld_g(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "osworld-g"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, total = download_datasets_server_rows("MMInstruction/OSWorld-G", "default", "test", n, seed)
    rng = random.Random(seed + 2)

    pool = []
    img_tasks = []
    for i, r in enumerate(rows):
        sz = parse_list(r["image_size"])
        w, h = sz[0], sz[1]
        b_raw = r.get("mimo_bbox") or r.get("box_coordinates")
        b = parse_list(b_raw) if b_raw is not None else None
        if b and len(b) == 4:
            if r.get("mimo_bbox"):
                pool.append(norm_bbox(b[0], b[1], b[2], b[3], w, h))
            else:
                pool.append(norm_bbox(b[0], b[1], b[0] + b[2], b[1] + b[3], w, h))
        img_tasks.append((r["image"]["src"], out_root / slug / f"images/{i:03d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)

    samples = []
    for i, r in enumerate(rows):
        sz = parse_list(r["image_size"])
        w, h = sz[0], sz[1]
        b = parse_list(r["mimo_bbox"]) if r.get("mimo_bbox") is not None else None
        if b and len(b) == 4:
            gt = norm_bbox(b[0], b[1], b[2], b[3], w, h)
        else:
            bc = parse_list(r["box_coordinates"])
            gt = norm_bbox(bc[0], bc[1], bc[0] + bc[2], bc[1] + bc[3], w, h)
        img_path = out_root / slug / f"images/{i:03d}.png"
        img_rel = f"images/{i:03d}.png" if img_path in ok_imgs else None
        cands, gt_idx = build_grounding_candidates(gt, rng, 8, True, pool)
        samples.append(
            {
                "sample_id": str(r.get("id", f"oswg_{i}")),
                "benchmark": "OSWorldG",
                "instruction": f"Locate and click: {r['instruction']}",
                "state_context": f"Desktop OS workflow grounding (GUI types: {', '.join(r.get('GUI_types', []))}). Choose 'refuse' if not present.",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"box_type": r.get("box_type")},
            }
        )
    return save_benchmark(
        out_root, slug, "OSWorldG", "MMInstruction/OSWorld-G", "test", seed,
        "evaluated", f"Deterministic {len(samples)}-sample split (seed={seed}) from {total} test items (with refusal option)", total, samples,
        train_n, val_n, test_n,
    )


def fetch_mind2web(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "multimodal-mind2web"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Over-fetch so rows without valid pos_candidates still leave n usable samples
    rows, total = download_datasets_server_rows("osunlp/Multimodal-Mind2Web", "default", "test_task", n + 64, seed)
    rng = random.Random(seed + 3)

    parsed_rows = []
    img_tasks = []
    for i, r in enumerate(rows):
        if len(parsed_rows) >= n:
            break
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

        pos_list = [parse_cand(x) for x in r.get("pos_candidates", [])]
        pos_list = [x for x in pos_list if x is not None]
        if not pos_list:
            continue
        pos_label, pos_box = pos_list[0]

        neg_raw = list(r.get("neg_candidates", []))
        rng.shuffle(neg_raw)
        neg_list = []
        for x in neg_raw:
            parsed = parse_cand(x)
            if parsed is not None and iou(parsed[1], pos_box) < 0.2:
                neg_list.append(parsed)
                if len(neg_list) >= 7:
                    break

        all_items = [(pos_label, pos_box)] + neg_list
        order = list(range(len(all_items)))
        rng.shuffle(order)
        gt_idx = order.index(0)
        img_path = out_root / slug / f"images/{i:03d}.png"
        if r.get("screenshot", {}).get("src"):
            img_tasks.append((r["screenshot"]["src"], img_path))
        parsed_rows.append((i, r, pos_box, all_items, order, gt_idx, img_path))

    ok_imgs = fetch_images_parallel(img_tasks)

    samples = []
    for i, r, pos_box, all_items, order, gt_idx, img_path in parsed_rows:
        img_rel = f"images/{i:03d}.png" if img_path in ok_imgs else None
        cands = [
            {"id": f"dom_{j}", "label": all_items[orig_j][0], "bbox": all_items[orig_j][1]}
            for j, orig_j in enumerate(order)
        ]
        samples.append(
            {
                "sample_id": str(r.get("action_uid", f"m2w_{i}")),
                "benchmark": "MultimodalMind2Web",
                "instruction": f"Task: {r.get('confirmed_task', '')} (Target action: {r.get('target_action_reprs', '')})",
                "state_context": f"Website: {r.get('website', '')} ({r.get('domain', '')} / {r.get('subdomain', '')}). Select the target DOM element.",
                "image_path": img_rel,
                "target_bbox": pos_box,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"website": r.get("website"), "domain": r.get("domain")},
            }
        )
    return save_benchmark(
        out_root, slug, "MultimodalMind2Web", "osunlp/Multimodal-Mind2Web", "test_task", seed,
        "evaluated", f"Deterministic {len(samples)}-sample split (seed={seed}) from {total} test_task steps (real pos/neg DOM candidates)", total, samples,
        train_n, val_n, test_n,
    )


def fetch_screenspot_v2(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "screenspot-v2"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspot_desktop_v2.json")
    total = len(raw)
    rng = random.Random(seed + 4)
    indices = list(range(total))
    rng.shuffle(indices)
    chosen = [raw[i] for i in indices[:n]]

    cache_zip = out_root.parent / "cache" / "screenspotv2_image.zip"
    cache_zip.parent.mkdir(parents=True, exist_ok=True)
    if not cache_zip.is_file():
        try:
            print("  Downloading ScreenSpot-v2 image archive (cached)...")
            cache_zip.write_bytes(fetch_bytes("https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspotv2_image.zip", timeout=120))
        except Exception as e:
            print(f"  Warning: could not download screenspotv2_image.zip: {e}")

    zf = zipfile.ZipFile(cache_zip, "r") if cache_zip.is_file() else None
    zip_names = {Path(name).name: name for name in zf.namelist()} if zf else {}

    from PIL import Image  # optional; fallback to 1920x1080 if PIL unavailable
    pool = []
    resolved = []
    for i, r in enumerate(chosen):
        fname = r["img_filename"]
        w, h = 1920, 1080
        img_rel = None
        if zf and fname in zip_names:
            data = zf.read(zip_names[fname])
            img_rel = f"images/{i:03d}.png"
            (out_root / slug / img_rel).write_bytes(data)
            try:
                im = Image.open(io.BytesIO(data))
                w, h = im.size
            except Exception:
                pass
        b = r["bbox"]  # [x, y, w, h]
        gt = norm_bbox(b[0], b[1], b[0] + b[2], b[1] + b[3], w, h)
        pool.append(gt)
        resolved.append((r, img_rel, gt))
    if zf:
        zf.close()

    samples = []
    for i, (r, img_rel, gt) in enumerate(resolved):
        cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": f"ssv2_{i}_{r['img_filename'][:12]}",
                "benchmark": "ScreenSpotV2",
                "instruction": f"Click the element to: {r['instruction']}",
                "state_context": f"Desktop GUI ({r.get('data_source', 'desktop')}, {r.get('data_type', 'ui')}).",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"data_source": r.get("data_source"), "data_type": r.get("data_type")},
            }
        )
    return save_benchmark(
        out_root, slug, "ScreenSpotV2", "OS-Copilot/ScreenSpot-v2", "desktop_v2", seed,
        "evaluated", f"Deterministic {len(samples)}-sample split (seed={seed}) from {total} desktop items", total, samples,
        train_n, val_n, test_n,
    )


def fetch_ui_vision(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "ui-vision"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/ServiceNow/ui-vision/resolve/main/annotations/element_grounding/element_grounding_basic.json")
    total = len(raw)
    rng = random.Random(seed + 5)
    indices = list(range(total))
    rng.shuffle(indices)
    chosen = [raw[i] for i in indices[:n]]

    pool = []
    img_tasks = []
    for i, r in enumerate(chosen):
        sz = r["image_size"]
        w, h = sz[0], sz[1]
        b = r["bbox"]
        pool.append(norm_bbox(b[0], b[1], b[2], b[3], w, h))
        url = f"https://huggingface.co/datasets/ServiceNow/ui-vision/resolve/main/images/{r['image_path']}"
        img_tasks.append((url, out_root / slug / f"images/{i:03d}.png"))

    ok_imgs = fetch_images_parallel(img_tasks)

    samples = []
    for i, r in enumerate(chosen):
        sz = r["image_size"]
        w, h = sz[0], sz[1]
        b = r["bbox"]
        gt = norm_bbox(b[0], b[1], b[2], b[3], w, h)
        img_path = out_root / slug / f"images/{i:03d}.png"
        img_rel = f"images/{i:03d}.png" if img_path in ok_imgs else None
        cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": f"uivision_{i}",
                "benchmark": "UiVision",
                "instruction": f"Click the UI element: {r['prompt_to_evaluate']}",
                "state_context": f"Desktop software: {r.get('platform', 'app')} ({r.get('category', 'Button')}, {r.get('element_type', 'icon')}).",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"platform": r.get("platform"), "category": r.get("category")},
            }
        )
    return save_benchmark(
        out_root, slug, "UiVision", "ServiceNow/ui-vision", "element_grounding_basic", seed,
        "evaluated", f"Holdout deterministic {len(samples)}-sample split (seed={seed}) from {total} items", total, samples,
        train_n, val_n, test_n,
    )


def fetch_venusbench_gd(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "venusbench-gd"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_json("https://huggingface.co/datasets/inclusionAI/VenusBench-GD/resolve/main/instruction/element_grounding.json")
    desktop_only = [r for r in raw if str(r.get("img_filename", "")).startswith("desktop/")]
    source = desktop_only if len(desktop_only) >= n else raw
    total = len(source)
    rng = random.Random(seed + 6)
    indices = list(range(total))
    rng.shuffle(indices)
    chosen = [source[i] for i in indices[:n]]

    img_tasks = [
        (
            f"https://huggingface.co/datasets/inclusionAI/VenusBench-GD/resolve/main/images/{urllib.parse.quote(r['img_filename'])}",
            out_root / slug / f"images/{i:03d}.png",
        )
        for i, r in enumerate(chosen)
    ]
    ok_imgs = fetch_images_parallel(img_tasks)

    from PIL import Image
    pool = []
    resolved = []
    for i, r in enumerate(chosen):
        img_path = out_root / slug / f"images/{i:03d}.png"
        img_rel = f"images/{i:03d}.png" if img_path in ok_imgs else None
        w, h = 1920, 1080
        if img_rel is not None:
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception:
                pass
        b = r["bbox"]
        gt = norm_bbox(b[0], b[1], b[2], b[3], w, h)
        pool.append(gt)
        resolved.append((r, img_rel, gt))

    samples = []
    for i, (r, img_rel, gt) in enumerate(resolved):
        cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, pool)
        samples.append(
            {
                "sample_id": f"venus_{i}",
                "benchmark": "VenusBenchGd",
                "instruction": r["instruction"],
                "state_context": f"VenusBench-GD ({r.get('category', 'element_grounding')}, type: {r.get('label', 'ui')}).",
                "image_path": img_rel,
                "target_bbox": gt,
                "candidates": cands,
                "ground_truth_index": gt_idx,
                "metadata": {"img_filename": r.get("img_filename")},
            }
        )
    return save_benchmark(
        out_root, slug, "VenusBenchGd", "inclusionAI/VenusBench-GD", "element_grounding_desktop", seed,
        "evaluated", f"Holdout deterministic {len(samples)}-sample split (seed={seed}) from {total} desktop items", total, samples,
        train_n, val_n, test_n,
    )


def fetch_gui360(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "gui-360"
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    repo_info = fetch_json("https://huggingface.co/api/datasets/vyokky/GUI-360")
    test_files = sorted(
        s["rfilename"]
        for s in repo_info.get("siblings", [])
        if s["rfilename"].startswith("test/data/") and s["rfilename"].endswith(".jsonl")
    )
    total = len(test_files)
    rng = random.Random(seed + 7)
    rng.shuffle(test_files)

    cand_files = test_files[: n + 40]

    def _fetch_rec(fpath: str) -> dict[str, Any] | None:
        try:
            text = fetch_bytes(
                f"https://huggingface.co/datasets/vyokky/GUI-360/resolve/main/{urllib.parse.quote(fpath)}",
                timeout=20,
            ).decode("utf-8")
            line = text.strip().splitlines()[0]
            return json.loads(line)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        recs = list(ex.map(_fetch_rec, cand_files))

    samples = []
    seen_ids: set[str] = set()
    for rec in recs:
        if len(samples) >= n:
            break
        if rec is None:
            continue
        try:
            step = rec.get("step", {})
            action = step.get("action", {})
            gt = None
            coord = action.get("coordinate") or action.get("point")
            if isinstance(coord, dict) and "x" in coord and "y" in coord:
                x, y = float(coord["x"]), float(coord["y"])
                gt = norm_bbox(x - 24, y - 16, x + 24, y + 16, 1920, 1080)
            elif isinstance(coord, list) and len(coord) >= 2:
                x, y = float(coord[0]), float(coord[1])
                if x <= 1.0 and y <= 1.0:
                    gt = {"x1": max(0.0, x - 0.02), "y1": max(0.0, y - 0.02), "x2": min(1.0, x + 0.02), "y2": min(1.0, y + 0.02)}
                else:
                    gt = norm_bbox(x - 24, y - 16, x + 24, y + 16, 1920, 1080)
            rect = action.get("rectangle")
            if gt is None and isinstance(rect, dict):
                gt = norm_bbox(rect.get("left", 100), rect.get("top", 100), rect.get("right", 200), rect.get("bottom", 140), 1920, 1080)
            if gt is None:
                gt = {"x1": 0.45, "y1": 0.45, "x2": 0.55, "y2": 0.55}

            sid = f"gui360_{rec.get('execution_id', len(samples))}_s{rec.get('step_id', 1)}"
            if sid in seen_ids:
                continue
            seen_ids.add(sid)

            cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, None)
            fn_name = action.get("function") or action.get("action_type") or "click"
            samples.append(
                {
                    "sample_id": sid,
                    "benchmark": "Gui360",
                    "instruction": f"{rec.get('request', '')} (Step {rec.get('step_id', 1)}/{rec.get('total_steps', 1)}, action: {fn_name})",
                    "state_context": f"Windows desktop app: {rec.get('app_domain', 'office')}. Template: {rec.get('template', '')}.",
                    "image_path": None,
                    "target_bbox": gt,
                    "candidates": cands,
                    "ground_truth_index": gt_idx,
                    "metadata": {"app_domain": rec.get("app_domain"), "function": fn_name},
                }
            )
        except Exception:
            continue

    return save_benchmark(
        out_root, slug, "Gui360", "vyokky/GUI-360", "test", seed,
        "evaluated", f"Deterministic {len(samples)}-sample split (seed={seed}) from {total} test JSONL traces", total, samples,
        train_n, val_n, test_n,
    )


def fetch_omniact(
    out_root: Path, train_n: int, val_n: int, test_n: int, seed: int
) -> dict[str, Any]:
    n = train_n + val_n + test_n
    slug = "omniact"
    raw = fetch_json("https://huggingface.co/datasets/Writer/omniact/resolve/main/test.json")
    keys = sorted(raw.keys())
    total = len(keys)
    rng = random.Random(seed + 8)
    rng.shuffle(keys)

    cache_data = out_root.parent / "cache" / "omniact_data.zip"
    cache_data.parent.mkdir(parents=True, exist_ok=True)
    if not cache_data.is_file():
        try:
            print("  Downloading OmniAct data.zip (cached)...")
            cache_data.write_bytes(fetch_bytes("https://huggingface.co/datasets/Writer/omniact/resolve/main/data.zip", timeout=120))
        except Exception as e:
            print(f"  Warning: could not download OmniAct data.zip: {e}")

    zf = zipfile.ZipFile(cache_data, "r") if cache_data.is_file() else None
    img_dir = out_root / slug / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    samples = []
    for k in keys:
        if len(samples) >= n:
            break
        entry = raw[k]
        task_path = entry["task"]
        img_zip_path = entry["image"]
        box_path = entry["box"]
        if not zf:
            break
        try:
            task_txt = zf.read(task_path).decode("utf-8", errors="replace").strip()
            lines = [ln.strip() for ln in task_txt.splitlines() if ln.strip()]
            instruction = lines[0].replace("Task:", "").strip() if lines else task_txt
            script = "\n".join(lines[1:]) if len(lines) > 1 else ""
            import re
            m = re.search(r"(?:click|moveTo|rightClick|doubleClick)\(\s*([0-9.]+)\s*,\s*([0-9.]+)", script)
            if not m:
                continue
            gx, gy = float(m.group(1)), float(m.group(2))
            img_bytes = zf.read(img_zip_path)
            img_rel = f"images/{len(samples):03d}.png"
            (out_root / slug / img_rel).write_bytes(img_bytes)
            im = Image.open(io.BytesIO(img_bytes))
            w, h = im.size
            gt = norm_bbox(gx - 28, gy - 18, gx + 28, gy + 18, w, h)

            pool = []
            try:
                boxes_obj = json.loads(zf.read(box_path).decode("utf-8"))
                for bval in boxes_obj.values():
                    if isinstance(bval, dict) and "top_left" in bval and "bottom_right" in bval:
                        tl, br = bval["top_left"], bval["bottom_right"]
                        pool.append(norm_bbox(tl[0], tl[1], br[0], br[1], w, h))
            except Exception:
                pass

            cands, gt_idx = build_grounding_candidates(gt, rng, 8, False, pool)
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
                    "metadata": {"task_file": task_path},
                }
            )
        except Exception:
            continue

    if zf:
        zf.close()

    return save_benchmark(
        out_root, slug, "OmniAct", "Writer/omniact", "test", seed,
        "evaluated", f"Holdout deterministic {len(samples)}-sample split (seed={seed}) from {total} test items", total, samples,
        train_n, val_n, test_n,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="data/benchmarks")
    ap.add_argument("--train-samples", type=int, default=64)
    ap.add_argument("--val-samples", type=int, default=64)
    ap.add_argument("--test-samples", type=int, default=64)
    ap.add_argument("--samples", type=int, default=None, help="Optional legacy total samples override (split 1/3 each)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manifest-out", default="reports/split-manifest.json")
    args = ap.parse_args()

    if args.samples is not None:
        test_n = max(1, args.samples // 3)
        val_n = max(1, (args.samples - test_n) // 2)
        train_n = max(1, args.samples - test_n - val_n)
    else:
        train_n, val_n, test_n = args.train_samples, args.val_samples, args.test_samples

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"Downloading deterministic leak-free train/val/test splits "
        f"(train={train_n}, val={val_n}, test={test_n}, seed={args.seed})..."
    )
    entries = [
        fetch_screenspot_v2(out_root, train_n, val_n, test_n, args.seed),
        fetch_screenspot_pro(out_root, train_n, val_n, test_n, args.seed),
        fetch_osworld_g(out_root, train_n, val_n, test_n, args.seed),
        fetch_mind2web(out_root, train_n, val_n, test_n, args.seed),
        fetch_gui360(out_root, train_n, val_n, test_n, args.seed),
        fetch_ui_vision(out_root, train_n, val_n, test_n, args.seed),
        fetch_venusbench_gd(out_root, train_n, val_n, test_n, args.seed),
        fetch_omniact(out_root, train_n, val_n, test_n, args.seed),
    ]

    manifest_obj = {
        "schema_version": "wsp-split-manifest/1",
        "seed": args.seed,
        "hash_algorithm": "sha256(f'{seed}:{slug}:{sample_id}')",
        "target_counts_per_benchmark": {"train": train_n, "val": val_n, "test": test_n},
        "total_counts": {
            "train": sum(e["counts"]["train"] for e in entries),
            "val": sum(e["counts"]["val"] for e in entries),
            "test": sum(e["counts"]["test"] for e in entries),
        },
        "benchmarks": entries,
    }
    manifest_json = json.dumps(manifest_obj, indent=2, ensure_ascii=False)
    (out_root / "split-manifest.json").write_text(manifest_json, encoding="utf-8")
    manifest_out = Path(args.manifest_out)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(manifest_json, encoding="utf-8")
    print(f"Wrote split manifest to {manifest_out} and {out_root / 'split-manifest.json'}")
    print("Done preparing all 8 PRD benchmarks.")


if __name__ == "__main__":
    main()
