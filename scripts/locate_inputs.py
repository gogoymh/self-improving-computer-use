"""Validate blind manifests, hashes and split isolation. No benchmark annotations."""

import json
import zipfile
from hashlib import sha256
from pathlib import Path

ROOT = Path("reports/locate")


def restore_images():
    """Restore missing images by digest from the public archive, without metadata."""
    expected = json.loads((ROOT / "images.json").read_text())
    missing = {}
    for split in ("val", "mobile"):
        for row in map(json.loads, (ROOT / f"{split}.jsonl").read_text().splitlines()):
            path = Path(row["image_path"])
            if not path.is_file():
                missing[expected[row["sample_id"]]] = path
    if missing:
        with zipfile.ZipFile("data/cache/screenspotv2_image.zip") as archive:
            for name in archive.namelist():
                if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                data = archive.read(name)
                path = missing.pop(sha256(data).hexdigest(), None)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                if not missing:
                    break


def verify():
    manifest = json.loads(Path("reports/split-manifest-v2.json").read_text())
    val = {
        r["sample_id"]: r["image_sha256"]
        for r in manifest["tuning"]
        if r["benchmark"] == "ScreenSpotV2" and r["role"] == "select"
    }
    used = {r["image_sha256"] for r in manifest["tuning"] + manifest["confirm"]}
    hashes = {}
    for split in ("val", "mobile"):
        rows = list(map(json.loads, (ROOT / f"{split}.jsonl").read_text().splitlines()))
        if len(rows) != 64 or len({r["sample_id"] for r in rows}) != 64:
            raise ValueError("wrong split size")
        for r in rows:
            if set(r) != {"sample_id", "instruction", "image_path"}:
                raise ValueError("unexpected input fields")
            digest = sha256(Path(r["image_path"]).read_bytes()).hexdigest()
            if split == "val" and digest != val.get(r["sample_id"]):
                raise ValueError("unexpected val image")
            if split == "mobile" and digest in used:
                raise ValueError("mobile image reused")
            used.add(digest)
            hashes[r["sample_id"]] = digest
    if hashes != json.loads((ROOT / "images.json").read_text()):
        raise ValueError("image hashes changed")


if __name__ == "__main__":
    restore_images()
    verify()
