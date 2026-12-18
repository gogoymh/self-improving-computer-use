#!/usr/bin/env python3
"""Render both cards and the project README from the independently scored report."""
import json
from pathlib import Path
import sys

from check_wcd87 import ARMS, BBOX, ROOT, V1, digest, read

LABELS = {
    "initial": "Initial bbox + public 2B",
    "tile": "Tile + public 2B",
    "screen": "Tesseract + edges + public 2B",
    "base": "screen-bbox-v1 + d3.1-nano",
    "tuned": "**screen-bbox-v1 + computer-use-2b-v1 (ours)**",
}
PROJECT_URL = "https://github.com/gogoymh/self-improving-computer-use"
REPORT_URL = f"{PROJECT_URL}/blob/preconquer-gogoymh/reports/wcd87/README.md"
BEGIN, END = "<!-- wcd87:begin -->", "<!-- wcd87:end -->"


def pct(value):
    return f"{100 * value:.2f}%"


def counts(hits, n):
    return f"{hits}/{n} ({pct(hits / n)})" if n else "0/0 (undefined)"


def interval(values):
    return f"[{pct(values[0])}, {pct(values[1])}]"


def render():
    scored = read(ROOT / "results.json")
    report = [
        "## Held-out WebClick grounding", "",
        "WebClick contributes 96 screened, distinct screenshots (32 per bucket). "
        "These scores use screenshot-derived proposals and independent labels. The annotation covers "
        "the requested target. The native detector and OCR paths are diagnostic under the current MCP policy. "
        "The permission column measures that policy. OS execution was untested.", "",
    ]
    overall = scored["all"]["arms"]
    initial, trained, base, tile = (overall[name] for name in ("initial", "tuned", "base", "tile"))
    n = trained["n"]
    report += [
        f"Training moved IoU ≥0.50 recall from {initial['iou50@48']}/{n} to "
        f"{trained['iou50@48']}/{n} at 48 proposals. Center recall was "
        f"{trained['center@48']}/{n} for both native checkpoints.",
        f"With identical ordered proposals, public v1 chose a correct point on "
        f"{trained['hit']}/{trained['available']} reachable items and d3.1-nano on "
        f"{base['hit']}/{base['available']}. On all screens, the trained pair hit "
        f"{trained['hit']}/{n}. Tile with public v1 hit {tile['hit']}/{n} and its gate allowed "
        f"{tile['allowed']} predictions, including {tile['wrong_allowed']} incorrect points.",
        "",
    ]
    for bucket in ("all", "agentbrowse", "calendars", "humanbrowse"):
        summary = scored[bucket]
        arms = summary["arms"]
        report += [
            f"### WebClick / {bucket}", "",
            "| Method | Point-in-box (95% screen CI) | Correct among reachable targets | "
            "Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            m = arms[arm]
            n = m["n"]
            report.append(f"| {LABELS[arm]} | {counts(m['hit'], n)} {interval(m['hit_ci95'])} | "
                          f"{counts(m['hit'], m['available'])} | {counts(m['allowed'], n)} | "
                          f"{m['wrong_allowed']} | {m['hold']} | {m['failure']} | "
                          f"{m['mean_elapsed_ms']:.1f} / {m['latency_p95_ms']:.1f} |")
        report += [
            "", "| Proposals | Center recall at 8 / 16 / 32 / 48 | "
            "IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |",
            "|---|---:|---:|---:|",
        ]
        for arm in ("initial", "tile", "screen", "tuned"):
            m = arms[arm]
            center = " / ".join(str(m[f"center@{k}"]) for k in (8, 16, 32, 48))
            quality = " / ".join(str(m[f"iou50@{k}"]) for k in (8, 16, 32, 48))
            generator = LABELS[arm].replace("*", "").split(" + ")[0]
            report.append(f"| {generator} | {center} of {m['n']} "
                          f"{interval(m['center48_ci95'])} at 48 | {quality} of {m['n']} "
                          f"{interval(m['iou50_48_ci95'])} at 48 | {m['mean_best_iou@48']:.3f} |")
        report += [
            "", "| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |",
            "|---|---:|---:|---:|",
        ]
        for arm in ("initial", "tile", "screen", "base"):
            fields = ("hit", "center@48", "iou50@48")
            cells = []
            for metric in fields:
                p = summary["paired"].get(f"tuned-{arm}/{metric}")
                if p:
                    lo, hi = (v * 100 for v in p["ci95"])
                    cells.append(f"{100 * p['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                else:
                    cells.append("Identical proposals")
            report.append(f"| {LABELS[arm]} | " + " | ".join(cells) + " |")
        report.append("")
    report += [
        "Intervals including zero leave the paired result inconclusive. The detector and selector "
        "answer different questions. The conditional selector column uses the same eligible candidates "
        "for the d3.1-nano and trained 2B comparison.",
        "", f"[Protocol, checkpoint hashes, predictions and reproduction commands]({REPORT_URL}).",
    ]
    return "\n".join(report) + "\n"


def render_docs():
    block = render()
    (ROOT / "card-results.md").write_text(block)
    readme = Path("README.md")
    text = readme.read_text()
    if BEGIN in text:
        first = text.split(BEGIN, 1)[0]
        last = text.split(END, 1)[1]
    else:
        heading = "## 30-Second Quickstart\n"
        first, rest = text.split(heading, 1)
        last = "\n\n" + heading + rest
    old_model_sentence = "The one published model is"
    first = first.replace(old_model_sentence, "The published 2B checkpoint is")
    last = last.replace(old_model_sentence, "The published 2B checkpoint is")
    last = last.replace(
        "the proposed Hub name `preconquer/screen-bbox-v1`.",
        "the [Hugging Face card](https://huggingface.co/preconquer/screen-bbox-v1). "
        "The detector checkpoint is distributed in the project repository."
    )
    readme.write_text(first + BEGIN + "\n" + block + END + last)
    card = BBOX / "README.md"
    original = card.read_text().split(BEGIN, 1)[0].rstrip()
    original = original.replace(
        "Local model package for the proposed Hugging Face ID `preconquer/screen-bbox-v1`.",
        "The Hugging Face repository contains this evaluation card. The tested checkpoint is "
        "[distributed in the project repository](https://github.com/gogoymh/self-improving-computer-use/tree/preconquer-gogoymh/artifacts/screen-bbox-v1). "
        "Its model SHA-256 is `fe56a324455acaeea727da7d3b6dbf52abe7a08c4666f7adce03f3d8bc9ba83f`."
    )
    for name in ("BENCHMARK.json", "PROVENANCE.json", "LICENSE", "NOTICE"):
        original = original.replace(
            f"]({name})",
            f"]({PROJECT_URL}/blob/preconquer-gogoymh/artifacts/screen-bbox-v1/{name})",
        )
    original = original.replace("/tree/main/reports/locate/screen-bbox",
                                "/tree/preconquer-gogoymh/reports/locate/screen-bbox")
    card.write_text(original + "\n\n" + BEGIN + "\n" + block + END + "\n")


def update_manifests():
    for directory in (V1, BBOX):
        path = directory / "MODEL_MANIFEST.json"
        manifest = read(path)
        card = directory / "README.md"
        manifest["files_sha256"]["README.md"] = digest(card)
        manifest["files_bytes"]["README.md"] = card.stat().st_size
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def verify_docs():
    block = render()
    assert (ROOT / "card-results.md").read_text() == block
    for path in (Path("README.md"), BBOX / "README.md", V1 / "README.md"):
        assert block in path.read_text(), path
    for directory in (V1, BBOX):
        manifest = read(directory / "MODEL_MANIFEST.json")
        for name, sha in manifest["files_sha256"].items():
            path = directory / name
            # Ignored 2B payload files are available in the mission checkout.
            if directory == BBOX or path.exists():
                assert path.stat().st_size == manifest["files_bytes"][name], path
                assert digest(path) == sha, path


if __name__ == "__main__":
    {"render": render_docs, "manifests": update_manifests}[sys.argv[1]]()
