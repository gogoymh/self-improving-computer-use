"""Render stage, power, training and latency tables from sealed experiment rows."""

import json

from wcd90_paths import recorded_path
from bbox_frozen import ROOT, checked_bytes, indexed, read_closed
from bbox_metrics import score
from render_bbox_cards import LABELS


def render(report):
    lock, _, records = read_closed(report)
    truth = indexed(checked_bytes(report / "truth.jsonl", lock["truth_sha256"]))
    data = json.loads((report / "data-lock.json").read_bytes())
    runs = json.loads((report / "training.json").read_bytes())
    controls = json.loads((report / "diagnostic-controls.json").read_bytes())
    power = lock["power"]
    lines = [
        "# WCD-90 measured details",
        "",
        f"Development used {data['counts']['dev']} screens. The observed selected detector–Tile disagreement was "
        f"{power['development_discordance']:.3f}. The estimated within-cluster correlation was "
        f"{power['icc']:.3f}, with design effect {power['design_effect']:.3f}. The resulting sample "
        f"target was {power['required_screens']} screens and {power['required_groups']} clusters. "
        f"The frozen test used {power['frozen_screens']} screens in {power['frozen_groups']} clusters.",
        "",
        "## Training and selection",
        "",
        f"The {len(runs['runs'])} primary runs recorded "
        f"{sum(r['log_summary']['exposures'] for r in runs['runs']):,} screen exposures and "
        f"{sum(r['log_summary']['updates'] for r in runs['runs']):,} optimizer updates. "
        "The unique-screen and annotation counts below refer to the manifest of each condition.",
        "",
        "| Condition | Unique screens | Positive boxes | Reviewed background regions | Ignore regions |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in "ABCDE":
        summaries = [r["log_summary"] for r in runs["runs"] if r["condition"] == arm]
        counts = {tuple(s[k] for k in ("unique_screens", "manifest_positive_boxes",
                                      "reviewed_background_regions", "ignore_regions")) for s in summaries}
        if len(counts) != 1:
            raise ValueError("seeds used different annotations or screen counts")
        screens, boxes, backgrounds, ignores = counts.pop()
        lines.append(f"| {arm} | {screens} | {boxes} | {backgrounds} | {ignores} |")
    lines += [
        "",
        "| Condition | Seed | Updates | Supervised exposures | Positive / background anchors or cells | Loop seconds | Peak RSS (MiB) | Development hits / 300 | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in [*runs["runs"], runs["secondary"]]:
        s = r["log_summary"]
        label = r["condition"] if r is not runs["secondary"] else "E, double budget"
        lines.append(
            f"| {label} | {r['seed']} | {s['updates']} | {s['supervised_exposures']}/{s['exposures']} | "
            f"{s['positive_anchors_or_cells']} / {s['background_anchors_or_cells']} | "
            f"{s['training_loop_seconds']:.1f} | {s['peak_rss_bytes'] / 1048576:.1f} | {r['hits']} | {r['p95_ms']:.1f} |"
        )
    lines += [
        "",
        "| Condition | Mean hit rate (%) | Sample SD (percentage points) | Representative seed |",
        "|---|---:|---:|---:|",
    ]
    for arm, seed in zip("ABCDE", runs["representatives"]):
        d = runs["development"][arm]
        lines.append(f"| {arm} | {100 * d['mean_hit_rate']:.2f} | {100 * d['sample_sd']:.2f} | {seed} |")
    lines += [
        "",
        f"Representative checkpoint paths below are relative to the project archive `{runs['archive']}`. "
        "Each directory contains the model, AdamW moments, resume state and per-exposure log.",
        "",
        "| Directory | Model SHA-256 | AdamW state SHA-256 | Resume metadata SHA-256 |",
        "|---|---|---|---|",
    ]
    for arm, seed in zip("ABCDE", runs["representatives"]):
        run = next(r for r in runs["runs"] if r["condition"] == arm and r["seed"] == seed)
        checkpoint = run["segments"][-1]
        path = recorded_path(runs["archive"]) / checkpoint["path"] / "state.json"
        state = json.loads(checked_bytes(path, checkpoint["state_sha256"]))
        lines.append(f"| `{checkpoint['path']}` | `{state['weights']}` | `{state['optimizer']}` | "
                     f"`{checkpoint['state_sha256']}` |")
    lines += [
        "",
        f"The independently selected checkpoint was condition {runs['winner'][0]}, seed {runs['winner'][1]}. "
        "The development-only double-budget control did not enter selection.",
        "",
        "## Development diagnosis",
        "",
        "| Transition | Observed count |",
        "|---|---:|",
    ]
    for name, n in sorted(controls["transitions"].items()):
        lines.append(f"| {name} | {n} |")
    lines += [
        "",
        "| Development procedure | Click hits / 300 | Hittable candidate | p95 (ms) |",
        "|---|---:|---:|---:|",
    ]
    for method, name in (
        ("initial", "Initialized detector"), ("tuned", "Current detector"), ("tile", "Tile"),
        ("order", "Candidate order control"), ("coordinates", "Coordinate control"),
    ):
        m = controls["methods"][method]["all"]
        lines.append(f"| {name} | {m['hits']} | {m['available']} | {m['p95_ms']:.1f} |")
    lines += [
        "",
        "| Detection only | Target type | Center hits / screens | IoU ≥ 0.50 | Mean best IoU | Mean generation (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for role in ("text", "icon", "mixed", "unclear"):
        o = controls["ocr"][role]
        n = o["screens"]
        m = controls["methods"]["tuned"][role]
        lines.append(f"| PP-OCRv6 Small | {role} | {o['center_hits']}/{n} | {o['iou50']} | "
                     f"{o['sum_best_iou']/n:.3f} | {o['elapsed_ms']/n:.1f} |")
        lines.append(f"| Current detector | {role} | {m['center@48']}/{m['n']} | {m['iou50@48']} | "
                     f"{m['mean_best_iou@48']:.3f} | {m['mean_generation_ms']:.1f} |")
    lines += [
        "",
        "## Test errors and cost",
        "",
        "| Method | Candidate misses | Selection errors | Allowed / wrong allowed | Held / failed | 2B passes | OCR calls | Mean generation (ms) | Peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    proposals = []
    measured_arms = {}
    for arm, label in LABELS.items():
        m = score(records[arm], truth)
        measured_arms[arm] = m
        ms = m["mean_generation_ms"]
        latency = "unmeasured" if ms is None else f"{ms:.1f}"
        lines.append(
            f"| {label} | {m['candidate_misses']} | {m['selection_errors']} | {m['allowed']} / "
            f"{m['wrong_allowed']} | {m['held']} / {m['failed']} | {m['forward_passes']} | "
            f"{m['ocr_calls']} | {latency} | {m['peak_rss_bytes'] / 1048576:.1f} |"
        )
        for limit in (8, 16, 32, 48):
            proposals.append(
                f"| {label} | {limit} | {m[f'center@{limit}']}/{m['n']} | "
                f"{m[f'iou50@{limit}']}/{m['n']} | {m[f'mean_best_iou@{limit}']:.3f} |"
            )
        for group, (hits, n) in sorted(m["strata"].items()):
            details.append(f"| {label} | {group} | {hits}/{n} |")
    lines += [
        "",
        "## Detector proposals",
        "",
        "| Method | Rank limit | Target center hits | IoU ≥ 0.50 | Mean best IoU |",
        "|---|---:|---:|---:|---:|",
        *proposals,
        "",
        "## Size and type strata",
        "",
        "| Method | Group | Hits / screens |",
        "|---|---|---:|",
        *details,
        "",
        "Detection metrics exclude fallback grids. The available-candidate count includes all selectable proposals. "
        "Partial annotations support recall for the target. These measurements do not estimate precision over all elements.",
    ]
    examples = {}
    for key in sorted(truth):
        row = records["selected_detector"][key]
        measured = score({key: row}, {key: truth[key]})
        if measured["hits"]:
            continue
        stage = (
            "Prediction failure"
            if measured["failed"]
            else (
                "No hittable candidate" if measured["candidate_misses"] else "Missed available candidate"
            )
        )
        examples.setdefault(stage, (key, row, truth[key]))
    if examples:
        lines += [
            "",
            "## Failure examples",
            "",
            "The table gives the first anonymous ID in sorted order for each observed failure category.",
            "",
            "| Category | Screen ID | Target pixels (xyxy) | Selected pixel | Candidate count |",
            "|---|---|---|---|---:|",
        ]
        for stage, (key, row, target) in sorted(examples.items()):
            box = ", ".join(f"{v:.2f}" for v in target["bbox_px"])
            lines.append(f"| {stage} | {key} | {box} | {row['click_px']} | {len(row['candidates'])} |")
    new = measured_arms["selected_detector"]
    current = measured_arms["tuned"]
    if new["available"] > current["available"] and new["hits"] <= current["hits"]:
        lines += ["", "The experimental detector offered a hittable candidate on more screens than the current "
                  "detector without increasing final hits. A follow-up hypothesis is that 2B selection limits "
                  "accuracy. A comparison with the candidate lists held fixed could test that hypothesis."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "measurement-details.md").write_text(render(ROOT))
