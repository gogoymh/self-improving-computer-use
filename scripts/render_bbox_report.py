"""Render stage, power, training and latency tables from sealed experiment rows."""

import json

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
        "## Test errors and cost",
        "",
        "| Method | Candidate misses | Selection errors | Allowed / wrong allowed | Held / failed | 2B passes | Mean generation (ms) | Peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for arm, label in LABELS.items():
        m = score(records[arm], truth)
        ms = m["mean_generation_ms"]
        latency = "unmeasured" if ms is None else f"{ms:.1f}"
        lines.append(
            f"| {label} | {m['candidate_misses']} | {m['selection_errors']} | {m['allowed']} / "
            f"{m['wrong_allowed']} | {m['held']} / {m['failed']} | {m['forward_passes']} | "
            f"{latency} | {m['peak_rss_bytes'] / 1048576:.1f} |"
        )
        for group, (hits, n) in sorted(m["strata"].items()):
            details.append(f"| {label} | {group} | {hits}/{n} |")
    lines += [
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
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "measurement-details.md").write_text(render(ROOT))
