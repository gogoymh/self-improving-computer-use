#!/usr/bin/env python3
"""Render the integrated evaluation tables from reports/integrated-v1/report.json.

One Markdown section (reports/integrated-v1/card.md) is shared byte for byte by the repository
README.md (between the integrated-v1 markers), the computer-use-2b-v1 card (generate_lora_model_card
includes it) and the screen-bbox-v1 card (scripts/run_yolox_release.py card()). The three experiments
stay in separate subsections; only experiment 3 combines the two models.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/integrated-v1"
README = ROOT / "README.md"
BEGIN, END = "<!-- integrated-v1:begin -->", "<!-- integrated-v1:end -->"
AFTER = "<!-- wcd87:end -->"
REPORT_URL = "https://github.com/gogoymh/self-improving-computer-use/blob/preconquer-gogoymh/reports/integrated-v1/README.md"
PREVIOUS = "Previous screen-bbox-v1 (anchor)"
OURS = "**screen-bbox-v1 (ours)**"
LABELS = {"previous_anchor": PREVIOUS, "ours": OURS}
SPLITS = (("development", "Development"), ("extension", "Extension"), ("holdout", "Holdout"))
PROCEDURES = (("one_pass", "One pass"), ("shortlist", "Shortlist verification"),
              ("every_candidate", "Every candidate verified"))
BENCHMARKS = (("ScreenSpotV2", "ScreenSpot-v2"), ("ScreenSpotPro", "ScreenSpot-Pro"), ("OSWorldG", "OSWorld-G"),
              ("MultimodalMind2Web", "Mind2Web"), ("UiVision", "UI-Vision*"),
              ("VenusBenchGd", "VenusBench-GD*"), ("OmniAct", "OmniAct*"))
COHORTS = (("agentbrowse", "Agent browsing"), ("calendars", "Calendars"), ("humanbrowse", "Human browsing"))


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


def frac(k, n):
    return f"{k}/{n} ({pct(k / n) if n else '–'})"


def ci(pair):
    return f"[{pct(pair[0])}, {pct(pair[1])}]"


def pp(value):
    return f"{value * 100:+.2f}"


def p_text(p):
    return f"p = {p:.1e}" if p < 0.0001 else f"p = {p:.4f}"


def bold_row(label, cells):
    if label.startswith("**"):
        cells = [f"**{c}**" if c not in ("", "–") else c for c in cells]
    return f"| {label} | " + " | ".join(cells) + " |"


def experiment1(e1):
    lines = [
        "### Experiment 1: screen-bbox-v1 alone (screenshot only)",
        "",
        "The detector reads only screenshot pixels; no decision model takes part. Recall@K counts screens "
        "whose target overlaps one of the first K boxes at IoU ≥ 0.5. Center hit counts screens where a "
        "box center lies inside the target; pixel hit uses the rounded click pixel. Both detectors ran on "
        "the same splits with the same scorer on Apple Metal, and predictions were sealed before scoring.",
        "",
        "| Split | Detector | Screens | Recall@8 | Recall@16 | Recall@32 | Recall@48 | Mean best IoU | Center hit | Pixel hit | p50 ms | p95 ms | Peak RSS MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in SPLITS:
        for arm in ("previous_anchor", "ours"):
            s = e1[arm][key]
            cells = [str(s["n"]), pct(s["recall8"]), pct(s["recall16"]), pct(s["recall32"]), pct(s["recall48"]),
                     f"{s['mean_best_iou']:.4f}", pct(s["float_center_hit"]), pct(s["rounded_pixel_hit"]),
                     f"{s['p50_ms']:.1f}", f"{s['p95_ms']:.1f}", f"{s['peak_rss_bytes'] / 2**20:.0f}"]
            lines.append(f"| {name} | {LABELS[arm]} | " + " | ".join(
                f"**{c}**" if arm == "ours" else c for c in cells) + " |")
    sentences = []
    for key, name in SPLITS:
        o, b = e1["ours"][key], e1["previous_anchor"][key]
        diff = o["recall48"] - b["recall48"]
        sentences.append(f"{name.lower()} {pp(diff)} pp Recall@48 "
                         f"and {o['p95_ms'] - b['p95_ms']:+.1f} ms p95")
    lines += ["", "Released minus previous detector: " + "; ".join(sentences) + ".", ""]
    return lines


def experiment2(e2):
    lines = [
        "### Experiment 2: computer-use-2b-v1 alone (perfect candidates)",
        "",
        "These are selection accuracies **given perfect candidates**: each question lists the verified "
        "ground-truth candidate boxes in a fixed order with the answer hidden, on the 1,050-sample confirm "
        "split (150 per benchmark). "
        "They do not include detection. The comparison models are in "
        "[What the weight edit adds](#what-the-weight-edit-adds) on the repository page.",
        "",
        "| Selection with perfect candidates | " + " | ".join(n for _, n in PROCEDURES) + " |",
        "|---|---:|---:|---:|",
        "| **computer-use-2b-v1 (ours)** | " + " | ".join(
            f"**{p['macro_overall_pct']:.2f}%** <sub>[{p['wilson_low_pct']:.1f}, {p['wilson_high_pct']:.1f}]</sub>"
            for p in (e2["procedures"][k] for k, _ in PROCEDURES)) + " |",
        "",
        "Per benchmark, computer-use-2b-v1 (ours), accuracy (%), n = 150 per benchmark:",
        "",
        "| Procedure | " + " | ".join(n for _, n in BENCHMARKS) + " | Avg |",
        "|---|" + "---:|" * (len(BENCHMARKS) + 1),
    ]
    for key, name in PROCEDURES:
        p = e2["procedures"][key]
        lines.append(f"| {name} | " + " | ".join(f"{p['benchmarks'][b]:.1f}" for b, _ in BENCHMARKS)
                     + f" | {p['macro_overall_pct']:.1f} |")
    lines += ["", "\\* Holdout benchmark, never used for fitting the weights.", ""]
    return lines


def main_table(detectors):
    lines = [
        "| Detector + computer-use-2b-v1 | Click hit (95% CI) | Target reachable | Correct when reachable | Gate allowed | Wrong allowed (misclick) | Gate abstained | OS execution | Mean / p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("previous_anchor", "ours"):
        s = detectors[arm]
        n = s["screens"]
        lines.append(bold_row(LABELS[arm], [
            f"{frac(s['hit'], n)} {ci(s['hit_ci95'])}", frac(s["reachable"], n),
            frac(s["hit"], s["reachable"]), frac(s["gate_allowed"], n), frac(s["gate_allowed_wrong"], n),
            str(s["gate_abstained"]), "Not run", f"{s['latency_mean_ms']:.1f} / {s['latency_p95_ms']:.1f}",
        ]))
    return lines


def experiment3(e3, principle):
    all_ = e3["cohorts"]["all"]
    d, pair = all_["detectors"], all_["paired_ours_minus_previous"]
    n = e3["screens"]
    leak = e3["leakage"]
    zero = all(v == 0 for entry in leak.values() for v in entry.values())
    hit = pair["hit"]
    significant = hit["mcnemar_p"] < 0.05
    proc = e3["procedure"]
    lines = [
        "### Experiment 3: screen-bbox-v1 + computer-use-2b-v1 (integrated)",
        "",
        f"{principle} The decision model is fixed to the public computer-use-2b-v1 and only the detector "
        f"changes. Both pairs saw the same {n} held-out WebClick screens ({', '.join(f'{c[1].lower()} 32' for c in COHORTS)}), "
        "the same instructions and the same inference procedure: pixels and instruction only, at most "
        f"{proc['budget']} detector boxes, Shortlist verification, the calibrated gate book, detector on CPU "
        f"{proc['detector_dtype']} and the 2B model on Metal {proc['decision_dtype']}. "
        + ("None of the screens matches a detector training, selection, extension or holdout screen, or a "
           "decision-model fit, select, gate or confirm screen, by ID, content hash or near-duplicate hash. "
           if zero else "Some screens overlap a training or selection set; see the report. ")
        + "Predictions were written and hashed before the labels were read.",
        "",
        "Click hit is the share of screens where the chosen point lies inside the target. Target reachable "
        "means some candidate point lies inside it. Gate allowed counts confident predictions under the "
        "calibrated gate; wrong allowed is the misclick rate over all screens. The current `cu_locate` "
        "policy keeps native detector paths diagnostic, so it allowed 0 clicks for both detectors. No "
        "click was sent to the OS, so OS execution success was not measured.",
        "",
        *main_table(d),
        "",
        f"Against the previous anchor detector, click hit changes by {pp(hit['difference'])} pp "
        f"[{pp(hit['ci95'][0])}, {pp(hit['ci95'][1])}] ({hit['wins']} screen{'s' * (hit['wins'] != 1)} gained, "
        f"{hit['losses']} lost, "
        f"exact McNemar {p_text(hit['mcnemar_p'])}). "
        + ("The difference is significant at p < 0.05." if significant else
           "The difference is not significant at p < 0.05.")
        + f" Target reachability changes by {pp(pair['reachable']['difference'])} pp "
        f"(exact McNemar {p_text(pair['reachable']['mcnemar_p'])}). With the released detector, "
        f"{d['ours']['detection_miss']} of {n} targets had no candidate point before selection "
        f"(previous: {d['previous_anchor']['detection_miss']}), and the 2B model chose wrongly on "
        f"{d['ours']['wrong_choice']} of the {d['ours']['reachable']} reachable targets "
        f"(previous: {d['previous_anchor']['wrong_choice']} of {d['previous_anchor']['reachable']}). "
        "Latency includes detector inference on CPU; experiment 1 timed the detectors on Metal. "
        "Earlier WebClick tables in this project used an older anchor checkpoint and gate book, so their "
        "numbers are not comparable with these.",
        "",
        "Where each screen was lost:",
        "",
        "| Detector + computer-use-2b-v1 | Hit | Detection miss | 2B wrong choice | Error | Allowed, correct | Allowed, wrong | Abstained, correct | Abstained, wrong |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("previous_anchor", "ours"):
        s = d[arm]
        lines.append(bold_row(LABELS[arm], [
            str(s["hit"]), str(s["detection_miss"]), str(s["wrong_choice"]), str(s["error"]),
            str(s["gate_allowed"] - s["gate_allowed_wrong"]), str(s["gate_allowed_wrong"]),
            str(s["gate_abstained_correct"]), str(s["gate_abstained"] - s["gate_abstained_correct"]),
        ]))
    lines += [
        "",
        "By cohort:",
        "",
        "| Cohort | Detector + computer-use-2b-v1 | Click hit (95% CI) | Target reachable | Correct when reachable | Gate allowed | Wrong allowed | Mean / p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in COHORTS:
        cd = e3["cohorts"][key]["detectors"]
        for arm in ("previous_anchor", "ours"):
            s = cd[arm]
            m = s["screens"]
            cells = [f"{frac(s['hit'], m)} {ci(s['hit_ci95'])}", frac(s["reachable"], m),
                     frac(s["hit"], s["reachable"]), frac(s["gate_allowed"], m), frac(s["gate_allowed_wrong"], m),
                     f"{s['latency_mean_ms']:.1f} / {s['latency_p95_ms']:.1f}"]
            lines.append(f"| {name} | {LABELS[arm]} | " + " | ".join(
                f"**{c}**" if arm == "ours" else c for c in cells) + " |")
    lines += [
        "",
        "Per cohort, ours minus previous click hit: " + "; ".join(
            f"{name.lower()} {pp(e3['cohorts'][key]['paired_ours_minus_previous']['hit']['difference'])} pp "
            f"({p_text(e3['cohorts'][key]['paired_ours_minus_previous']['hit']['mcnemar_p'])})"
            for key, name in COHORTS) + ".",
        "",
        "Detector boxes in the same run (fallback grid excluded):",
        "",
        "| Detector | Center hit at 8 / 16 / 32 / 48 | IoU ≥ 0.5 at 8 / 16 / 32 / 48 | Mean best IoU at 48 |",
        "|---|---:|---:|---:|",
    ]
    for arm in ("previous_anchor", "ours"):
        p = d[arm]["proposals"]
        lines.append(bold_row(LABELS[arm], [
            " / ".join(str(p[f"center@{k}"]) for k in (8, 16, 32, 48)) + f" of {n}",
            " / ".join(str(p[f"iou50@{k}"]) for k in (8, 16, 32, 48)) + f" of {n}",
            f"{p['mean_best_iou@48']:.4f}",
        ]))
    lines += [
        "",
        f"[Protocol, leakage audit, sealed predictions and checks]({REPORT_URL}).",
        "",
    ]
    return lines


def section(report):
    return "\n".join([
        "## Integrated evaluation: screen-bbox-v1 + computer-use-2b-v1",
        "",
        "Three separate experiments. Experiment 1 measures the detector alone, experiment 2 measures the "
        "decision model alone on perfect candidates, and experiment 3 combines them.",
        "",
        *experiment1(report["experiment1_screen_bbox_alone"]),
        *experiment2(report["experiment2_decision_alone"]),
        *experiment3(report["experiment3_integrated"], report["principle"]),
    ])


def report_readme(report, card):
    lock = json.loads((OUT / "lock.json").read_text())
    rows = ["| Set | Screens | ID overlap | Content hash overlap | Near-duplicate overlap |", "|---|---:|---:|---:|---:|"]
    names = {
        "detector_training": "screen-bbox-v1 training (10,000 ScreenParse screens)",
        "detector_selection": "screen-bbox-v1 checkpoint selection (development)",
        "detector_extension": "screen-bbox-v1 extension",
        "detector_holdout": "screen-bbox-v1 holdout",
        "decision_fit_select_gate_confirm": "computer-use-2b-v1 fit, select, gate and confirm",
    }
    for key, entry in lock["leakage"].items():
        near = entry.get("near_overlap")
        near_text = str(near) if near is not None else (
            f"0 (frozen split audit removed {entry['near_overlap_audit']['removed_before_split']})")
        rows.append(f"| {names[key]} | {entry['screens']:,} | {entry['id_overlap']} | "
                    f"{entry['rgb_sha256_overlap'] + entry['source_sha256_overlap']} | {near_text} |")
    fp = report["checkpoints"]
    return "\n".join([
        "# Integrated evaluation (experiment 3)",
        "",
        "Files: [lock.json](lock.json) (split, checkpoints, binary, leakage audit, pinned before inference), "
        "[predictions.jsonl](predictions.jsonl) (sealed per-screen predictions, no image paths), "
        "[seal.json](seal.json) (prediction hash written before any label was read), "
        "[report.json](report.json) (scores), [card.md](card.md) (the section shared by README.md and both model cards), "
        "[hub.json](hub.json) (the Hugging Face commits that carry it).",
        "",
        "## Checkpoints",
        "",
        "| Model | SHA-256 |",
        "|---|---|",
        f"| preconquer/screen-bbox-v1 (`model.safetensors`) | `{fp['preconquer/screen-bbox-v1']}` |",
        f"| Previous screen-bbox-v1 anchor detector (`model.safetensors`) | `{fp['previous_anchor']}` |",
        f"| preconquer/computer-use-2b-v1 (engine fingerprint of the sorted file digests) | `{fp['preconquer/computer-use-2b-v1']}` |",
        "",
        "## Leakage audit",
        "",
        "The evaluation screens are the 96-screen WebClick test split frozen before any of these models "
        "was evaluated on it. Content hash compares both the source file SHA-256 and the dimension-prefixed "
        "RGB SHA-256. Near duplicates use a 9×8 difference hash with Hamming distance ≤ 6 at an aspect "
        "ratio within 10%.",
        "",
        *rows,
        "",
        "## Reproduce",
        "",
        "```bash",
        "cargo build --locked --release -p sicu-cli --features metal --bin sicu --example blind_locate",
        "python3 scripts/run_integrated_eval.py lock     # pins split, checkpoints, binary, leakage",
        "python3 scripts/run_integrated_eval.py run      # inference + seal (labels unread)",
        "python3 scripts/run_integrated_eval.py score    # joins labels, writes report.json",
        "python3 scripts/run_integrated_eval.py render   # card.md, this README, README.md block",
        "python3 scripts/check_integrated_eval.py report # independent rescore and document check",
        "```",
        "",
        "The WebClick screenshots live in the ignored `target/wcd87/` work directory "
        "(see [reports/wcd87/README.md](../wcd87/README.md)); the previous anchor detector is under "
        "`data/cache/wcd90-sources/runs/` and the released detector under `data/cache/screen-bbox-v1-release/`.",
        "",
        card,
    ])


def render():
    report = json.loads((OUT / "report.json").read_text())
    card = section(report)
    (OUT / "card.md").write_text(card)
    (OUT / "README.md").write_text(report_readme(report, card))
    text = README.read_text()
    block = f"{BEGIN}\n{card}{END}"
    if BEGIN in text:
        head, rest = text.split(BEGIN, 1)
        text = head + block + rest.split(END, 1)[1]
    else:
        text = text.replace(AFTER, f"{AFTER}\n\n{block}", 1)
    README.write_text(text)


if __name__ == "__main__":
    render()
