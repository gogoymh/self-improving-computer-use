"""Lock three-seed development selection, then measure the fixed holdout once."""

import argparse
import json
import subprocess
import statistics
import random
from collections import defaultdict

from check_bbox_repair import collect, dev_truth, select, verify_predictions
from run_bbox_repair import (
    CACHE,
    DETECT,
    OUTPUT,
    PROJECT,
    PUBLIC,
    digest,
    rows,
)

BASELINE = CACHE / "runs/C-87/10000/model.safetensors"
LEGACY = OUTPUT / "legacy-target/release/examples/bbox_standalone"


def immutable(path, record):
    from bbox_repair_paths import seal

    seal(path, (json.dumps(record, sort_keys=True, indent=2) + "\n").encode())


def ranking_choice(winner, generate=False):
    """Compare the two fixed rankings at the same selected epoch across all seeds."""
    if not winner.name.startswith("anchor-"):
        return DETECT, []
    grouped = OUTPUT / "ranking-bin/bbox_standalone"
    epoch = winner.name.split("-")[-1]
    results = []
    truth = dev_truth()
    for seed in (17, 42, 87):
        run = OUTPUT / f"anchor-D-{seed}-{epoch}"
        weights = run / "model.safetensors"
        path = OUTPUT / ("grouped-" + run.name + ".jsonl")
        if generate and not path.exists():
            subprocess.run(
                [
                    grouped,
                    "--checkpoint",
                    weights,
                    "--inputs",
                    OUTPUT / "dev-inputs.jsonl",
                    "--output",
                    path,
                    "--device",
                    "metal",
                ],
                check=True,
            )
        results.append(
            dict(
                seed=seed,
                weights=digest(weights),
                predictions=digest(path),
                grouped=verify_predictions(path, truth, digest(weights)),
                original=verify_predictions(
                    run / "development-boxes.jsonl", truth, digest(weights)
                ),
            )
        )

    def order(method):
        return tuple(
            sign * statistics.mean(row[method][key] for row in results)
            for sign, key in ((1, "recall48"), (1, "mean_best_iou"), (-1, "p95_ms"))
        )

    return (grouped if order("grouped") > order("original") else DETECT), results


def lock():
    measurements = collect()
    winner = select(measurements)
    predictor, ranking = ranking_choice(winner, generate=True)
    table = []
    for (arch, cohort, seed, epoch), result in sorted(measurements.items()):
        path = OUTPUT / f"{arch}-{cohort}-{seed}-epoch{epoch}"
        table.append(
            dict(
                arch=arch,
                cohort=cohort,
                seed=seed,
                epoch=epoch,
                **json.loads((path / "development.json").read_bytes()),
            )
        )
    immutable(PUBLIC / "development.json", table)
    immutable(
        PUBLIC / "model-lock.json",
        dict(
            candidate=winner.name,
            weights=digest(winner / "model.safetensors"),
            baseline_weights=digest(BASELINE),
            predictor=digest(predictor),
            ranking=ranking,
            baseline_predictor=digest(LEGACY),
            development=digest(PUBLIC / "development.json"),
            split_lock=digest(PUBLIC / "split-lock.json"),
            representative_seed=42,
            budget=48,
            device=json.loads((winner / "state.json").read_bytes())["config"]["device"],
        ),
    )


def paired_interval(first, second, truth, groups):
    from replay_bbox_baseline import iou

    def hits(path):
        targets = {r["id"]: r["bbox"] for r in truth}
        return {
            r["id"]: int(
                any(
                    iou([v / 1000 for v in p["bbox"]], targets[r["id"]]) >= 0.5
                    for p in r["boxes"]
                )
            )
            for r in rows(path)
        }

    old, new = hits(first), hits(second)
    per_group = defaultdict(list)
    for key, v in old.items():
        per_group[groups[key]].append(new[key] - v)
    totals = [(sum(v), len(v)) for v in per_group.values()]
    rng = random.Random(95)
    samples = []
    for _ in range(10000):
        sample = rng.choices(totals, k=len(totals))
        samples.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    samples.sort()
    return {
        "groups": len(totals),
        "recall48_difference": sum(sum(v) for v in per_group.values()) / len(old),
        "ci95": [samples[249], samples[9749]],
    }


def measure():
    locked = json.loads((PUBLIC / "model-lock.json").read_bytes())
    if (
        locked["development"] != digest(PUBLIC / "development.json")
        or locked["split_lock"] != digest(PUBLIC / "split-lock.json")
    ):
        raise ValueError("development or split changed since model lock")
    directory = OUTPUT / "comparison"
    directory.mkdir(exist_ok=True)
    predictor, ranking = ranking_choice(OUTPUT / locked["candidate"])
    if ranking != locked["ranking"] or digest(predictor) != locked["predictor"]:
        raise ValueError("ranking changed since model lock")
    results = {}
    for cohort in ("development", "extension", "holdout"):
        truth = (
            dev_truth()
            if cohort == "development"
            else rows(PUBLIC / f"{cohort}-truth.jsonl")
        )
        inputs = OUTPUT / (
            "dev-inputs.jsonl" if cohort == "development" else cohort + "-inputs.jsonl"
        )
        if cohort == "holdout":
            immutable(
                directory / "holdout-run.json",
                {
                    "lock": digest(PUBLIC / "model-lock.json"),
                    "inputs": digest(inputs),
                    "truth": digest(PUBLIC / "holdout-truth.jsonl"),
                },
            )
        artifacts = []
        for tag, checkpoint, binary, key, exe in (
            ("baseline", BASELINE, LEGACY, "baseline_weights", "baseline_predictor"),
            (
                "candidate",
                OUTPUT / locked["candidate"] / "model.safetensors",
                predictor,
                "weights",
                "predictor",
            ),
        ):
            if locked[key] != digest(checkpoint) or locked[exe] != digest(binary):
                raise ValueError(f"{tag} checkpoint or executable changed since model lock")
            path = directory / (tag + "-" + cohort + ".jsonl")
            if not path.exists():
                subprocess.run(
                    [
                        binary,
                        "--checkpoint",
                        checkpoint,
                        "--inputs",
                        inputs,
                        "--output",
                        path,
                        "--device",
                        locked["device"],
                    ],
                    check=True,
                )
            artifacts.append((tag, path, locked[key]))
        # Both prediction files are closed before scoring either one.
        results[cohort] = {
            tag: dict(
                sha256=digest(path), score=verify_predictions(path, truth, weight)
            )
            for tag, path, weight in artifacts
        }
        groups = {
            r["id"]: r["cluster"] if cohort == "development" else r["site"]
            for r in truth
        }
        results[cohort]["paired"] = paired_interval(
            artifacts[0][1], artifacts[1][1], truth, groups
        )
    immutable(PUBLIC / "comparison.json", results)


def render():
    lock = json.loads((PUBLIC / "model-lock.json").read_bytes())
    comparison = json.loads((PUBLIC / "comparison.json").read_bytes())
    content = [
        "## WCD-95 screenshot-only detector comparison",
        "",
        "The detector receives the screenshot pixels. Each screen has one evaluation target. Recall is the fraction of screens with a proposal at IoU ≥ 0.5 within the indicated budget. Timing covers proposal generation and model inference after image decoding.",
        "",
        "| Cohort | Detector | Screens | R@8 | R@16 | R@32 | R@48 | Mean best IoU | Float center | Pixel click | p50 ms | p95 ms | Peak RSS MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort in ("development", "extension", "holdout"):
        for variant in ("baseline", "candidate"):
            s = comparison[cohort][variant]["score"]
            metrics = [
                s[k]
                for k in (
                    "recall8",
                    "recall16",
                    "recall32",
                    "recall48",
                    "mean_best_iou",
                    "float_center_hit",
                    "rounded_pixel_hit",
                    "p50_ms",
                    "p95_ms",
                )
            ] + [s["peak_rss_bytes"] / 1048576]
            content.append(
                f"| {cohort} | {variant} | {s['n']} | "
                + " | ".join(f"{v:.4f}" for v in metrics)
                + " |"
            )
    content += [
        "",
        f"The frozen baseline is C-87. The three-seed development comparison selected `{lock['candidate']}` with SHA-256 `{lock['weights']}`. Checkpoints and optimizer moments are under `data/cache/wcd95/`. The released checkpoint remains in its original location.",
        "",
        "The 50 extension screens include desktop icons, desktop applications and long web pages. Six previously unused native OmniAct desktop screenshots survived historical overlap checks. A single holdout miss moves Recall@48 by 16.7 percentage points. The original 1,664-screen test already had recorded predictions and was excluded. Partial annotations support target recall and center coverage.",
        "",
        "Reproduce the original matching and stage counts with `python3 scripts/replay_bbox_baseline.py --traces`. Rebuild the old detector with `sh scripts/build_bbox_baseline.sh`. Use `python3 scripts/prepare_bbox_repair.py` and `python3 scripts/prepare_bbox_repair_splits.py` before training. Build the primary study training and inference binaries with `sh scripts/build_bbox_study.sh`. Build the later ranking experiment with `CARGO_TARGET_DIR=$PWD/data/cache/wcd95/grouped-target cargo build --locked --release -p sicu-cli --features metal --example bbox_standalone` and archive that binary as `data/cache/wcd95/ranking-bin/bbox_standalone` before measuring it with `python3 scripts/compare_bbox_ranking.py`. Run `python3 scripts/run_bbox_repair.py wide` and `python3 scripts/run_bbox_repair.py anchor`. Freeze the representative checkpoint with `python3 scripts/finish_bbox_repair.py lock` before `python3 scripts/finish_bbox_repair.py measure`. Recount the saved records with `python3 scripts/check_bbox_repair.py evaluation`.",
        "",
    ]
    content += [
        "### Training and selection",
        "",
        "The original matching replay used float32 IoU and Rust’s last-maximum tie rule. Choosing the first tied label gives 14,973 distinct labels. Float64 with last-tie matching gives 14,974. The original trainer used 14,971 of 17,876 labels, skipped positives on 47 screens, and used 32,277 positive and 432 background anchors across 2,000 screens.",
        "",
    ]
    runtime = json.loads((PUBLIC / "runtime.json").read_bytes())
    content.append(
        f"Training used {runtime['host']} with {runtime['ram_bytes'] / 2**30:g} GiB unified memory, macOS {runtime['system']}, {runtime['rust']} and {runtime['device']}. The private study binaries and the compiler, Cargo lock and predictor fingerprints are listed in `reports/wcd95/runtime.json`."
    )
    content.extend(["", runtime["reproduction_note"], ""])
    from collections import Counter

    ext = rows(PUBLIC / "extension-truth.jsonl")
    counts = Counter(r["source"] for r in ext)
    content.append(
        "Extension sources: "
        + ", ".join(f"{k} ({n} screens)" for k, n in sorted(counts.items()))
        + f". Widths span {min(r['width'] for r in ext)}–{max(r['width'] for r in ext)} pixels and heights span {min(r['height'] for r in ext)}–{max(r['height'] for r in ext)} pixels."
    )
    content.extend(
        [
            "",
            "Reproduce the control checkpoints with `python3 scripts/bbox_repair_controls.py`, `python3 scripts/bbox_repair_overfit.py`, `python3 scripts/bbox_repair_supervision.py` and `python3 scripts/bbox_repair_capacity.py`. Recount with `python3 scripts/audit_bbox_transforms.py`, `python3 scripts/audit_bbox_repair.py`, `python3 scripts/audit_bbox_checkpoint.py` and `python3 scripts/audit_bbox_proposal_sources.py`. Replay the historical three-seed comparator with `python3 scripts/replay_bbox_conditions.py`. Each primary training command is archived beside its checkpoint as `<run>-command.json`.",
            "",
        ]
    )
    overfit = json.loads((PUBLIC / "overfit.json").read_bytes())
    for name, result in overfit.items():
        matched = round(result["recall48"] * result["labels"])
        content.append(
            f"The eight-screen overfit probe {name} matched {matched}/{result['labels']} original labels. Its mean best IoU was {result['mean_best_iou']:.4f}."
        )
    content.append("")
    supervision = json.loads((PUBLIC / "supervision.json").read_bytes())
    for name in ("unaugmented", "after"):
        c = supervision[name]["counts"]
        content.append(
            f"The repaired {'unaugmented' if name == 'unaugmented' else 'augmented seed-17'} epoch used {c['unique']:,} labels, {c['positives']:,} foreground and {c['background']} reviewed background candidates across {c['background_screens']} screens with background. It skipped {c['skipped']} screens."
        )
    content += [
        "",
        "The anchor head has 29,861 parameters. The seven-field dense head uses bounded offsets to represent targets smaller than its feature stride. In the controlled width comparison the compact and wide variants have 1,920 and 46,080 parameters respectively.",
        "",
        "| Eight-screen training control | Updates | First eight mean loss | Last eight mean loss | Development R@48 |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in json.loads((PUBLIC / "controls.json").read_bytes()):
        content.append(
            f"| {c['name']} | {c['updates']} | {c['first_loss']:.4f} | {c['last_loss']:.4f} | {c['score']['recall48']:.4f} |"
        )
    content += [
        "",
        "The main runs accumulate one screen at a time to an effective batch of eight. Ten thousand exposures allow 1,250 updates. The rate probes compare 0.0003 and 0.001 on the same 128 exposures. Warmup and cosine decay follow the optimizer step. The five-epoch maximum, two-epoch patience and 4,096 MiB per-process RSS limit are stored in the protocol.",
        "",
        "| Condition | Epoch | Seed 17 R@48 | Seed 42 R@48 | Seed 87 R@48 | Mean ± sample SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    table = json.loads((PUBLIC / "development.json").read_bytes())
    historical = json.loads((PUBLIC / "historical.json").read_bytes())

    def add(name, epoch, values):
        content.append(
            f"| {name} | {epoch} | "
            + " | ".join(f"{v:.4f}" for v in values)
            + f" | {statistics.mean(values):.4f} ± {statistics.stdev(values):.4f} |"
        )

    for cond in ("B", "C"):
        add(
            "Original " + cond,
            5,
            [
                historical[f"{cond}-{seed}"]["score"]["recall48"]
                for seed in (17, 42, 87)
            ],
        )
    for arch in ("anchor", "wide"):
        for cohort in ("C", "D"):
            for epoch in range(1, 6):
                records = sorted(
                    (
                        r
                        for r in table
                        if (r["arch"], r["cohort"], r["epoch"]) == (arch, cohort, epoch)
                    ),
                    key=lambda r: r["seed"],
                )
                if len(records) == 3:
                    add(
                        f"{arch} / {cohort}",
                        epoch,
                        [r["score"]["recall48"] for r in records],
                    )
    content += [
        "",
        "Each row contains all three seeds. C uses 2,000 screens and D uses 10,000. The public development receipt retains every individual epoch, including epochs reached by only one or two seeds before the other runs stopped.",
        "",
    ]
    for cohort, r in comparison.items():
        p = r["paired"]
        lo, hi = p["ci95"]
        content.append(
            f"The {cohort} candidate minus baseline difference was {p['recall48_difference'] * 100:+.2f} percentage points. Its paired 95% bootstrap interval across {p['groups']} site or application groups was [{100 * lo:+.2f}, {100 * hi:+.2f}]."
        )
    stages = json.loads((PUBLIC / "postprocessing.json").read_bytes())["counts"]["all"]
    content += [
        "",
        f"With identical frozen C-87 candidates, original / corrected / rounded coverage at IoU 0.5 was {stages['original']} / {stages['corrected']} / {stages['rounded']} screens. Modified suppression retained {stages['new_deduplicated']} screens versus {stages['old_deduplicated']}. The new top 48 retained {stages['new_top48']} versus {stages['old_top48']}. This controlled ablation isolates postprocessing from retraining.",
        "",
        "The annotation audit includes full buttons, text with padding, small utility icons, full product cards and one training label obscured by a language modal. Historical annotations retain their original geometry. Background review records the native annotation index and visible reason for each decision. Check per-role and per-area label denominators in `reports/wcd95/supervision.json`, per-type counts in `reports/wcd95/comparison.json` and failure IDs in `reports/wcd95/postprocessing.json`.",
        "",
    ]
    content.extend(["### Ranking and model capacity", ""])
    for name, row in json.loads(
        (PUBLIC / "dense-localization.json").read_bytes()
    ).items():
        c = row["counts"]
        content.append(
            f"In {name}, {c['hits']}/300 screens had an IoU 0.5 hit. Substituting the target center after inference left {c['any_compatible_size']} screens with a compatible box size among the 48. Substituting the target size instead left {c['any_compatible_center']} screens with a compatible center. These diagnostics use targets only to explain the sealed predictions."
        )
    content.append("")
    for name, row in json.loads(
        (PUBLIC / "proposal-sources.json").read_bytes()
    ).items():
        c = row["counts"]
        content.append(
            f"In {name}, grid proposals took {c['grid_slots']:,} of {c['slots']:,} slots and matched on {c['any_grid_hit_in_top48']} screens. The first 48 surviving contour boxes matched on {c['first48_surviving_contours_hit']} screens versus {c['hits']} with the combined ranking."
        )
    content.append("")
    for row in json.loads((PUBLIC / "capacity.json").read_bytes()):
        content.append(
            f"On the 2,000-screen capacity control, seed {row['seed']} scored {row['compact']['recall48']:.4f} for compact and {row['wide']['recall48']:.4f} for wide after {row['updates'][0]} updates."
        )
    content.append("")
    for name, result in json.loads(
        (PUBLIC / "grouped-ranking.json").read_bytes()
    ).items():
        content.append(
            f"With the development ranking correction, {name} changed from {result['before_recall48']:.4f} to {result['after']['recall48']:.4f} Recall@48 on the same pixels and weights. See the ranking addendum for when the rule was fixed."
        )
    content.append("")
    batch = json.loads((PUBLIC / "yolox-first-batch.json").read_bytes())
    content.extend([
        "### YOLOX-S simultaneous batch on Metal", "",
        f"After the first optimizer update on eight real augmented inputs (four 2×2 mosaics), "
        f"{batch['changed_convolutions']} of {batch['convolutions']} convolution weight tensors changed. "
        f"The Metal allocator reported {batch['metal_allocated_bytes'] / 2**30:.2f} GiB. "
        f"This checkpoint scored {batch['score']['recall48']:.4f} Recall@48 on the original "
        f"{batch['score']['n']} development images. This is a first-update measurement. "
        "Weights and optimizer state are in `data/cache/wcd95/yolox-mosaic-batched/8/`.", ""
    ])
    return "\n".join(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "measure", "report"))
    stage = p.parse_args().stage
    if stage == "lock":
        lock()
    elif stage == "measure":
        measure()
    else:
        text = render()
        (PUBLIC / "README.md").write_text(text)
        readme = PROJECT / "README.md"
        existing = readme.read_text()
        begin = "<!-- wcd95:begin -->"
        end = "<!-- wcd95:end -->"
        section = begin + "\n" + text + end
        if begin in existing:
            left, rest = existing.split(begin, 1)
            _, right = rest.split(end, 1)
            readme.write_text(left + section + right)
        else:
            readme.write_text(existing.rstrip() + "\n\n" + section + "\n")
