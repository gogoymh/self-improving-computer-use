"""Compare original label IDs against the labels recorded by the real loss."""

import json
from collections import Counter, defaultdict

from run_bbox_repair import OUTPUT, PUBLIC, rows, train


def summary(path, dataset):
    data = json.loads(dataset.read_bytes())["images"]
    counts = Counter()
    groups = defaultdict(Counter)
    seen = set()
    for r in rows(path):
        i = r["index"]
        if i in seen:
            raise ValueError("duplicate screen in epoch")
        seen.add(i)
        labels = data[i]["boxes"]
        outcomes = r["label_outcomes"]
        if outcomes is None and r["loss"] is None:
            outcomes = ["skipped"] * len(labels)
        if len(outcomes) != len(labels):
            raise ValueError("original label denominator differs")
        counts.update(
            screens=1,
            labels=len(labels),
            positives=r["positives"],
            background=r["background"],
            background_screens=int(r["background"] > 0),
            skipped=int(r["loss"] is None),
            zero_positive=int(r["positives"] == 0),
        )
        unique = outcomes.count("loss")
        if not unique <= r["positives"] or bool(unique) != bool(r["positives"]):
            raise ValueError("label contributions disagree with foreground count")
        counts.update(unique=unique)
        for label, outcome in zip(labels, outcomes):
            a, b, c, d = label["bbox"]
            area = (c - a) * (d - b) / 1e6
            for group in (
                "role/" + label["role"],
                "area/"
                + ("small" if area < 0.001 else "medium" if area < 0.01 else "large"),
            ):
                groups[group].update(total=1, contributed=int(outcome == "loss"))
                groups[group][outcome] += 1
    if len(seen) != len(data):
        raise ValueError("missing epoch screens")
    return dict(counts=counts, groups=groups)


def measure():
    before = json.loads((OUTPUT / "baseline-labels.json").read_bytes())
    return dict(
        before=before,
        unaugmented=summary(
            OUTPUT / "anchor-paired-supervision/training.jsonl", OUTPUT / "C.json"
        ),
        after=summary(OUTPUT / "anchor-C-17-epoch1/training.jsonl", OUTPUT / "C.json"),
    )


if __name__ == "__main__":
    train(
        "anchor-paired-supervision",
        OUTPUT / "C.json",
        "anchor",
        87,
        0.0003,
        2000,
        10000,
        extra=["--no-augmentation"],
    )
    (PUBLIC / "supervision.json").write_text(
        json.dumps(measure(), sort_keys=True, indent=2) + "\n"
    )
