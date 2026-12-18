"""Render the independently rescored measurement section shared by README and model cards."""

from pathlib import Path

from bbox_frozen import ROOT, checked_bytes, indexed, paired_endpoint, read_closed
from bbox_metrics import score


LABELS = {
    "initial": "Initialized detector",
    "tuned": "Current screen-bbox-v1",
    "tile": "Tile",
    "screen": "English Tesseract + edges",
    "selected_detector": "Experimental detector",
}
BEGIN = "<!-- wcd90-results-start -->"
END = "<!-- wcd90-results-end -->"


def render():
    lock, _, predictions = read_closed(ROOT)
    truth = indexed(checked_bytes(ROOT / "truth.jsonl", lock["truth_sha256"]))
    metrics = {arm: score(rows, truth) for arm, rows in predictions.items()}
    paired = paired_endpoint(ROOT)
    n = paired["screens"]
    rows = [
        "## Independent English-web detector comparison",
        "",
        "| Procedure with public BF16 2B | Click hits | Hittable candidate | Selection successes | Mean / p95 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, label in LABELS.items():
        m = metrics[arm]
        rows.append(
            f"| {label} | {m['hits']}/{n} ({100 * m['hit_rate']:.2f}%) | {m['available']}/{n} | "
            f"{m['selection_hits']}/{m['available']} | {m['mean_ms']:.1f} / {m['p95_ms']:.1f} |"
        )
    lo, hi = paired["ci95"]
    rows += [
        "",
        f"Experimental detector minus Tile: {100 * paired['difference']:+.2f} percentage points "
        f"(paired site-bootstrap 95% CI {100 * lo:+.2f} to {100 * hi:+.2f}).",
        f"{n} screens, {paired['gained']} gained, {paired['lost']} lost. Both hit {paired['both_hit']}. "
        f"Both missed {paired['both_miss']}. The test contains {paired['clusters']} frozen clusters.",
        "",
        "The experiment recommends the detector as a replacement candidate."
        if paired["recommend"]
        else "Replacement is deferred under the prespecified adoption rule.",
        "",
        "The public weights and default action policy retain their existing behavior. "
        "The comparison covers the sampled English web screens. The interval resamples sites and describes one selected training seed.",
    ]
    selected = metrics["selected_detector"]
    largest = max(("candidate_misses", "selection_errors"), key=lambda k: selected[k])
    label = {
        "candidate_misses": "screens with no hittable candidate",
        "selection_errors": "screens where selection missed an available target",
    }[largest]
    rows += ["", f"The largest loss for the selected procedure was {label} ({selected[largest]}/{n})."]
    return "\n".join(rows) + "\n"


def replace_block(path, block):
    text = path.read_text()
    if BEGIN in text:
        prefix, rest = text.split(BEGIN, 1)
        _, suffix = rest.split(END, 1)
    else:
        if path == ROOT / "README.md":
            head, tail = text.split("\n", 1)
            prefix = head + "\n\n"
            suffix = "\n" + tail.replace("The independent final comparison is pending. ", "")
        else:
            prefix = text.rstrip() + "\n\n"
            suffix = "\n"
    path.write_text(prefix + BEGIN + "\n" + block + END + suffix)


if __name__ == "__main__":
    block = render()
    (ROOT / "card-results.md").write_text(block)
    for path in (ROOT / "README.md", Path("README.md"), Path("artifacts/screen-bbox-v1/README.md")):
        replace_block(path, block)
