"""Render the independently rescored measurement section shared by README and model cards."""

from pathlib import Path
import json

from bbox_frozen import ROOT, checked_bytes, indexed, paired_endpoint, read_closed
from bbox_metrics import score


LABELS = {
    "initial": "Initialized detector",
    "tuned": "Current screen-bbox-v1",
    "tile": "Tile",
    "screen": "English Tesseract + edges",
    "selected_detector": "Experimental detector",
}
PRD = Path("docs/prd/weight-space-programming-for-computer-use-decision-models.md")
BEGIN = "<!-- wcd90-results-start -->"
END = "<!-- wcd90-results-end -->"
RELEASE_MANIFEST = Path("artifacts/v1/MODEL_MANIFEST.json")


def manifest_measurement():
    """Identify the measured procedure and immutable inputs separately from release weights."""
    lock, _, predictions = read_closed(ROOT)
    truth = indexed(checked_bytes(ROOT / "truth.jsonl", lock["truth_sha256"]))
    return dict(
        paired=paired_endpoint(ROOT),
        click_hits={arm: score(rows, truth)["hits"] for arm, rows in predictions.items()},
        condition=lock["winner"][0],
        seed=lock["winner"][1],
        detector_sha256=lock["arms"]["selected_detector"]["sha256"],
        selector_fingerprint=lock["selector_fingerprint"],
        test_inputs_sha256=lock["inputs_sha256"],
        test_truth_sha256=lock["truth_sha256"],
    )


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
    if not lock["powered"]:
        power = lock["power"]
        rows += ["", f"The pre-inference power calculation called for {power['required_screens']:,} screens "
                 f"in {power['required_groups']:,} clusters. The frozen pool contained "
                 f"{n:,} screens in {paired['clusters']:,} clusters."]
    return "\n".join(rows) + "\n"


def prd_result():
    lock, _, predictions = read_closed(ROOT)
    truth = indexed(checked_bytes(ROOT / "truth.jsonl", lock["truth_sha256"]))
    paired = paired_endpoint(ROOT)
    n = paired["screens"]
    hits = [score(predictions[arm], truth)["hits"] for arm in ("selected_detector", "tile")]
    lower, upper = paired["ci95"]
    decision = "교체 후보로 추천한다." if paired["recommend"] else "교체 판단을 유보한다."
    return (
        f"독립 시험 {n:,}장에서 실험 검출기는 {hits[0]:,}건, Tile은 {hits[1]:,}건을 맞혔다. "
        f"적중률 차이는 {100 * paired['difference']:+.2f}%p였고, 짝지은 95% 신뢰구간은 "
        f"{100 * lower:+.2f}~{100 * upper:+.2f}%p였다. {decision}\n"
    )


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
        elif path == PRD:
            before, after = text.split("## 범위에서 제외할 것", 1)
            prefix = before.rstrip() + "\n\n"
            suffix = "\n\n## 범위에서 제외할 것" + after
        else:
            prefix = text.rstrip() + "\n\n"
            suffix = "\n"
    path.write_text(prefix + BEGIN + "\n" + block + END + suffix)


if __name__ == "__main__":
    block = render()
    (ROOT / "card-results.md").write_text(block)
    replace_block(ROOT / "README.md", block + "\n[Training, power, latency and failure details](measurement-details.md)\n")
    for path in (Path("README.md"), Path("artifacts/screen-bbox-v1/README.md")):
        replace_block(path, block)

    replace_block(PRD, prd_result())
    manifest = json.loads(RELEASE_MANIFEST.read_bytes())
    manifest.setdefault("experiments", {})["WCD-90"] = manifest_measurement()
    RELEASE_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
