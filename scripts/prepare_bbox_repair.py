"""Materialize new manifests; source rasters and WCD-90 manifests stay read-only."""

import json

from bbox_repair_paths import OUTPUT, seal
from wcd90_paths import PROJECT, STORAGE, recorded_path


def prepare():
    root = recorded_path(STORAGE) / "training"
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    reviews = json.loads(
        (PROJECT / "reports/wcd95/background-review.json").read_bytes()
    )
    identities = list(
        map(json.loads, (root / "identities.jsonl").read_bytes().splitlines())
    )
    inputs = list(
        map(
            json.loads,
            (root.parent / "development-inputs.jsonl").read_text().splitlines(),
        )
    )
    seal(
        output / "dev-inputs.jsonl",
        (
            "".join(
                json.dumps(
                    {
                        "id": r["id"],
                        "image": str(
                            (
                                root.parent / "evaluation-pool" / (r["id"] + ".png")
                            ).resolve()
                        ),
                    }
                )
                + "\n"
                for r in inputs
            )
        ).encode(),
    )
    pilot = json.loads((root / "C.json").read_bytes())
    pilot["images"] = pilot["images"][:8]
    for row in pilot["images"]:
        row["image"] = str((root / row["image"]).resolve())
    seal(output / "pilot-data.json", json.dumps(pilot).encode())
    for cohort in ("C", "D"):
        data = json.loads((root / f"{cohort}.json").read_bytes())
        for row in data["images"]:
            row["image"] = str(root / row["image"])
        for item in reviews:
            i = item["index"]
            assert identities[i]["id"] == item["id"]
            review = data["images"][i]["review"]
            if item["decision"] == "background":
                review["background"].append(
                    {k: item[k] for k in ("bbox", "reason", "source")}
                )
            else:
                review["ignore"].append(item["bbox"])
        seal(
            output / f"{cohort}.json",
            (json.dumps(data, separators=(",", ":")) + "\n").encode(),
        )


if __name__ == "__main__":
    prepare()
