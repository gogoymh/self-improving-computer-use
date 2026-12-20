"""Re-read numbered native ScreenParse annotations for all new review decisions."""

import json
import math
from pathlib import Path
from wcd90_paths import PROJECT, STORAGE, recorded_path


def verify():
    import pyarrow.parquet as pq

    root = recorded_path(STORAGE)
    decisions = json.loads(
        (PROJECT / "reports/wcd95/background-review.json").read_bytes()
    )
    identities = list(
        map(json.loads, (root / "training/identities.jsonl").read_bytes().splitlines())
    )
    frozen = json.loads((root / "training/C.json").read_bytes())["images"]
    todo = {r["id"]: r for r in decisions}
    shards = {identities[r["index"]]["shard"] for r in decisions}
    for shard in sorted(shards):
        source = pq.ParquetFile(root / ("screenparse-" + Path(shard).name))
        for batch in source.iter_batches(
            columns=["id", "interactable", "labels", "bboxes", "width", "height"],
            batch_size=128,
        ):
            for native in batch.to_pylist():
                review = todo.pop(native["id"], None)
                if review is None:
                    continue
                index = review["index"]
                n = review["annotation"]
                identity = identities[index]
                if (
                    identity["id"] != native["id"]
                    or review["source"]
                    != f"{shard}:{native['id']}:{n}:{identity['source_sha256']}"
                ):
                    raise ValueError("background source identity differs")
                x, y, w, h = native["bboxes"][n]
                dims = (native["width"], native["height"]) * 2
                box = [1000 * v / size for v, size in zip((x, y, x + w, y + h), dims)]
                if not all(
                    math.isclose(v, a, abs_tol=1e-5)
                    for v, a in zip(box, review["bbox"])
                ):
                    raise ValueError("background geometry differs")
                if review["decision"] == "background":
                    if (
                        native["interactable"][n]
                        or native["labels"][n] not in ("Heading", "Text")
                        or not review["reason"].strip()
                    ):
                        raise ValueError("ambiguous native annotation")
                    conflicts = frozen[index]["review"]["ignore"] + [
                        r["bbox"] for r in frozen[index]["boxes"]
                    ]
                    for other in conflicts:
                        if min(box[2], other[2]) > max(box[0], other[0]) and min(
                            box[3], other[3]
                        ) > max(box[1], other[1]):
                            raise ValueError(
                                "background overlaps a positive or ignored region"
                            )
            if not todo:
                break
    if todo:
        raise ValueError("missing numbered native annotations")


if __name__ == "__main__":
    verify()
