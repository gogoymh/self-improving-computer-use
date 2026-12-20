"""Regression expectations transcribed from the WCD-90 audit and mission record."""

import ast
import gzip
import json
import subprocess
import sys
import unittest

from replay_bbox_baseline import iou, rect
from run_bbox_repair import OUTPUT, PROJECT, PUBLIC, REPORT, rows


class FrozenReplay(unittest.TestCase):
    def test_independent_click_units(self):
        output = subprocess.check_output(
            [sys.executable, PROJECT / "scripts/replay_bbox_baseline.py"], text=True
        )
        measured = {line[0]: ast.literal_eval(line[2:]) for line in output.splitlines()}
        self.assertEqual(measured["B"]["iou50_at_48"], 92)
        self.assertEqual(
            measured["C"],
            dict(
                screens=300,
                iou50_at_48=98,
                float_center_hit_screens=206,
                rounded_pixel_hit_screens=207,
            ),
        )

    def test_training_labels_contribute_once(self):
        result = json.loads((OUTPUT / "baseline-labels.json").read_bytes())
        self.assertEqual(
            [
                result["training"][k]
                for k in ("screens", "labels", "unique_matches", "no_match")
            ],
            [2000, 17876, 14971, 47],
        )
        self.assertEqual(
            result["epoch"],
            dict(positives=32277, background=432, background_screens=33),
        )

    def test_stage_losses_from_archived_predictions(self):
        expected = [131, 159, 158, 141, 98]
        counts = [0] * 5
        below = 0
        truth = {r["id"]: r["bbox"] for r in rows(REPORT / "dev-truth.jsonl")}
        with gzip.open(OUTPUT / "C-87-stages.jsonl.gz", "rt") as f:
            for record in map(json.loads, f):
                target = truth.pop(record["id"])
                anchors = record["trace"]
                valid = [r for r in anchors if r["valid"]]
                kept = [r for r in valid if r["suppressed_by"] is None]
                rounded = lambda rr: [[x / 1000 for x in r["rounded"]] for r in rr]
                stages = (
                    [rect(r["original"]) for r in anchors],
                    [rect(r["corrected"]) for r in anchors],
                    rounded(valid),
                    rounded(kept),
                    rounded(kept[:48]),
                )
                best = [
                    max((iou(target, b) for b in boxes), default=0) for boxes in stages
                ]
                below += best[0] < 0.25
                for idx, score in enumerate(best):
                    counts[idx] += score >= 0.5
        self.assertFalse(truth)
        self.assertEqual(below, 85)
        self.assertEqual(counts, expected)
        report = json.loads((PUBLIC / "postprocessing.json").read_bytes())["counts"][
            "all"
        ]
        self.assertEqual(
            [
                report[k]
                for k in (
                    "original",
                    "corrected",
                    "rounded",
                    "old_deduplicated",
                    "old_top48",
                )
            ],
            expected,
        )


if __name__ == "__main__":
    unittest.main()
