import json
import unittest

from build_locate_ocr import ROOT, budget, compare, validate
from build_locate_report import read_rows


class OcrComparison(unittest.TestCase):
    def test_frozen_val_budget(self):
        self.assertEqual(budget(), 48)

    def test_replay(self):
        work = ROOT / "ocr"
        for split in ("val", "mobile"):
            report = compare(split, work)
            self.assertEqual(report, json.loads((work / f"{split}.json").read_text()))
            self.assertEqual(
                report["results"]["tesseract"]["hits"], 32 if split == "val" else 44
            )

    def test_english_control_reproduces_wcd81(self):
        for split in ("val", "mobile"):
            before = read_rows(ROOT / f"{split}-screen-48.jsonl")
            rerun = read_rows(ROOT / f"ocr/{split}-tesseract-48.jsonl")
            self.assertEqual(len(before), len(rerun))
            for old, new in zip(before, rerun):
                self.assertEqual(old["sample_id"], new["sample_id"])
                self.assertEqual(old["hold"], new["hold"])
                self.assertEqual(old["result"]["point"], new["result"]["point"])
                self.assertEqual(old["candidates"], new["candidates"])

    def test_original_screen_coordinates_and_granularity(self):
        # ScreenSpot-v2 desktop 22. The same search field spans three TSV words.
        root = ROOT / "ocr"
        paddle = read_rows(root / "val-paddle-48.jsonl")[0]
        baseline = read_rows(root / "val-tesseract-48.jsonl")[0]
        words = [w["text"] for w in baseline["ocr"]["labels"]]
        self.assertEqual(words[-3:], ["Search", "This", "PC"])
        (line,) = [
            w for w in paddle["ocr"]["labels"] if w["text"].strip() == "Search This PC"
        ]
        first = paddle["candidates"][0]
        self.assertEqual(first["bbox"], line["bbox"])
        self.assertEqual(first["point"], [705, 48])
        self.assertEqual(baseline["candidates"][0]["point"], [696, 48])

    def test_reject_other_gate_or_engine(self):
        row = read_rows(ROOT / "ocr/val-paddle-48.jsonl")[0]
        with self.assertRaises(ValueError):
            validate(row, "tesseract", 48)
        row["gate"]["min_top1"] = 0.5
        with self.assertRaises(ValueError):
            validate(row, "paddle", 48)
