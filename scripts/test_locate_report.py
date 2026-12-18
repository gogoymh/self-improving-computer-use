import unittest

from build_locate_report import metrics, score


class Scoring(unittest.TestCase):
    def test_separates_empty_wrong_selection_and_held_hit(self):
        target = {"x1": 0.1, "y1": 0.2, "x2": 0.2, "y2": 0.3}
        right = {"source": "ocr_word", "point": [150, 250], "bbox": target, "probability": 0.01}
        wrong = {
            "source": "tile_edge",
            "point": [500, 500],
            "bbox": {"x1": 0.4, "x2": 0.6, "y1": 0.4, "y2": 0.6},
            "probability": 0.99,
        }
        rows = []
        for i, (options, selected) in enumerate(
            [
                ([wrong, right], 0),
                ([dict(wrong, source="fallback_grid")], 0),
                ([dict(right, probability=0.95)], 0),
            ]
        ):
            r = {
                "point": options[selected]["point"],
                "selected": selected,
                "latency_ms": 50,
                "generation_ms": 10,
                "proposals": len(options),
                "levels": [],
            }
            rows.append(
                score(
                    {"sample_id": str(i), "result": r, "candidates": options, "hold": "low_confidence"},
                    target,
                )
            )
        m = metrics(rows)
        self.assertEqual((m["covered"], m["hits"], m["held"]), (2, 1, 3))
        self.assertEqual(m["selection_pct"], 50)
        self.assertEqual(m["empty_ids"], ["1"])
        self.assertEqual(m["worst_wrong"]["sample_id"], "0")
        self.assertEqual(m["permitted_wrong"], 0)

    def test_holdout_cannot_choose_budget(self):
        from build_locate_report import select

        with self.assertRaises(ValueError):
            select({"split": "mobile"})

    def test_no_coverage_has_no_conditional_rate(self):
        target = {"x1": 0.1, "y1": 0.2, "x2": 0.2, "y2": 0.3}
        wrong = {
            "point": [900, 800],
            "bbox": {"x1": 0.8, "x2": 1, "y1": 0.7, "y2": 0.9},
            "probability": 1,
            "source": "omniparser",
        }
        row = {
            "sample_id": "m",
            "candidates": [wrong],
            "hold": None,
            "result": {
                "selected": 0,
                "proposals": 1,
                "latency_ms": 1,
                "generation_ms": 0.1,
                "point": wrong["point"],
            },
        }
        m = metrics([score(row, target)])
        self.assertIsNone(m["selection_pct"])
        self.assertEqual(m["permitted_wrong"], 1)


class FrozenRun(unittest.TestCase):
    def test_offline_replay_and_selection(self):
        import json

        from build_locate_report import ROOT, VAL, evaluate, select

        val = evaluate("val", VAL, ROOT)
        val["challenger"] = list(select(val))
        self.assertEqual(val["challenger"], ["icons", 48])
        self.assertEqual(val, json.loads((ROOT / "val.json").read_text()))
        mobile = evaluate("mobile", [(m, 48) for m in ("tile", "screen", "icons")], ROOT)
        mobile["challenger"] = val["challenger"]
        self.assertEqual(mobile, json.loads((ROOT / "mobile.json").read_text()))
        self.assertEqual(mobile["results"]["icons-48"]["hits"], 45)
        self.assertEqual(mobile["results"]["tile-48"]["covered"], 47)
