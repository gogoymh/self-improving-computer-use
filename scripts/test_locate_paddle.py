"""Run in the isolated OCR environment with SICU_OCR_DIR set."""

import json
import os
import unittest
from pathlib import Path

if "SICU_OCR_DIR" in os.environ:
    import cv2
    import numpy as np
    import yaml
    from locate_paddle import normalized_box, recognize


@unittest.skipUnless(
    "SICU_OCR_DIR" in os.environ, "needs isolated PP-OCRv6 environment"
)
class PaddleTest(unittest.TestCase):
    def test_pinned_card_metadata(self):
        root = Path(os.environ["SICU_OCR_DIR"])
        pins = json.loads(Path(__file__).with_name("locate_paddle.json").read_text())
        for kind in ("det", "rec"):
            card = (root / f"{kind}-README.md").read_text()
            metadata = yaml.safe_load(card.split("---", 2)[1])
            self.assertEqual(metadata["license"], "apache-2.0")
            self.assertEqual(pins[kind]["license"], metadata["license"])
            self.assertEqual(pins[kind]["language"], metadata["language"])

    def test_polygon_inverse_resize_and_clip(self):
        # 1600x900 screenshot, independently rounded to 768x448.
        polygon = np.array([[96, 112], [576, 84], [600, 336], [120, 352]])
        self.assertEqual(
            normalized_box(polygon, 768, 448),
            {"x1": 0.125, "y1": 0.1875, "x2": 0.78125, "y2": 11 / 14},
        )
        self.assertEqual(
            normalized_box(np.array([[-1, 0], [777, 450]]), 768, 448),
            {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
        )

    def test_real_models_on_offset_text(self):
        image = np.full((980, 2000, 3), 255, np.uint8)
        cv2.putText(
            image,
            "SAVE",
            (1350, 740),
            cv2.FONT_HERSHEY_SIMPLEX,
            3,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        labels = recognize(image, Path(os.environ["SICU_OCR_DIR"]))
        (label,) = [w for w in labels if w["text"].upper() == "SAVE"]
        self.assertGreater(label["score"], 0.8)
        # Ink spans x=1350..1584, y=674..743 px. Allow detector padding.
        box = label["bbox"]
        for key, expected in zip(("x1", "y1", "x2", "y2"), (675, 688, 792, 758)):
            self.assertAlmostEqual(box[key] * 1000, expected, delta=28)


if __name__ == "__main__":
    unittest.main()
