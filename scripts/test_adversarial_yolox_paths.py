"""Counterexamples from the adversarial review of #105, kept so they cannot come back.

Runs in temporary directories only. Training, scoring and deletion are intercepted, so no
real checkpoint, frozen record or GPU is touched.

    python3 -B scripts/test_adversarial_yolox_paths.py
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure_wcd100_yolox_relu2 as measure  # noqa: E402
import train_yolox_s as train  # noqa: E402


def write_checkpoint(path: Path, activation: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.safetensors").write_bytes(b"weights-" + activation.encode())
    kind = train.expected_model_kind(activation)
    state = {"model_kind": kind, "activation": activation, "exposures": 8,
             "weights": "w", "config": {"activation": activation, "device": "metal"}}
    (path / "state.json").write_text(json.dumps(state))


class TrainingPaths(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.output = self.tmp / "wcd95"
        self.frozen = self.output / "yolox-mosaic-batched"
        write_checkpoint(self.frozen / "8", "silu")
        self.frozen_bytes = {p: p.read_bytes() for p in self.frozen.rglob("*") if p.is_file()}
        patches = [
            mock.patch.object(train, "o", self.output),
            mock.patch.object(train.subprocess, "run", side_effect=AssertionError("trained")),
            mock.patch.object(train, "evaluate", side_effect=AssertionError("evaluated")),
            mock.patch.object(train, "seal", side_effect=self.sealed),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def sealed(self, path, body):
        self.assertFalse(train.within(path, self.frozen), f"wrote {path}")

    def assertFrozenUnchanged(self):
        now = {p: p.read_bytes() for p in self.frozen.rglob("*") if p.is_file()}
        self.assertEqual(now, self.frozen_bytes)

    def test_training_rejects_output_beneath_frozen_first_batch(self):
        for target in (self.frozen, self.frozen / "8", self.frozen / "8" / "nested",
                       self.frozen / "other"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "frozen"):
                    train.run(None, output_dir=target)
        # The same directory reached through a link.
        link = self.tmp / "link"
        link.symlink_to(self.frozen / "8", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            train.run(None, output_dir=link / "sub")
        self.assertFalse((self.frozen / "8" / "nested").exists())
        self.assertFalse((self.frozen / "8" / "sub").exists())
        self.assertFrozenUnchanged()

    def test_training_rejects_wrong_activation_in_existing_output(self):
        directory = self.tmp / "runs"
        write_checkpoint(directory / "8", "silu")
        with self.assertRaisesRegex(ValueError, "activation"):
            train.run(None, activation="squared-relu", output_dir=directory)
        # A checkpoint without activation metadata is not trusted either.
        bare = self.tmp / "bare"
        (bare / "8").mkdir(parents=True)
        (bare / "8" / "state.json").write_text(json.dumps({"model_kind": "yolox-s-v1"}))
        with self.assertRaisesRegex(ValueError, "activation"):
            train.run(None, activation="squared-relu", output_dir=bare)
        self.assertFrozenUnchanged()


class MeasurementPaths(unittest.TestCase):
    def test_measurement_preserves_existing_training_checkpoint(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        project = tmp / "project"
        data = project / "data/cache/wcd95"
        data.mkdir(parents=True)
        (data / "D.json").write_text("{}")
        (data / "yolox-s-42.safetensors").write_bytes(b"init")
        binary = project / "target/release/sicu"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"bin")
        training = train.default_output_dir("squared-relu").relative_to(train.o)
        existing = data / training / "8"
        write_checkpoint(existing, "squared-relu")
        frozen = data / "yolox-mosaic-batched/8"
        write_checkpoint(frozen, "silu")
        before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}

        outputs = []
        real_rmtree = shutil.rmtree
        scratch = tmp / "scratch"
        scratch.mkdir()

        def fake_run(cmd, **_):
            out = Path(cmd[cmd.index("--output") + 1])
            outputs.append(out)
            act = cmd[cmd.index("--yolox-activation") + 1] if "--yolox-activation" in cmd else "squared-relu"
            write_checkpoint(out, act)
            return mock.Mock(returncode=0)

        def guarded_rmtree(path, *a, **k):
            path = Path(path)
            self.assertTrue(train.within(path, scratch), f"deleted {path}")
            real_rmtree(path, *a, **k)

        summary = {
            "elapsed_ms_per_image": 1.0, "device_allocated_bytes": 1, "peak_rss_bytes": 1,
            "indices": [0], "mosaic_sources": [[0]], "positives": [1], "has_nan_or_inf": False,
            "mean_loss": 1.0, "last_exposure_loss": 1.0, "gradient_norm": 1.0,
        }
        report = tmp / "report.json"
        with mock.patch.object(measure, "PROJECT", project), \
                mock.patch.object(measure, "locate_wcd95_data", return_value=data), \
                mock.patch.object(measure.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(measure.subprocess, "check_output",
                                  return_value="Pages free: 9999999."), \
                mock.patch.object(measure.shutil, "rmtree", side_effect=guarded_rmtree), \
                mock.patch.object(measure.time, "sleep"), \
                mock.patch.object(measure.tempfile, "TemporaryDirectory",
                                  return_value=mock.MagicMock(__enter__=lambda s: str(scratch),
                                                              __exit__=lambda *a: False)), \
                mock.patch.object(measure, "inspect_run", return_value=dict(summary)), \
                mock.patch.object(sys, "argv", ["measure", "--report", str(report), "--trials", "1"]):
            measure.main()

        after = {p: p.read_bytes() for p in before}
        self.assertEqual(after, before, "an existing checkpoint or frozen record changed")
        self.assertTrue(report.is_file())
        self.assertTrue(outputs, "nothing was trained")
        for out in outputs:
            self.assertFalse(train.within(out, data / training), f"{out} is the training output")
            self.assertFalse(train.within(out, data / "yolox-mosaic-batched"), str(out))
        kept = sorted((project / measure.MEASURE_DIR).glob("*/*/8"))
        self.assertEqual([k.parent.name for k in kept], ["relu2", "silu"])
        for out in kept:
            self.assertTrue((out / "model.safetensors").is_file())
            self.assertFalse(train.within(out, data / training))

if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main(verbosity=2)
