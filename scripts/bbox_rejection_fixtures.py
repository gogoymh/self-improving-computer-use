"""Exercise evidence readers on sealed rows and deliberately damaged run files."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bbox_frozen import ARMS, paired_endpoint, read_closed
from check_bbox_runs import verify_segment


def write(path, obj, *, row=False):
    data = json.dumps(obj, sort_keys=True).encode() + (b"\n" if row else b"")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def reject(action):
    try:
        action()
    except (ValueError, FileNotFoundError):
        return
    raise ValueError("verification accepted deliberately altered evidence")


def score_fixture():
    from bbox_metrics import score

    truth = {
        key: dict(width=200, height=100, bbox_px=[98, 48, 100, 50], role="button")
        for key in ("a", "b", "c")
    }

    def row(point, source, act):
        chosen = dict(
            point=point, source=source, bbox=dict(x1=0.48, x2=0.52, y1=0.47, y2=0.53)
        )
        return dict(
            candidates=[chosen],
            prediction=dict(
                selected=0, point=point, forward_passes=2, generation_ms=1.0
            ),
            click_px=[round(point[0] / 5), round(point[1] / 10)],
            elapsed_ms=4.0,
            rss_bytes=4096,
            act=act,
            model_calls=2,
            ocr_calls=0,
            error=None,
        )

    rows = {
        "a": row([500, 500], "fallback_grid", False),
        "b": row([800, 500], "tile_edge", True),
        "c": dict(
            candidates=[],
            click_px=None,
            error="unreadable image",
            act=False,
            elapsed_ms=1.0,
            rss_bytes=4096,
            model_calls=0,
            ocr_calls=0,
        ),
    }
    observed = score(rows, truth)
    expected = {
        "n": 3,
        "hits": 1,
        "available": 1,
        "center@48": 0,
        "wrong_allowed": 1,
        "held": 1,
        "failed": 1,
        "forward_passes": 4,
        "p95_ms": 4.0,
    }
    if {key: observed[key] for key in expected} != expected:
        raise ValueError("boundary, fallback, held or failure scoring changed")


def unknown_site_fixture():
    from partition_bbox_screens import partition

    def row(i, bits, t):
        return dict(
            id=str(i),
            source_id=str(i),
            source_sha256=f"{i:064x}",
            rgb_sha256=f"{i + 4:064x}",
            aspect=1,
            dhash=bits,
            site=None,
            template=t,
        )

    pool = [
        row(1, "0" * 16, "a"),
        row(2, "f" * 16, "a"),
        row(3, "a" * 16, None),
        row(4, "5" * 16, None),
    ]
    dev, _, audit = partition(pool, [], dict(ids=[], raw=[], pixels={}, sites=[]))
    if audit["eligible_groups"] != 3 or len({r["cluster"] for r in dev}) != 3:
        raise ValueError("unknown-site template grouping changed")


def exercise():
    unknown_site_fixture()
    score_fixture()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        weights = root / "model.safetensors"
        weights.write_bytes(b"fixture weights")
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        key = "7" * 24
        inputs = write(
            root / "inputs.jsonl",
            dict(id=key, instruction_sha256="3" * 64, png_sha256="4" * 64),
            row=True,
        )
        truth = write(
            root / "truth.jsonl",
            dict(id=key, cluster="fixture", bbox_px=[99, 9, 101, 11]),
            row=True,
        )
        arms = {
            arm: (
                dict(source="bbox", checkpoint=str(weights), sha256=digest)
                if arm in ("initial", "tuned", "selected_detector")
                else dict(source=arm)
            )
            for arm in ARMS
        }
        lock = dict(
            binary=str(weights),
            binary_sha256=digest,
            selector_dir=str(root),
            selector_files={weights.name: digest},
            selector_fingerprint=digest,
            arms=arms,
            inputs_sha256=inputs,
            truth_sha256=truth,
            powered=True,
            candidate_limit=48,
            shortlist_limit=8,
        )
        write(root / "test-lock.json", lock)
        sealed = {}
        for arm in ARMS:
            point = [500, 500]
            pixel = [100, 10] if arm == "selected_detector" else [101, 12]
            row = dict(
                id=key,
                checkpoint=digest,
                detector=arms[arm].get("sha256"),
                act=False,
                elapsed_ms=1.0,
                rss_bytes=4096,
                model_calls=2,
                ocr_calls=int(arm == "screen"),
                candidates=[dict(point=point)],
                error=None,
                click_px=pixel,
                prediction=dict(point=point, selected=0, proposals=1, forward_passes=2),
            )
            sealed[arm] = write(root / (arm + ".jsonl"), row, row=True)
        write(root / "prediction-hashes.json", sealed)
        result = paired_endpoint(root)
        if (result["gained"], result["lost"], result["recommend"]) != (1, 0, True):
            raise ValueError("incorrect fixture endpoint")
        output = root / "selected_detector.jsonl"
        original = output.read_bytes()
        output.write_bytes(original.replace(b"100, 10", b"900, 10"))
        reject(lambda: read_closed(root))
        output.write_bytes(original)
        weights.write_bytes(b"altered")
        reject(lambda: read_closed(root))
        weights.write_bytes(b"fixture weights")
        # The resume verifier re-hashes both the state and the Adam moments.
        moments = root / "optimizer.safetensors"
        optimizer = write(moments, {"fixture_moment": 0.5})
        config = {"seed": 17}
        state_hash = write(
            root / "state.json",
            dict(
                config=config,
                weights=digest,
                optimizer=optimizer,
                exposures=1,
                updates=1,
            ),
        )
        log_hash = write(
            root / "training.jsonl",
            dict(index=0, exposure=1, elapsed_ms=2.0, loss_gradient_norm=[0.2, 0.1]),
            row=True,
        )
        receipt = dict(state_sha256=state_hash, log_sha256=log_hash)
        verify = lambda: verify_segment(root, receipt, config, 0, 0, 1)
        if verify() != (1, 1, [0]):
            raise ValueError("invalid resume fixture baseline")
        moments.write_bytes(b"damaged moments")
        reject(verify)
        write(moments, {"fixture_moment": 0.5})
        receipt["state_sha256"] = write(
            root / "state.json",
            dict(
                config=config,
                weights=digest,
                optimizer=optimizer,
                exposures=1,
                updates=2,
            ),
        )
        reject(verify)
