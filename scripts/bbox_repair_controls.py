"""Paired capacity and batch controls with matched exposures or optimizer steps."""

import subprocess
from run_bbox_repair import CLI, OUTPUT, train, rows, digest, PUBLIC
import json


def controls():
    for arch, seeds in (("compact", (42,)), ("wide", (17, 42, 87))):
        for seed in seeds:
            init = OUTPUT / f"initial-{arch}-{seed}.safetensors"
            if not init.exists():
                subprocess.run(
                    [
                        CLI,
                        "screen_bbox",
                        "dense-init",
                        "--" + arch,
                        "--seed",
                        str(seed),
                        "--output",
                        init,
                    ],
                    check=True,
                )
    records = []
    for arch, batch, count in [
        ("compact", 8, 128),
        ("wide", 8, 128),
        ("wide", 1, 128),
        ("wide", 1, 16),
    ]:
        name = f"control-{arch}-b{batch}-n{count}"
        # Keep the rate constant in these controls. The overfit fixture has eight real
        # screenshots and no dropped labels; 128/8 and 16/1 each yield 16 updates.
        result, path = train(
            name,
            OUTPUT / "pilot-data.json",
            arch,
            42,
            0.0003,
            count,
            count,
            batch=batch,
            constant=True,
            extra=["--no-augmentation"],
        )
        log = rows(path / "training.jsonl")
        state = json.loads((path / "state.json").read_bytes())
        records.append(
            dict(
                name=name,
                capacity=arch,
                updates=state["updates"],
                exposures=count,
                effective_batch=batch,
                device=state["config"]["device"],
                first_loss=sum(r["loss"] for r in log[:8]) / 8,
                last_loss=sum(r["loss"] for r in log[-8:]) / 8,
                weights=state["weights"],
                prediction_sha256=digest(path / "development-boxes.jsonl"),
                score=result,
            )
        )
    (PUBLIC / "controls.json").write_text(
        json.dumps(records, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    controls()
