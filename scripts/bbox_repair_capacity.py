"""Isolate channel count using the same 2K epoch, rate and exposure order."""

import json

from run_bbox_repair import OUTPUT, PLAN, PUBLIC, train


def controls():
    result = []
    for seed in PLAN["seeds"]:
        wide = OUTPUT / f"wide-C-{seed}-epoch1"
        state = json.loads((wide / "state.json").read_bytes())
        rate = state["config"]["learning_rate"]
        measurement, compact = train(
            f"compact-C-{seed}-epoch1",
            OUTPUT / "C.json",
            "compact",
            seed,
            rate,
            2000,
            10000,
        )
        candidate = json.loads((compact / "state.json").read_bytes())
        for k in (
            "augmentation",
            "dataset",
            "device",
            "effective_batch",
            "concurrent_images",
            "order_seed",
            "schedule_exposures",
            "warmup",
            "learning_rate",
            "image_fingerprint",
        ):
            if candidate["config"][k] != state["config"][k]:
                raise ValueError("capacity comparison conditions differ")
        result.append(
            dict(
                seed=seed,
                compact=measurement,
                wide=json.loads((wide / "development.json").read_bytes())["score"],
                compact_weights=candidate["weights"],
                wide_weights=state["weights"],
                updates=[candidate["updates"], state["updates"]],
            )
        )
    return result


if __name__ == "__main__":
    (PUBLIC / "capacity.json").write_text(
        json.dumps(controls(), sort_keys=True, indent=2) + "\n"
    )
