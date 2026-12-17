#!/usr/bin/env python3
"""Check that a layer-LoRA merged checkpoint loads in the bundled Python runtime and decides as sicu does.

`sicu tune --mode lora` merges the adapters into plain BF16 weights of model.safetensors. This script loads
that package with `d3_runtime.D3` (the Python runtime shipped in the package) and with `sicu parity_check`,
asks both the questions of check_python_pointer_parity.py, and fails unless they pick the same option and
every option probability agrees within 1e-3. With --base it also loads the base package in Python and fails
unless the merged weights move some probability by more than 1e-3, so a package whose merge did not reach
model.safetensors would not pass.

Usage: check_python_lora_parity.py MERGED_DIR [--base BASE_DIR]

The Python side needs torch and transformers 5.17 (Python >= 3.10); without them the script re-runs itself
under `uv run` with those packages.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_python_pointer_parity as parity  # noqa: E402


def rerun_under_uv():
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None or os.environ.get("SICU_PARITY_UV"):
        print("check_python_lora_parity: FAILED: torch and transformers 5.17 are needed (install uv to fetch them)")
        return 1
    cmd = [uv, "run", "--quiet", "--no-project", "--python", "3.12"]
    for package in parity.UV_PACKAGES:
        cmd += ["--with", package]
    cmd += ["python", str(Path(__file__).resolve()), *sys.argv[1:]]
    env = dict(os.environ, SICU_PARITY_UV="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.call(cmd, env=env)


def probabilities(model_dir, samples, image):
    sys.path.insert(0, str(model_dir))
    try:
        import d3_runtime

        model = d3_runtime.D3.from_pretrained(str(model_dir), device="cpu")
        return [parity.python_probabilities(model, s, image if s.get("image") else None) for s in samples]
    finally:
        sys.path.remove(str(model_dir))
        sys.modules.pop("d3_runtime", None)


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    merged = Path(argv[0]).resolve()
    base = Path(argv[argv.index("--base") + 1]).resolve() if "--base" in argv else None
    if not (merged / "model.safetensors").is_file():
        print(f"check_python_lora_parity: FAILED: {merged} has no model.safetensors")
        return 1
    if not parity.has_python_runtime():
        return rerun_under_uv()

    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    binary = parity.sicu_binary()
    failures, largest_shift = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        image = workdir / "buttons.png"
        parity.draw_image(image)
        ours = probabilities(merged, parity.SAMPLES, image)
        theirs_base = probabilities(base, parity.SAMPLES, image) if base else None
        for i, sample in enumerate(parity.SAMPLES):
            picture = image if sample.get("image") else None
            rust = parity.rust_answer(binary, merged, sample, workdir, picture)
            theirs = rust["probabilities"]
            gap = max(abs(a - b) for a, b in zip(ours[i], theirs))
            best = max(range(len(ours[i])), key=ours[i].__getitem__)
            same = best == rust["best_index"] and len(ours[i]) == len(theirs)
            if theirs_base:
                largest_shift = max(largest_shift, max(abs(a - b) for a, b in zip(ours[i], theirs_base[i])))
            status = "ok" if same and gap <= parity.TOLERANCE else "MISMATCH"
            print(f"{status:8} {sample['name']}: python {best} rust {rust['best_index']} max |dp| {gap:.2e}")
            if status != "ok":
                failures.append(sample["name"])
    if failures:
        print(f"check_python_lora_parity: FAILED on {', '.join(failures)}")
        return 1
    if base and largest_shift <= parity.TOLERANCE:
        print(f"check_python_lora_parity: FAILED: merged weights move no probability (max {largest_shift:.2e})")
        return 1
    shift = f", largest shift from base {largest_shift:.3f}" if base else ""
    print(f"check_python_lora_parity: ok, Python and Rust agree within {parity.TOLERANCE}{shift}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
