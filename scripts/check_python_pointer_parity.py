#!/usr/bin/env python3
"""Check that the bundled Python runtime applies pointer.safetensors as the Rust runtime (sicu) does.

For a few questions (text only and one with an image) this runs `sicu parity_check --question` and
`d3_runtime.D3.system_one` on the same package (artifacts/v1 by default) and fails unless both pick the
same option and every option probability agrees within 1e-3. It also runs Python with the pointer turned
off and fails unless the pointer moves some probability by more than 1e-3, so a runtime that skipped the
file would not pass.

The Python side needs torch and transformers 5.17 (Python >= 3.10). Without them the script re-runs itself
under `uv run` with those packages. Without the weights (model.safetensors is not in git) it says so and
exits 0.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-3
UV_PACKAGES = [
    "torch>=2.8",
    "transformers==5.17.0",
    "accelerate>=1.10",
    "safetensors>=0.6",
    "huggingface_hub>=1.0",
    "pillow>=10",
    "torchvision",
    "numpy",
]

SAMPLES = [
    {
        "name": "login form",
        "state": "Browser window showing a login dialog with Email, Password, and Sign In button.",
        "instructions": "Which UI element should be clicked to submit the login form?",
        "options": [
            ["email", "Email text field [100, 200, 400, 240]"],
            ["password", "Password text field [100, 260, 400, 300]"],
            ["sign_in", "Sign In button [150, 330, 350, 380]"],
            ["cancel", "Cancel link [400, 330, 480, 380]"],
        ],
    },
    {
        "name": "file menu",
        "state": "A text editor. The menu bar shows File, Edit, View and Help. A document named report.txt is open.",
        "instructions": "Save the document under a new name.",
        "options": [
            ["opt_0", "File > Save As... menu item [20, 64, 180, 88]"],
            ["opt_1", "Edit > Undo menu item [200, 64, 360, 88]"],
            ["opt_2", "View > Zoom In menu item [380, 64, 540, 88]"],
            ["opt_3", "Help > About menu item [560, 64, 720, 88]"],
            ["opt_4", "Close window button [1240, 8, 1272, 32]"],
            ["opt_5", "Document text area [0, 100, 1280, 720]"],
        ],
    },
    {
        "name": "settings toggle, empty description",
        "state": "",
        "instructions": "Turn on dark mode.",
        "options": [
            ["Dark mode switch", ""],
            ["Notifications switch", ""],
            ["Back arrow", ""],
        ],
    },
    {
        "name": "image: red and blue buttons",
        "state": "A dialog with two buttons; the screenshot is attached.",
        "instructions": "Click the red button.",
        "options": [
            ["left", "Red button [32, 96, 112, 160]"],
            ["right", "Blue button [144, 96, 224, 160]"],
        ],
        "image": True,
    },
]


def has_python_runtime():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return sys.version_info >= (3, 10)


def rerun_under_uv():
    uv = shutil.which("uv")
    if uv is None or os.environ.get("SICU_PARITY_UV"):
        print("check_python_pointer_parity: FAILED: torch and transformers 5.17 are needed (install uv to fetch them)")
        return 1
    cmd = [uv, "run", "--quiet", "--no-project", "--python", "3.12"]
    for package in UV_PACKAGES:
        cmd += ["--with", package]
    cmd += ["python", str(Path(__file__).resolve()), *sys.argv[1:]]
    env = dict(os.environ, SICU_PARITY_UV="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.call(cmd, env=env)


def sicu_binary():
    binary = ROOT / "target" / "release" / "sicu"
    if not binary.is_file():
        subprocess.check_call(["cargo", "build", "--release", "-p", "sicu-cli"], cwd=ROOT)
    return binary


def draw_image(path):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (256, 256), (236, 236, 240))
    draw = ImageDraw.Draw(image)
    draw.rectangle([32, 96, 112, 160], fill=(220, 40, 40))
    draw.rectangle([144, 96, 224, 160], fill=(40, 80, 220))
    image.save(path)


def rust_answer(binary, model_dir, sample, workdir, image):
    question = workdir / "question.json"
    question.write_text(
        json.dumps({k: sample[k] for k in ("state", "instructions", "options")}), encoding="utf-8"
    )
    cmd = [str(binary), "parity_check", "--model-dir", str(model_dir), "--device", "cpu", "--question", str(question)]
    if image:
        cmd += ["--image", str(image)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"sicu parity_check failed: {out.stderr[-2000:]}")
    text = out.stdout
    return json.loads(text[text.index("{") :])


def python_question(sample):
    return {
        "type": "choice",
        "instructions": sample["instructions"] or None,
        "criteria": {key: (desc or None) for key, desc in sample["options"]},
    }


def python_probabilities(model, sample, image):
    answer = model.system_one(
        state=sample["state"],
        questions={"q": python_question(sample)},
        images=[str(image)] if image else None,
    )["answers"]["q"]
    if "probabilities" not in answer:
        raise RuntimeError(f"python runtime returned no probabilities: {answer}")
    return [answer["probabilities"][key] for key, _ in sample["options"]]


def main(argv):
    model_dir = Path(argv[0]).resolve() if argv else ROOT / "artifacts" / "v1"
    missing = [n for n in ("model.safetensors", "pointer.safetensors", "readout.safetensors", "tokenizer.json")
               if not (model_dir / n).is_file()]
    if missing:
        print(f"check_python_pointer_parity: skipped, {model_dir} has no {', '.join(missing)} (weights are not in git)")
        return 0
    if not has_python_runtime():
        return rerun_under_uv()

    # Importing from the package must not leave __pycache__ in it: it would be published with it.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(model_dir))
    import torch
    from d3_runtime import D3

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    binary = sicu_binary()
    model = D3.from_pretrained(str(model_dir), device="cpu")
    if model.pointer is None:
        print("check_python_pointer_parity: FAILED: d3_runtime did not load pointer.safetensors")
        return 1
    pointer = model.pointer

    failures, largest_shift = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        image = workdir / "buttons.png"
        draw_image(image)
        for sample in SAMPLES:
            picture = image if sample.get("image") else None
            rust = rust_answer(binary, model_dir, sample, workdir, picture)
            model.pointer = pointer
            ours = python_probabilities(model, sample, picture)
            model.pointer = None
            base = python_probabilities(model, sample, picture)
            model.pointer = pointer
            theirs = rust["probabilities"]
            gap = max(abs(a - b) for a, b in zip(ours, theirs))
            shift = max(abs(a - b) for a, b in zip(ours, base))
            largest_shift = max(largest_shift, shift)
            best = max(range(len(ours)), key=ours.__getitem__)
            same = best == rust["best_index"] and len(ours) == len(theirs)
            status = "ok" if same and gap <= TOLERANCE else "MISMATCH"
            print(
                f"{status:8} {sample['name']}: python picks {sample['options'][best][0]}, "
                f"rust picks {rust['best_key']}, max |dp| {gap:.2e}, pointer shift {shift:.2e}"
            )
            if status != "ok":
                failures.append(sample["name"])

    if largest_shift <= TOLERANCE:
        failures.append(f"the pointer moved no probability by more than {TOLERANCE} (largest {largest_shift:.2e})")
    if failures:
        print(f"check_python_pointer_parity: FAILED: {'; '.join(failures)}")
        return 1
    print(f"check_python_pointer_parity: {len(SAMPLES)} samples, same choice and |dp| <= {TOLERANCE} as sicu")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
