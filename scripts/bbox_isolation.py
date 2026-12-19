"""Launch macOS blind inference with archive, annotations and network access denied."""

import json
import os
from pathlib import Path
import shutil
import subprocess


def stage_image(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def isolated_command(command, temporary, archive, selector, selector_files, detector, protected):
    sandbox = shutil.which("sandbox-exec")
    if not sandbox:
        raise RuntimeError("the frozen Metal inference procedure needs macOS sandbox-exec")
    quote = lambda p: json.dumps(str(Path(p).resolve()))
    repo = Path(__file__).resolve().parents[1]
    forbidden = {repo.resolve(), archive.resolve(), *(p.resolve() for p in protected)}
    executable = temporary / "bbox_evaluate"
    shutil.copy2(command[0], executable)
    package = temporary / "selector"
    package.mkdir()
    for name in selector_files:
        stage_image(selector / name, package / name)
    command = list(command)
    command[0] = str(executable)
    command[command.index("--model") + 1] = str(package)
    if detector is not None:
        checkpoint = temporary / "detector.safetensors"
        stage_image(detector, checkpoint)
        command[command.index("--detector") + 1] = str(checkpoint)
    profile = temporary / "inference.sb"
    rules = ["(version 1)", "(allow default)", "(deny network*)"]
    rules += ["(deny file-read* " + " ".join(f"(subpath {quote(p)})" for p in sorted(forbidden)) + ")"]
    rules.append(
        "(deny file-write* "
        + " ".join(f"(subpath {quote(p)})" for p in [temporary, *sorted(forbidden)])
        + ")"
    )
    profile.write_text("\n".join(rules) + "\n")
    prefix = [sandbox, "-f", str(profile)]
    probe = archive / "test-pool-private.jsonl"
    if not probe.is_file():
        raise ValueError("missing answer-isolation sentinel")
    probes = [probe, *(p / "truth.jsonl" for p in protected if (p / "truth.jsonl").is_file())]
    for probe in probes:
        test = subprocess.run(
            [*prefix, "/bin/cat", str(probe)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        if test.returncode == 0 or b"permitted" not in test.stderr:
            raise ValueError("inference process can read answers or isolation probe failed")
    return [*prefix, *command]
