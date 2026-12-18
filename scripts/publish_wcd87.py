#!/usr/bin/env python3
"""Publish WCD-87 cards with optimistic parent checks and verify immutable revisions."""
import json
from urllib.parse import quote

from check_hf_sync import fetch
from check_wcd87 import BBOX, ROOT, V1, digest, read

ENDPOINT = "https://huggingface.co"
PACKAGES = {
    "preconquer/computer-use-2b-v1": V1,
    "preconquer/screen-bbox-v1": BBOX,
}
V1_ID, BBOX_ID = PACKAGES
ALLOWED = {
    V1_ID: {"README.md", "MODEL_MANIFEST.json"},
    BBOX_ID: {"README.md"},
}
RECEIPTS = ROOT / "hub.json"


def tree(repo, revision):
    """Identity by Git blob and, for LFS content, by payload SHA-256."""
    url = f"{ENDPOINT}/api/models/{repo}/tree/{revision}?recursive=true"
    files = {}
    while url:
        body, headers = fetch(url)
        for entry in json.loads(body):
            if entry["type"] == "file":
                files[entry["path"]] = {
                    "git_blob": entry["oid"], "bytes": entry["size"],
                    **({"lfs_sha256": entry["lfs"]["oid"]} if entry.get("lfs") else {})
                }
        url = next((part.split("<", 1)[1].split(">", 1)[0]
                    for part in (headers.get("Link") or "").split(",")
                    if 'rel="next"' in part), None)
    return files


def head(repo):
    return json.loads(fetch(f"{ENDPOINT}/api/models/{repo}")[0])["sha"]


def verify_receipt(repo, receipt):
    previous = tree(repo, receipt["parent"])
    current = tree(repo, receipt["revision"])
    excluded = ALLOWED[repo]
    assert {k: v for k, v in current.items() if k not in excluded} == {
        k: v for k, v in previous.items() if k not in excluded
    }, repo
    assert current.keys() == previous.keys() | excluded, repo
    for name in excluded:
        path = PACKAGES[repo] / name
        body, _ = fetch(f"{ENDPOINT}/{repo}/resolve/{receipt['revision']}/{quote(name)}")
        assert body == path.read_bytes() and receipt["sha256"][name] == digest(path), name
    assert head(repo) == receipt["revision"], repo
    if repo == BBOX_ID:
        assert not any(name.endswith((".safetensors", ".bin", ".onnx", ".gguf")) for name in current)
    else:
        hashes = read(V1 / "MODEL_MANIFEST.json")["files_sha256"]
        for name in ("model.safetensors", "readout.safetensors"):
            assert current[name]["lfs_sha256"] == hashes[name]


def verify_hub():
    receipts = read(RECEIPTS)
    assert receipts.keys() == PACKAGES.keys()
    for repo, receipt in receipts.items():
        verify_receipt(repo, receipt)


def publish():
    import os
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(endpoint=ENDPOINT, token=os.environ["HF_TOKEN"])
    receipts = read(RECEIPTS) if RECEIPTS.exists() else {}
    # The detector repository may be absent. Creation uploads no model artifacts.
    try:
        api.model_info(BBOX_ID)
    except RepositoryNotFoundError:
        api.create_repo(BBOX_ID, repo_type="model", private=False, exist_ok=True)

    for repo, package in PACKAGES.items():
        if repo in receipts:
            verify_receipt(repo, receipts[repo])
            continue
        expected_names = sorted(ALLOWED[repo])
        parent = head(repo)
        if repo == V1_ID:
            assert parent == "e3579e723bf812f8b3d1643590f04f127e97b830", parent
        else:
            assert not any(name.endswith((".safetensors", ".bin", ".onnx", ".gguf"))
                           for name in tree(repo, parent))
        result = api.create_commit(
            repo_id=repo, repo_type="model", revision="main", parent_commit=parent,
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=package / name)
                        for name in expected_names],
            commit_message="[WCD-87] feat: document WebClick grounding results",
        )
        receipt = {"parent": parent, "revision": result.oid,
                   "sha256": {name: digest(package / name) for name in expected_names}}
        receipts[repo] = receipt
        RECEIPTS.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n")
        verify_receipt(repo, receipt)
        print(f"{repo}@{result.oid}")


if __name__ == "__main__":
    publish()
