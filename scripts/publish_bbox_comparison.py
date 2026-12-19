"""Publish only measured cards and the release manifest against the prior receipt."""

import argparse
import json
import os
from pathlib import Path

from publish_wcd87 import ALLOWED, PACKAGES, head, tree, verify_receipt
from run_bbox_blind import sha


def publish(report):
    from huggingface_hub import CommitOperationAdd, HfApi
    from check_bbox_runs import verify_training
    from bbox_frozen import paired_endpoint

    verify_training(report)
    result = paired_endpoint(report)
    if result != json.loads((report / "primary-result.json").read_bytes()):
        raise ValueError("primary endpoint changed")
    old = json.loads(Path("reports/wcd87/hub.json").read_bytes())
    api = HfApi(token=os.environ["HF_TOKEN"])
    path = report / "hub.json"
    receipts = json.loads(path.read_bytes()) if path.exists() else {}
    for repo, directory in PACKAGES.items():
        if repo in receipts:
            verify_receipt(repo, receipts[repo])
            continue
        parent = old[repo]["revision"]
        if head(repo) != parent:
            raise ValueError(f"{repo} remote head differs from planned parent")
        files = tree(repo, parent)
        names = sorted(ALLOWED[repo])
        if not set(names) <= files.keys():
            raise ValueError("expected publication file is missing")
        digests = {name: sha(directory / name) for name in names}
        if digests["README.md"] == old[repo]["sha256"]["README.md"]:
            raise ValueError("card has no new measured result")
        commit = api.create_commit(
            repo_id=repo,
            revision="main",
            parent_commit=parent,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=directory / name) for name in names
            ],
            commit_message="[WCD-90] feat: publish measured independent detector comparison",
        )
        receipt = dict(parent=parent, revision=commit.oid, sha256=digests)
        receipts[repo] = receipt
        stage = report / "hub.next.json"
        stage.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n")
        stage.replace(path)
        verify_receipt(repo, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    publish(args.report)
