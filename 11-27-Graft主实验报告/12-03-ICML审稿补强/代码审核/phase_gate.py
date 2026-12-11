"""Explicit approvals and immutable inputs for the two GPU experiment tracks."""

import hashlib
import hmac
import json
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def signed(path, expected):
    payload = Path(path).read_bytes()
    if not expected or not hmac.compare_digest(sha(payload), expected):
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")
    return json.loads(payload)


def require_approval(path, expected, phase, artifacts):
    approval = signed(path, expected)
    if approval.get("decision") != "approved" or approval.get("phase") != phase:
        raise ValueError(f"Missing approval for {phase}")
    for key, path in artifacts.items():
        if sha(Path(path).read_bytes()) != approval.get("inputs", {}).get(key):
            raise ValueError(f"Approval does not cover {key}")
    return approval


def read_selection(root, split, *, policy=None, policy_sha=None, approval=None, approval_sha=None):
    root = Path(root)
    manifest_raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if split not in ("train", "val", "blind"):
        raise ValueError("Unexpected panel split")
    if split == "blind":
        if not all((policy, policy_sha, approval, approval_sha)):
            raise ValueError("Blind evaluation requires separate signed policy and release approval")
        require_approval(approval, approval_sha, "track3-release-blind",
                         {"policy": policy, "panel": root / "manifest.json"})
        lock = signed(policy, policy_sha)
        if lock.get("panel_sha256") != sha(manifest_raw):
            raise ValueError("Policy was locked against a different panel")
    group = "sealed" if split == "blind" else "adaptation"
    return signed(root / group / f"{split}.json", manifest["splits"][split])
