"""Emit a gpu-proof policy for this push or PR's tested merge tree."""
import argparse
import json
import re
import subprocess
from pathlib import Path


def different(left, right, paths):
    # --quiet returns 1 for a difference, but e.g. 128 for missing history.
    result = subprocess.run(["git", "diff", "--quiet", left, right, "--", *paths])
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 1


def policy_for(base, lane, receipt, policy):
    paths = ["CMakeLists.txt", "examples/CMakeLists.txt", ".github/workflows/ci.yml",
             "test/conftest.py", "test/run_gpu_proof.sh", "test/requirements.txt",
             "test/toolchains/all", f"test/toolchains/{lane}"]
    if different(base, "HEAD", paths):
        sha = receipt["repo"]["commit_sha"]
        if not re.fullmatch("[0-9a-f]{40}", sha):
            raise ValueError("invalid receipt commit")
        prior = subprocess.run(["git", "merge-base", "--is-ancestor", sha, base])
        if prior.returncode != 1:
            prior.check_returncode()
            raise ValueError(f"{lane}: toolchain change needs a run newer than the base")
        if different(sha, "HEAD", paths):
            raise ValueError(f"{lane}: receipt predates the toolchain change; rerun all shards")
        expected = {"vector", "dense", "factor", "tiers", "solvers", "robotics", "mathdx", "integration"}
        if {s["name"] for s in receipt.get("shards", [])} != expected:
            raise ValueError(f"{lane}: toolchain change requires all eight shards")
        return dict(policy, allow_carried=False, warn_on_age=False, max_age_days=30)
    return dict(policy, warn_on_age=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("lane", choices=("desktop", "sm72", "sm87"))
    parser.add_argument("receipt", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(policy_for(args.base, args.lane, json.loads(args.receipt.read_text()),
                                json.loads(args.policy.read_text()))))
