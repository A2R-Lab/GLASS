#!/usr/bin/env bash
# Run from the repo root, with the pinned gpu-proof on PATH.
set -euo pipefail
policy=$(mktemp --suffix=.json)
trap 'rm -f "$policy"' EXIT
python3 .github/scripts/receipt_policy.py "${1:?pass the PR base commit}" desktop \
    test/gpu-proof.json test/gpu-proof-policy.json > "$policy"
gpu-proof verify --receipt test/gpu-proof.json --require-gpu \
    --expected-skips test/expected_skips.txt --policy "$policy"
