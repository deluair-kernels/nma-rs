#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
    echo "Hosted workflows are prohibited" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/.*|__pycache__/.*)$'; then
    echo "Runner or build artifact tracked" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
python3 benchmarks/check.py
