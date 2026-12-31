#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
    echo "Hosted workflows are prohibited" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
    echo "Runner or build artifact tracked" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked
case "$(uname -m)" in
    arm64|aarch64) arch=-mcpu=native ;;
    *) arch=-march=native ;;
esac
clang -O3 "$arch" -pthread -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
if [[ -z "${PYTHON:-}" && -x /tmp/sota-venv/bin/python ]]; then
    PYTHON=/tmp/sota-venv/bin/python
fi
"${PYTHON:-python3}" benchmarks/check.py "$arch"
git diff --check
