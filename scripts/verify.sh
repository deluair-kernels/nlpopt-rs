#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/|__pycache__/)'; then
  echo "Runner or build artifacts tracked" >&2
  exit 1
fi
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --workspace
# Standalone rustdoc needs native objects even when release emits LTO bitcode.
cargo build --locked -p nlpopt-core
rustdoc --edition 2021 --test README.md --extern nlpopt_core=target/debug/libnlpopt_core.rlib
clang -O3 -ffp-contract=off benchmarks/reference.c -lm -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
if [[ -n "${NLP_PYTHON:-}" ]]; then
  uv run --no-project --python "$NLP_PYTHON" python benchmarks/check.py
else
  uv run --no-project --python 3.12 --with 'scipy>=1.14' --with numpy python benchmarks/check.py
fi
