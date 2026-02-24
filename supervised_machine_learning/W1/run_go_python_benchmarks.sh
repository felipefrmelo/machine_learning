#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DATASET_SIZE="${DATASET_SIZE:-10000}"
BENCH_ITERATIONS="${BENCH_ITERATIONS:-300}"
REPEATS="${REPEATS:-5}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUSTC_BIN="${RUSTC_BIN:-rustc}"
RUST_OUTPUT_BIN="${RUST_OUTPUT_BIN:-/tmp/benchmark_gradient_descent_rust}"

echo "Go benchmark (computeConst)"
echo "dataset_size=${DATASET_SIZE} iterations=${BENCH_ITERATIONS} repeats=${REPEATS}"
echo
GD_BENCH_SIZE="${DATASET_SIZE}" go test \
  -run '^$' \
  -bench '^BenchmarkComputeConst$' \
  -benchmem \
  -benchtime "${BENCH_ITERATIONS}x" \
  -count "${REPEATS}"

echo
"${PYTHON_BIN}" benchmark_gradient_descent.py \
  --size "${DATASET_SIZE}" \
  --iterations "${BENCH_ITERATIONS}" \
  --repeats "${REPEATS}"

echo
if command -v "${RUSTC_BIN}" >/dev/null 2>&1; then
  "${RUSTC_BIN}" benchmark_gradient_descent.rs \
    -C opt-level=3 \
    -C target-cpu=native \
    -o "${RUST_OUTPUT_BIN}"
  "${RUST_OUTPUT_BIN}" \
    --size "${DATASET_SIZE}" \
    --iterations "${BENCH_ITERATIONS}" \
    --repeats "${REPEATS}"
else
  echo "Rust benchmark skipped: rustc not found."
fi
