#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/benchmarks/benchmark_taylor_green"
output="${repo_root}/artifacts/benchmarks/taylor_green/taylor_green_time_self.csv"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target benchmark_taylor_green" >&2
  exit 1
fi

mkdir -p "$(dirname "${output}")"
rm -f "${output}"

"${binary}" \
  -mode self_convergence \
  -N 128 \
  -dt 0.004 \
  -levels 4 \
  -T 0.008 \
  -Re 100 \
  -output "${output}" \
  -append false

echo "wrote ${output}"
