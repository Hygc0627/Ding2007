#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/benchmarks/benchmark_taylor_green"
output="${repo_root}/artifacts/benchmarks/taylor_green/taylor_green_space.csv"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target benchmark_taylor_green" >&2
  exit 1
fi

mkdir -p "$(dirname "${output}")"
rm -f "${output}"

common=(
  -dt 0.001
  -T 0.004
  -Re 100
  -output "${output}"
)

"${binary}" "${common[@]}" -N 32 -append false
"${binary}" "${common[@]}" -N 64 -append true
"${binary}" "${common[@]}" -N 128 -append true

echo "wrote ${output}"
