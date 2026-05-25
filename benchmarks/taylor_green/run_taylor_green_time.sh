#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/benchmarks/benchmark_taylor_green"
output="${repo_root}/artifacts/benchmarks/taylor_green/taylor_green_time.csv"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target benchmark_taylor_green" >&2
  exit 1
fi

mkdir -p "$(dirname "${output}")"
rm -f "${output}"

common=(
  -N 128
  -T 0.008
  -Re 100
  -output "${output}"
)

"${binary}" "${common[@]}" -dt 0.004 -append false
"${binary}" "${common[@]}" -dt 0.002 -append true
"${binary}" "${common[@]}" -dt 0.001 -append true

echo "wrote ${output}"
