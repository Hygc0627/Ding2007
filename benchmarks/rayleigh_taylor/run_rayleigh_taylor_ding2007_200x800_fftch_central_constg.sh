#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"
options_file="${repo_root}/benchmarks/rayleigh_taylor/rayleigh_taylor_ding2007_200x800_fftch_central_constg.opts"
metadata_file="${repo_root}/benchmarks/rayleigh_taylor/rayleigh_taylor_ding2007_200x800_fftch_central_constg_metadata.json"
output_dir="${repo_root}/artifacts/benchmarks/rayleigh_taylor/ding2007_At0p5_Re3000_N200x800_Cn0p0015_dt0p00035_T2p5_fftch_central_constg"
log_file="${output_dir}/run.log"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

mkdir -p "${output_dir}"
cp "${options_file}" "${output_dir}/options.opts"
cp "${metadata_file}" "${output_dir}/metadata.json"

"${binary}" -options_file "${options_file}" 2>&1 | tee "${log_file}"

echo "wrote ${output_dir}"
