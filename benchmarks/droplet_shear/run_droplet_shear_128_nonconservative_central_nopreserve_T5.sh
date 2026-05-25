#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"
options_file="${repo_root}/benchmarks/droplet_shear/droplet_shear_128_nonconservative_central_nopreserve_T5.opts"
metadata_file="${repo_root}/benchmarks/droplet_shear/droplet_shear_128_nonconservative_central_nopreserve_T5_metadata.json"
output_dir="${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_nonconservative_central_nopreserve"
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
