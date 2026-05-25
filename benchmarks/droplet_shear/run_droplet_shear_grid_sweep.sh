#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

for n in 32 64 128; do
  tag="$(printf "N%03d" "${n}")"
  options_file="${repo_root}/benchmarks/droplet_shear/droplet_shear_grid_N${n}.opts"
  output_dir="${repo_root}/artifacts/benchmarks/droplet_shear/grid_sweep_cn0p7dx_pe1ocn_${tag}"
  mkdir -p "${output_dir}"
  cp "${options_file}" "${output_dir}/options.opts"
  echo "running ${tag}"
  "${binary}" -options_file "${options_file}" 2>&1 | tee "${output_dir}/run.log"
done
