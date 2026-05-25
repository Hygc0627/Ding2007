#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"
options_file="${repo_root}/benchmarks/droplet_shear/droplet_shear_N64_fixed_moving_wall.opts"
output_dir="${repo_root}/artifacts/benchmarks/droplet_shear/fixed_moving_wall_N064"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

mkdir -p "${output_dir}"
cp "${options_file}" "${output_dir}/options.opts"
"${binary}" -options_file "${options_file}" 2>&1 | tee "${output_dir}/run.log"
