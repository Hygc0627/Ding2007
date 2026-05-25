#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"
options_file="${repo_root}/benchmarks/laplace_pressure/static_droplet_N128.opts"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

option_value() {
  local key="$1"
  awk -v key="${key}" '$1 == key {print $2; exit}' "${options_file}"
}

output_dir="${repo_root}/$(option_value "-chns_output_dir")"
expected_step="${STEPS:-$(option_value "-chns_steps")}"
diagnostics="${output_dir}/diagnostics.csv"

if [[ "${FORCE_RERUN:-0}" != "1" && -f "${diagnostics}" ]]; then
  last_step="$(tail -n 1 "${diagnostics}" | cut -d, -f1)"
  if [[ "${last_step}" == "${expected_step}" ]]; then
    echo "skipping static droplet: already completed step ${expected_step}"
    exit 0
  fi
fi

mkdir -p "${output_dir}"
cp "${options_file}" "${output_dir}/options.opts"

extra_args=()
if [[ -n "${STEPS:-}" ]]; then
  extra_args+=("-chns_steps" "${STEPS}")
fi
if [[ -n "${OUTPUT_INTERVAL:-}" ]]; then
  extra_args+=("-chns_output_interval" "${OUTPUT_INTERVAL}")
fi

"${binary}" -options_file "${options_file}" "${extra_args[@]}" \
  2>&1 | tee "${output_dir}/run.log"
