#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

cases=(
  "Ca0p35:droplet_shear_ca_sweep_T5_Ca0p35.opts:5000"
  "Ca0p45:droplet_shear_ca_sweep_T5_Ca0p45.opts:5000"
  "Ca0p55:droplet_shear_ca_sweep_T5_Ca0p55.opts:5000"
  "Ca0p65:droplet_shear_ca_sweep_T5_Ca0p65.opts:5000"
)

option_value() {
  local file="$1"
  local key="$2"
  awk -v key="${key}" '$1 == key {print $2; exit}' "${file}"
}

is_complete() {
  local diagnostics="$1"
  local expected_step="$2"
  [[ -f "${diagnostics}" ]] || return 1
  local last_step
  last_step="$(tail -n 1 "${diagnostics}" | cut -d, -f1)"
  [[ "${last_step}" == "${expected_step}" ]]
}

for entry in "${cases[@]}"; do
  IFS=: read -r label opts expected_step <<< "${entry}"
  options_file="${repo_root}/benchmarks/droplet_shear/${opts}"
  output_dir="${repo_root}/$(option_value "${options_file}" "-chns_output_dir")"
  diagnostics="${output_dir}/diagnostics.csv"
  log_file="${output_dir}/run.log"

  if [[ "${FORCE_RERUN:-0}" != "1" ]] && is_complete "${diagnostics}" "${expected_step}"; then
    echo "skipping ${label}: already completed step ${expected_step}"
    continue
  fi

  echo "running ${label}"
  mkdir -p "${output_dir}"
  cp "${options_file}" "${output_dir}/options.opts"
  "${binary}" -options_file "${options_file}" 2>&1 | tee "${log_file}"
done
