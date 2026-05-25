#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${repo_root}/build/ding2007_solver"
case_dir="${repo_root}/benchmarks/single_phase"

if [[ ! -x "${binary}" ]]; then
  echo "missing executable: ${binary}" >&2
  echo "run: cmake --build build --target ding2007_solver" >&2
  exit 1
fi

cases=(
  poiseuille_N32
  poiseuille_N64
  poiseuille_N128
  couette_N32
  couette_N64
  couette_N128
)

for case_name in "${cases[@]}"; do
  options_file="${case_dir}/${case_name}.opts"
  case "${case_name}" in
    poiseuille_N32) output_dir="${repo_root}/artifacts/benchmarks/single_phase/poiseuille_N032" ;;
    poiseuille_N64) output_dir="${repo_root}/artifacts/benchmarks/single_phase/poiseuille_N064" ;;
    poiseuille_N128) output_dir="${repo_root}/artifacts/benchmarks/single_phase/poiseuille_N128" ;;
    couette_N32) output_dir="${repo_root}/artifacts/benchmarks/single_phase/couette_N032" ;;
    couette_N64) output_dir="${repo_root}/artifacts/benchmarks/single_phase/couette_N064" ;;
    couette_N128) output_dir="${repo_root}/artifacts/benchmarks/single_phase/couette_N128" ;;
  esac
  mkdir -p "${output_dir}"
  cp "${options_file}" "${output_dir}/options.opts"
  echo "running ${case_name}"
  "${binary}" -options_file "${options_file}" 2>&1 | tee "${output_dir}/run.log"
done
