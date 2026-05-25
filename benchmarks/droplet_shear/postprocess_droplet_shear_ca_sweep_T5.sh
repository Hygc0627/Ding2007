#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="/home/user/miniconda3/bin/python"
output_dir="${repo_root}/artifacts/benchmarks/droplet_shear/ca_sweep_T5_postprocess"

run_dirs=(
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p35_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected"
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected"
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p55_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected"
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p65_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected"
)

MPLCONFIGDIR="${repo_root}/artifacts/matplotlib_cache" \
  "${python_bin}" \
  "${repo_root}/benchmarks/droplet_shear/postprocess_droplet_shear.py" \
  --smooth-points 0 \
  --output-dir "${output_dir}" \
  --run-dirs "${run_dirs[@]}"

for run_dir in "${run_dirs[@]}"; do
  if [[ ! -d "${run_dir}" ]]; then
    echo "missing run directory: ${run_dir}" >&2
    exit 1
  fi
  MPLCONFIGDIR="${repo_root}/artifacts/matplotlib_cache" \
    "${python_bin}" \
    "${repo_root}/benchmarks/droplet_shear/postprocess_shear_rate.py" \
    --run-dir "${run_dir}"
  MPLCONFIGDIR="${repo_root}/artifacts/matplotlib_cache" \
    "${python_bin}" \
    "${repo_root}/benchmarks/droplet_shear/plot_deformation_vs_shear_rate.py" \
    --run-dir "${run_dir}"
done
