#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
solver="${repo_root}/build/ding2007_solver"
kernel_benchmark="${repo_root}/build/benchmarks/benchmark_static_droplet_surface_tension"
options_file="${repo_root}/benchmarks/laplace_pressure/static_droplet_N128.opts"
pressure_dir="${repo_root}/artifacts/benchmarks/laplace_pressure/static_droplet_N128_Re0p1_Ca0p45_Cn0p021875"
kernel_dir="${repo_root}/artifacts/benchmarks/laplace_pressure/surface_tension_kernel_N256"
python_bin="${PYTHON:-}"

if [[ -z "${python_bin}" ]]; then
  if [[ -x "/home/user/miniconda3/bin/python" ]]; then
    python_bin="/home/user/miniconda3/bin/python"
  else
    python_bin="python3"
  fi
fi

if [[ ! -x "${solver}" || ! -x "${kernel_benchmark}" ]]; then
  echo "missing executables; run:" >&2
  echo "  cmake --build build --target ding2007_solver benchmark_static_droplet_surface_tension" >&2
  exit 1
fi

mkdir -p "${pressure_dir}" "${kernel_dir}"
cp "${options_file}" "${pressure_dir}/options.opts"

"${solver}" -options_file "${options_file}" \
  2>&1 | tee "${pressure_dir}/run.log"

"${python_bin}" "${repo_root}/benchmarks/laplace_pressure/postprocess_laplace_pressure.py" \
  --run-dir "${pressure_dir}" \
  --output-dir "${pressure_dir}/postprocess"

"${kernel_benchmark}" \
  -N 256 \
  -radius 0.2 \
  -Cn 0.01 \
  -output_dir "${kernel_dir}"

"${python_bin}" "${repo_root}/benchmarks/laplace_pressure/plot_surface_tension_kernel.py" \
  --profile "${kernel_dir}/profile_N256.csv" \
  --output-dir "${kernel_dir}"
