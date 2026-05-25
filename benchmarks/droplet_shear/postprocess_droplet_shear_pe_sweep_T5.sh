#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MPLCONFIGDIR="${repo_root}/artifacts/matplotlib_cache" \
  /home/user/miniconda3/bin/python \
  "${repo_root}/benchmarks/droplet_shear/postprocess_droplet_shear.py" \
  --smooth-points 0 \
  --output-dir "${repo_root}/artifacts/benchmarks/droplet_shear/pe_sweep_T5_postprocess" \
  --run-dirs \
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected" \
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe182p8571_T5_STcorrected" \
  "${repo_root}/artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe365p7143_T5_STcorrected"
