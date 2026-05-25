#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/user/codes/PhaseFieldSolver"
case_dir="${repo_root}/artifacts/benchmarks/rayleigh_taylor/ding2007_At0p5_Re3000_N200x800_Cn0p0015_dt0p00035_T2p5_fftch_central"
options_file="${repo_root}/benchmarks/rayleigh_taylor/rayleigh_taylor_ding2007_200x800_fftch_central.opts"
current_pid="${1:-1446397}"
restart_from="${case_dir}/restart/checkpoint_007000"
log_file="${case_dir}/run_continue_to_t5_from_7000.log"

echo "[$(date --iso-8601=seconds)] waiting for PID ${current_pid} to finish"
while kill -0 "${current_pid}" 2>/dev/null; do
  sleep 60
done

echo "[$(date --iso-8601=seconds)] PID ${current_pid} finished"
if [[ ! -d "${restart_from}" ]]; then
  echo "[$(date --iso-8601=seconds)] missing restart directory: ${restart_from}" >&2
  exit 1
fi

echo "[$(date --iso-8601=seconds)] restarting from ${restart_from}"
cd "${repo_root}"
exec ./build/ding2007_solver \
  -options_file "${options_file}" \
  -chns_restart_from "${restart_from}" \
  -chns_steps 7286 \
  > "${log_file}" 2>&1
