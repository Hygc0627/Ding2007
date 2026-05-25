# Operator MMS Benchmark

This benchmark verifies the core finite-volume operators on periodic
manufactured fields:

- `p(x,y) = sin(2*pi*x) cos(2*pi*y)`
- `beta(x,y) = 1 + 0.25 sin(2*pi*x) sin(2*pi*y)`

Build and run:

```bash
cmake --build build --target benchmark_operator_mms
./build/benchmarks/benchmark_operator_mms \
  -output artifacts/benchmarks/operator_mms/operator_mms_errors.csv
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/operator_mms/plot_operator_mms.py
```

Outputs:

- `operator_mms_errors.csv`
- `operator_convergence_l2.png`
- `operator_convergence_linf.png`
- `mat_apply_consistency.png`
- `operator_mms_summary.md`
