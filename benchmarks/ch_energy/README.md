# CH Energy Benchmark

This benchmark runs CH-only relaxation with zero imposed velocity. It records
mass conservation, free-energy trend, C bounds, and CH KSP diagnostics.

Build and run:

```bash
cmake --build build --target benchmark_ch_energy
./build/benchmarks/benchmark_ch_energy \
  -output_dir artifacts/benchmarks/ch_energy
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/ch_energy/plot_ch_energy.py
```

Outputs:

- `ch_energy_stripe_N64.csv`
- `ch_energy_stripe_N128.csv`
- `ch_energy_droplet_N64.csv`
- `ch_energy_droplet_N128.csv`
- `ch_mass_error.png`
- `ch_free_energy.png`
- `ch_minmax_C.png`
- `ch_ksp_iterations.png`
- `ch_energy_summary.md`
