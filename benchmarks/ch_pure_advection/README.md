# CH Pure-Advection Benchmark

This benchmark isolates the advective part of the Ding 2007 phase equation:

```text
dC/dt + div(u C) = 0
```

It uses the existing conservative WENO5-JS phase flux implementation. It does
not include Cahn-Hilliard diffusion or relaxation, does not solve momentum, does
not solve pressure, and does not clip `C`.

## Cases

- `translation`: smooth tanh droplet on a periodic unit square with `u=1`, `v=0`.
  After `T=1`, the droplet should return to its initial position.
- `vortex`: smooth tanh droplet in the standard vortex-in-box reversal field.
  The interface is stretched and then approximately recovered by the final time.
  The default vortex period is `T=4`, which is stronger than a light `T=1`
  smoke test. Use `-vortex_T 8` for a severe Rider-Kothe-style deformation.
- `zalesak`: smoothed slotted disk in solid-body rotation for one full period.
  This is a robustness test for non-smooth geometry. The normalized geometry is
  center `(0.5, 0.75)`, radius `0.15`, slot width `0.05`, and slot length
  `0.25`; the slot opens at the lower disk edge and stops below the top cap.

## Build

```bash
cmake --build build --target benchmark_ch_pure_advection
```

## Run

Run all default cases at `N=64,128`:

```bash
./build/benchmarks/benchmark_ch_pure_advection \
  -output_dir artifacts/benchmarks/ch_pure_advection \
  -case all \
  -N 64,128 \
  -Cn 0.03 \
  -cfl 0.2 \
  -vortex_T 4
```

Run one case:

```bash
./build/benchmarks/benchmark_ch_pure_advection \
  -output_dir artifacts/benchmarks/ch_pure_advection \
  -case vortex \
  -N 128 \
  -Cn 0.03 \
  -cfl 0.2 \
  -vortex_T 4
```

The `-vortex_T` option only affects the `vortex` case. Translation and Zalesak
rotation still run for one period, `T=1`.

Generate figures:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/bin/python \
  benchmarks/ch_pure_advection/plot_ch_pure_advection.py \
    --input-dir artifacts/benchmarks/ch_pure_advection \
    --output-dir artifacts/benchmarks/ch_pure_advection/figures
```

## Outputs

All outputs are written under:

```text
artifacts/benchmarks/ch_pure_advection/
```

Important files:

- `ch_pure_advection_summary.csv`
- `<case>/<case>_N<N>.csv`
- `<case>/N<N>/snapshots/C_t0.csv`
- `<case>/N<N>/snapshots/C_t025.csv`
- `<case>/N<N>/snapshots/C_t050.csv`
- `<case>/N<N>/snapshots/C_t075.csv`
- `<case>/N<N>/snapshots/C_t100.csv`
- `figures/<case>_contours_N<N>.png`
- `figures/<case>_l2_convergence.png`
- `figures/<case>_mass_error.png`
- `figures/ch_pure_advection_minmax_C.png`

## Interpretation

- `mass_error_rel` should be close to roundoff because the flux form is
  conservative.
- `l2_error` and `linf_error` compare the current field to the initial field.
  At final time, lower values indicate better recovery after one period.
- `min_C` and `max_C` report WENO overshoot/undershoot. They are not clipped.
- `area_C_gt_0p5` tracks geometric area enclosed by the diffuse interface.
- The contour figures overlay the final `C=0.5` interface with the initial
  interface in the last panel.

This benchmark is a numerical transport diagnostic, not the full physical CH
model.
