# Benchmark Workflow

This repository separates solver unit tests from benchmark runs. Normal `ctest`
targets remain lightweight implementation tests. Benchmark scripts live under
`benchmarks/` and write machine-readable data plus PNG figures under
`artifacts/benchmarks/`.

The current benchmark stage includes infrastructure smoke tests plus standalone
operator and CH-only verification cases. It does not add Rayleigh-Taylor,
rising-bubble, contact-line, axisymmetric, or MPI physics.

## Build

Configure and build the solver first:

```bash
cmake --build build
```

The benchmark runner looks for `build/ding2007_solver` by default. You can also
pass an explicit path with `--solver`.

## Run One Benchmark

Run the smoke benchmark:

```bash
python3 benchmarks/run_all_benchmarks.py --solver build/ding2007_solver --case smoke
```

If you want to use the `ML4CFD` conda environment for matplotlib figures on
this machine, set a writable matplotlib cache directory:

```bash
mkdir -p artifacts/matplotlib_cache
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/run_all_benchmarks.py --solver build/ding2007_solver --case smoke
```

This creates:

```text
artifacts/benchmarks/smoke/
  diagnostics.csv
  C_000000.csv
  C_000001.csv
  C_000002.csv
  pressure_*.csv
  velocity_*.csv
  smoke_mass.png
  smoke_divergence.png
  smoke_ksp.png
  smoke_ksp_residual.png
  smoke_summary.txt
```

The smoke case is a short smooth-field run. It checks that the solver executes,
diagnostics are readable, and figures can be generated. It is not a physical
validation of the Ding 2007 method.

Run the operator manufactured-solution benchmark:

```bash
cmake --build build --target benchmark_operator_mms
./build/benchmarks/benchmark_operator_mms \
  -output artifacts/benchmarks/operator_mms/operator_mms_errors.csv
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/operator_mms/plot_operator_mms.py
```

or through the benchmark runner:

```bash
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/run_all_benchmarks.py --case operator_mms
```

This creates:

```text
artifacts/benchmarks/operator_mms/
  operator_mms_errors.csv
  operator_convergence_l2.png
  operator_convergence_linf.png
  mat_apply_consistency.png
  operator_mms_summary.md
```

The operator MMS case verifies the spatial finite-volume operators and the
variable-coefficient Poisson matrix/apply consistency on periodic grids
independently of CHNS time stepping.

Run the CH-only energy benchmark:

```bash
cmake --build build --target benchmark_ch_energy
./build/benchmarks/benchmark_ch_energy \
  -output_dir artifacts/benchmarks/ch_energy
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/ch_energy/plot_ch_energy.py
```

or through the benchmark runner:

```bash
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/run_all_benchmarks.py --case ch_energy
```

This creates:

```text
artifacts/benchmarks/ch_energy/
  ch_energy_stripe_N64.csv
  ch_energy_stripe_N128.csv
  ch_energy_droplet_N64.csv
  ch_energy_droplet_N128.csv
  ch_mass_error.png
  ch_free_energy.png
  ch_minmax_C.png
  ch_ksp_iterations.png
  ch_energy_summary.md
```

The CH energy case verifies the CH-only split solver, conservative phase mass,
the chemical-potential/free-energy trend, C bounds, and CH KSP health without
running the momentum or projection solvers.

## CH Pure-Advection Benchmark

This benchmark verifies the advective part of the phase equation only:

```text
C_t + div(u C) = 0
```

It uses the conservative WENO5 phase flux and does not include CH diffusion,
momentum, pressure projection, or clipping.

```bash
cmake --build build --target benchmark_ch_pure_advection
./build/benchmarks/benchmark_ch_pure_advection \
  -output_dir artifacts/benchmarks/ch_pure_advection \
  -case all \
  -N 64,128 \
  -Cn 0.03 \
  -cfl 0.2 \
  -vortex_T 4
MPLBACKEND=Agg MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/bin/python \
  benchmarks/ch_pure_advection/plot_ch_pure_advection.py \
    --input-dir artifacts/benchmarks/ch_pure_advection \
    --output-dir artifacts/benchmarks/ch_pure_advection/figures
```

Active cases are `translation`, `vortex`, and `zalesak`. The vortex-in-box
case defaults to a stronger reversal period `T=4`; use `-vortex_T 8` for a
severe Rider-Kothe deformation test.

## Run All Lightweight Benchmarks

```bash
MPLCONFIGDIR=$PWD/artifacts/matplotlib_cache \
  /home/user/miniconda3/envs/ML4CFD/bin/python \
  benchmarks/run_all_benchmarks.py --solver build/ding2007_solver
```

The active lightweight cases are currently `smoke`, `operator_mms`, `ch_energy`,
and `ch_pure_advection`. The `taylor_green` directory is reserved for a later
verification case.

## Postprocess Existing Outputs

If the solver output already exists, regenerate figures without rerunning:

```bash
python3 benchmarks/run_all_benchmarks.py --case smoke --no-run
```

## Report

Generate a Markdown index of benchmark artifacts:

```bash
python3 benchmarks/make_benchmark_report.py
```

The report is written to:

```text
artifacts/benchmarks/summary.md
```

It lists generated CSV, PNG, and text summary files for each case.

## Output Locations

Benchmark data and figures are written below:

```text
artifacts/benchmarks/<case_name>/
```

The runner uses paths relative to the repository root, so it can be launched
from the repository root or from another working directory.

## Success Criteria

For the current infrastructure stage, success means:

- the solver binary runs for the requested case;
- `diagnostics.csv` is created;
- required diagnostics columns are present;
- PNG figures are generated from machine-readable data;
- `make_benchmark_report.py` lists the generated artifacts.

Success does not yet mean that a paper benchmark has been reproduced. Future
benchmark directories should add case-specific acceptance criteria such as
manufactured-solution convergence, interface error norms, energy decay, or
benchmark-specific observables.

## Python Dependencies

The scripts use the Python standard library and optionally `pandas` and
`matplotlib`. If `pandas` is unavailable, CSV files are read with the
standard-library `csv` module. If `matplotlib` is unavailable, the runner writes
simple dependency-free PNG line plots so the workflow still produces artifacts.
Install `matplotlib` for labeled publication-style plots.
