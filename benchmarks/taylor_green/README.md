# Taylor-Green Vortex Benchmark

This benchmark verifies the current single-phase Navier-Stokes path in the
Ding 2007 code by using the 2D periodic Taylor-Green vortex:

```text
u(x,y,t) =  sin(2*pi*x) cos(2*pi*y) exp(-8*pi^2*t/Re)
v(x,y,t) = -cos(2*pi*x) sin(2*pi*y) exp(-8*pi^2*t/Re)
```

The benchmark sets `rho = eta = 1`, uses periodic boundaries, disables phase
physics, and advances the existing full momentum predictor plus projection. It
compares the final MAC-face velocity against the exact solution.

## Build

```bash
cmake -S . -B build
cmake --build build --target benchmark_taylor_green
```

## Quick Single Run

```bash
./build/benchmarks/benchmark_taylor_green \
  -N 16 \
  -dt 0.002 \
  -T 0.01 \
  -Re 100 \
  -output artifacts/benchmarks/taylor_green/quick.csv
```

## Time-Convergence Sweep

This keeps the grid fixed and varies `dt`:

```bash
bash benchmarks/taylor_green/run_taylor_green_time.sh
```

Output:

```text
artifacts/benchmarks/taylor_green/taylor_green_time.csv
```

Default cases:

```text
N=128, Re=100, T=0.008
dt = 0.004, 0.002, 0.001
```

This direct exact-error sweep may flatten when the spatial/projection error is
larger than the time-integration error.

## Time Self-Convergence Sweep

This is the preferred temporal-order check for the current solver. It runs
several time steps on the same grid and compares final MAC velocity fields:

```text
e0 = ||u_dt - u_dt/2||
e1 = ||u_dt/2 - u_dt/4||
q  = log(e0/e1)/log(2)
```

Run:

```bash
bash benchmarks/taylor_green/run_taylor_green_time_self.sh
```

Output:

```text
artifacts/benchmarks/taylor_green/taylor_green_time_self.csv
```

Default cases:

```text
N=128, Re=100, T=0.008
dt = 0.004, 0.002, 0.001, 0.0005
```

## Space-Convergence Sweep

This keeps `dt` small and varies `N`:

```bash
bash benchmarks/taylor_green/run_taylor_green_space.sh
```

Output:

```text
artifacts/benchmarks/taylor_green/taylor_green_space.csv
```

Default cases:

```text
Re=100, T=0.004, dt=0.001
N = 32, 64, 128
```

These defaults are heavier than the original smoke-test sweep because the
finest case is now `128x128`. If the space sweep starts to show a time-error
plateau, reduce the fixed time step to `dt=5e-4` and rerun the same
`N = 32, 64, 128` sequence.

## Other Validation Cases Already Configured

- `operator_mms`: manufactured solution for central finite-volume operators.
- `ch_pure_advection`: WENO5 conservative phase advection in translation,
  vortex, and Zalesak-style tests.
- `ch_energy`: CH-only free-energy and mass-conservation check.
- `static_droplet_surface_tension`: static diffuse-interface surface-tension
  distribution and Laplace-jump check.

Run the existing lightweight cases with:

```bash
python3 benchmarks/run_all_benchmarks.py
```
