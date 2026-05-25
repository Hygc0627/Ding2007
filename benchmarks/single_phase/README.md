# Single-phase velocity validation cases

These cases set `C=1`, `rhoRatio=1`, `muRatio=1`, disable surface tension, and use the CHNS driver as a single-phase incompressible solver.

## Poiseuille

- Files: `poiseuille_N32.opts`, `poiseuille_N64.opts`, `poiseuille_N128.opts`
- Domain: `Lx=2`, `Ly=1`
- Boundary: x-periodic, y no-slip walls with zero wall velocity
- Initial velocity: zero
- Body force: `f_x=2`
- Reynolds number: `Re=1`
- Final time: `T=2`

The expected steady profile is

```text
u(y) = Re * f_x * y * (Ly - y) / 2
v(y) = 0
```

For the configured values, `u_max = 0.25` at `y=0.5`.

## Couette

- Files: `couette_N32.opts`, `couette_N64.opts`, `couette_N128.opts`
- Domain: `Lx=2`, `Ly=1`
- Boundary: x-periodic, y no-slip walls
- Wall velocities: bottom `u=-0.5`, top `u=+0.5`
- Initial velocity: exact Couette profile
- Body force: off
- Reynolds number: `Re=1`
- Final time: `T=1`

The expected profile is

```text
u(y) = 2 * U_wall * (y / Ly - 0.5)
v(y) = 0
```

For the configured values, `u(y)=y-0.5`.

## Run

```bash
cmake --build build --target ding2007_solver
bash benchmarks/single_phase/run_single_phase_validation.sh
```
