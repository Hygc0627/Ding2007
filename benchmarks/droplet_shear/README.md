# Droplet Shear Grid-Independence Case

This case follows the grid-independence condition in `docs/DropletShear.pdf`,
section 3.1:

```text
Re = 0.1, Ca = 0.45, lambda = 1, alpha = 1, L = H = 4 R0
```

The `128x128` grid uses the PDF's natural droplet-shear scaling:

```text
length scale = R0
velocity scale = gamma_dot R0
R0 = 1
L = H = 4
gamma_dot = 1
U_top = 2
U_bottom = -2
```

This gives:

```text
dx = dy = R0 / 32
```

Run:

```bash
cmake --build build --target ding2007_solver
bash benchmarks/droplet_shear/run_droplet_shear_128.sh
```

Outputs:

```text
artifacts/benchmarks/droplet_shear/re0p1_ca0p45_alpha1_lambda1_H4R0_N128/
```

The run writes `C`, pressure, velocity, VTK snapshots, `diagnostics.csv`,
`metadata.json`, and the exact PETSc options used. Later postprocessing should
extract the `C=0.5` interface from `C_*.csv` or the VTK snapshots and compute
Taylor deformation parameter `D` and orientation angle `theta`.

The PDF definitions used for this mapping are:

```text
Re = rho_c gamma_dot R0^2 / mu_c
Ca = gamma_dot R0 mu_c / sigma
gamma_dot = 2U / H
```

The option `-chns_Ca 0.45` is mapped to the Ding 2007 nondimensional
interfacial force scale:

```text
f_st = (1 / (Re Ca)) mu_c grad(C)
```

For this case, `1 / (0.1 * 0.45) = 22.22222222222222`.
