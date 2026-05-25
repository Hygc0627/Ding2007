# AGENTS.md

## Project goal

This repository implements a single-core first C++17 + PETSc/DMStag reproduction of Ding, Spelt & Shu (2007), "Diffuse interface model for incompressible two-phase flows with large density ratios."

The first target is NOT a general multiphase framework. The first target is a clean, tested, single-core 2D Cartesian implementation of the Ding 2007 staggered finite-volume NS-CH method.

Do not implement contact angles, moving contact lines, immersed boundaries, curved substrates, or Liu-Ding 2015 features in this stage.

## Single-core-first rule

Use PETSc and DMStag, but assume only one MPI rank during initial development.

- PETScInitialize is allowed.
- MPI_Comm_size must be checked.
- If size != 1, fail with a clear error message until parallel development is explicitly requested.
- Tests initially run with either:
  - ./test_name
  - mpirun -np 1 ./test_name

Do not implement MPI domain decomposition logic yet.
Do not optimize for parallel performance yet.

## Numerical contract

This is a reproduction-oriented implementation of Ding 2007.

Mandatory grid:
- 2D Cartesian MAC/staggered finite-volume grid.
- Cell-centered scalar variables:
  - C
  - chemical potential mu_c
  - pressure p
  - density rho
  - viscosity eta
- Face-centered velocity:
  - u at x-faces
  - v at y-faces

Do not use a collocated velocity-pressure grid.

Mandatory Ding model:
- div(u) = 0
- dC/dt + div(u C) = (1/Pe) div(M grad(mu_c))
- M(C) = C(1-C)
- rho(C) = C + (1-C) rhoRatio
- eta(C) = C + (1-C) muRatio
- surface tension force f_st = mu_c grad(C)

Use the nondimensional chemical potential:
- mu_c = S(C) - Cn^2 Laplacian(C)
- S(C) = C^3 - 1.5 C^2 + 0.5 C

Mandatory spatial discretization:
- Central finite-volume differences for gradient, divergence, Laplacian, biharmonic, diffusion, pressure, and viscous terms.
- WENO5-JS only for the phase-field advective flux div(u C).
- Do not use WENO for pressure, diffusion, viscous terms, or surface tension.

Mandatory CH time discretization:
[3/(2dt) I - (a1/Pe) L + (a2/Pe) L^2] C^{n+1}
=
(2 C^n - 0.5 C^{n-1})/dt
+
2 A(C^n,u^n) - A(C^{n-1},u^{n-1})

where:
A(C,u)
=
(1/Pe) [ div(M grad(mu_c)) - (a1 L C - a2 L^2 C) ]
-
div(u C)

Default split constants:
- a1 = 1/32
- a2 = Cn^2 / 8

Mandatory WENO rule:
- div(uC) must be conservative:
  div(uC) = (Fx[i+1/2,j] - Fx[i-1/2,j])/dx + (Fy[i,j+1/2] - Fy[i,j-1/2])/dy
- Fx = u_face * C_face_WENO
- Fy = v_face * C_face_WENO
- local face velocity chooses upwind direction
- do not compute phase advection as u dot grad(C)
- do not locally clip C

Mandatory pressure projection:
- solve div((1/rho) grad p) = div(u_star)/dt
- correct face velocity with u_new = u_star - dt * (1/rho_face) grad(p)
- for all-Neumann pressure, attach constant nullspace and remove pressure mean

Mandatory surface tension:
- compute f_st = mu_c grad(C) at velocity faces
- colocate surface tension force with pressure gradient

## Boundary conditions for the first stage

Implement only:
- periodic
- scalar zero normal gradient
- scalar Dirichlet helper
- no-penetration + free-slip velocity wall
- no-slip helper, but do not use it in Ding 2007 benchmarks unless requested

For CH neutral no-flux walls:
- n dot grad(C) = 0
- n dot grad(mu_c) = 0

For WENO near no-flux walls:
- C must be even-reflected into physical ghost cells
- wall phase flux is zero if normal velocity is zero

No contact angle or contact-line model is allowed in this stage.

## WENO ghost-cell rule

WENO5 requires at least 3 ghost cells.

Before WENO:
1. update local/ghost data;
2. fill physical ghost cells explicitly;
3. reconstruct WENO face values;
4. compute unique face fluxes;
5. take conservative flux differences.

Do not let WENO read undefined ghost values.

## Development process

For every task:
1. Inspect existing files.
2. State a short plan.
3. Implement only the requested scope.
4. Add tests.
5. Run build and tests.
6. Summarize changed files, commands run, and remaining limitations.

Do not implement the full coupled solver until grid, boundary conditions, operators, WENO, CH-only, and projection-only modules pass their tests.
