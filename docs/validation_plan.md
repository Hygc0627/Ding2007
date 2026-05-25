# Validation plan

This repository is currently at the bootstrap stage. No numerical grid,
operators, WENO reconstruction, Cahn-Hilliard solve, Navier-Stokes update,
projection solve, or time stepping is implemented yet.

## Bootstrap checks

- Configure with `cmake -S . -B build`.
- Build with `cmake --build build`.
- Run the executable on one rank with `./build/ding2007_solver`.
- Confirm PETSc option handling with `./build/ding2007_solver -help`.
- Confirm the single-core guard rejects more than one MPI rank with
  `mpirun -np 2 ./build/ding2007_solver`.

## Future module checks

Validation should be added module by module before any coupled CHNS solver is
assembled:

- Grid layout and indexing on a 2D MAC staggered finite-volume grid.
- Boundary-condition fills for periodic, zero-normal-gradient scalar,
  scalar Dirichlet helper, free-slip/no-penetration wall, and no-slip helper.
- Central finite-volume gradient, divergence, Laplacian, biharmonic,
  diffusion, pressure, viscous, and surface-tension operators.
- Conservative WENO5-JS phase-field advection with at least three ghost cells.
- Cahn-Hilliard-only semi-implicit split solve.
- Variable-coefficient pressure projection with pressure nullspace handling.

