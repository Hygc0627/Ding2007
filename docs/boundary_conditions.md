# Boundary-condition infrastructure

This document describes the single-core boundary-condition infrastructure used
before WENO reconstruction, Cahn-Hilliard solves, Navier-Stokes updates,
projection, surface tension, or time stepping are implemented.

## Grid locations

Scalar fields live at DMStag cell centers (`DMSTAG_ELEMENT`). This includes:

- phase field `C`
- pressure `p`
- chemical potential `mu_c`
- density `rho`
- viscosity `eta`

Cell-centered scalar indices use interior cells:

```text
i = 0 ... Nx-1
j = 0 ... Ny-1
```

Physical ghost cells are indexed outside that range. With `nghost = 3`, the
x-direction ghost layers are:

```text
left:  i = -1, -2, -3
right: i = Nx, Nx+1, Nx+2
```

and the y-direction ghost layers are:

```text
bottom: j = -1, -2, -3
top:    j = Ny, Ny+1, Ny+2
```

Velocity uses a MAC/staggered layout:

- `u` is stored on x-faces.
- `v` is stored on y-faces.

The x-face velocity `u[i+1/2,j]` is represented by face indices
`i_face = 0 ... Nx`. The y-face velocity `v[i,j+1/2]` is represented by
`j_face = 0 ... Ny`.

## Scalar ghost rules

The scalar ghost fill is explicit. It does not rely on undefined PETSc/DMStag
physical ghost values.

### Periodic

For x-periodic scalar boundaries:

```text
C[-1,j] = C[Nx-1,j]
C[-2,j] = C[Nx-2,j]
C[-3,j] = C[Nx-3,j]

C[Nx,j]   = C[0,j]
C[Nx+1,j] = C[1,j]
C[Nx+2,j] = C[2,j]
```

The y-direction uses the analogous bottom/top wrapping.

### Zero normal gradient

`ScalarBCType::NeumannZero` uses even reflection:

```text
C[-1,j] = C[0,j]
C[-2,j] = C[1,j]
C[-3,j] = C[2,j]

C[Nx,j]   = C[Nx-1,j]
C[Nx+1,j] = C[Nx-2,j]
C[Nx+2,j] = C[Nx-3,j]
```

The bottom and top boundaries use the analogous y-direction reflection.

### Dirichlet

For scalar Dirichlet value `C = g`, reflected ghost values are used:

```text
C[-1,j] = 2*g_left - C[0,j]
C[-2,j] = 2*g_left - C[1,j]
C[-3,j] = 2*g_left - C[2,j]

C[Nx,j]   = 2*g_right - C[Nx-1,j]
C[Nx+1,j] = 2*g_right - C[Nx-2,j]
C[Nx+2,j] = 2*g_right - C[Nx-3,j]
```

The bottom and top boundaries use the analogous y-direction formula.

### Symmetry scalar boundary

`ScalarBCType::SymmetryEven` is an even reflection. For the phase field `C`,
this is equivalent to zero normal gradient. No axisymmetric metric terms are
introduced in this module.

## Velocity boundary rules

For vertical walls, `u` is normal velocity and `v` is tangential velocity.
For horizontal walls, `v` is normal velocity and `u` is tangential velocity.

### Free-slip, no-penetration

`VelocityBCType::FreeSlipNoPenetration` enforces:

- normal velocity at the wall face is zero
- normal velocity ghost values are odd-reflected
- tangential velocity ghost values are even-reflected

For a left or right wall:

```text
u_wall = 0
v_ghost = v_inside
```

For a bottom or top wall:

```text
v_wall = 0
u_ghost = u_inside
```

### No-slip, no-penetration

`VelocityBCType::NoSlipNoPenetration` enforces:

- normal velocity at the wall face is zero
- stationary-wall tangential ghost values are sign-reversed

For a left or right stationary wall:

```text
u_wall = 0
v_ghost = -v_inside
```

For a bottom or top stationary wall:

```text
v_wall = 0
u_ghost = -u_inside
```

For moving walls, the tangential ghost rule is:

```text
tangential_ghost = 2*wall_tangential_velocity - tangential_inside
```

### Symmetry axis

`VelocityBCType::SymmetryAxis` is treated like free-slip/no-penetration:

- normal velocity is zero at the axis face
- normal velocity is odd across the axis
- tangential velocity is even across the axis

No axisymmetric metric terms are added in this module.

## WENO-compatible phase ghost fill order

WENO5 reconstruction needs at least three scalar ghost layers. The required
order is:

1. update local data from the current global state;
2. explicitly fill physical ghost cells with `fillPhaseGhostsForWENO`;
3. reconstruct WENO face values later;
4. compute conservative face fluxes later.

This module only handles step 2. It does not implement WENO reconstruction.

## Phase wall flux

At a stationary no-penetration wall, the wall-normal velocity is zero.
Therefore, the wall-normal phase advective flux is exactly zero:

```text
Fx_wall = 0 on left/right walls
Fy_wall = 0 on bottom/top walls
```

The helper `imposeNoPenetrationPhaseFlux` writes this condition on the actual
boundary face, not only in ghost cells.

## Pressure boundaries

Pressure boundary conditions and pressure nullspace handling are future work for
the projection module. They are intentionally not implemented in the boundary
infrastructure module.

