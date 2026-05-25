# Ding 2007 numerical contract

## Governing equations

Ding 2007 solves the incompressible two-phase modified H model:

div(u) = 0

dC/dt + div(u C) = (1/Pe) div(M grad(mu_c))

rho(C) [du/dt + u dot grad(u)]
=
-grad(p)
+
(1/Re) div[eta(C)(grad u + grad u^T)]
+
f

Use:
M(C) = C(1-C)

rho(C) = C + (1-C) rhoRatio
eta(C) = C + (1-C) muRatio

## Chemical potential

Use:
mu_c = S(C) - Cn^2 L(C)

S(C) = C^3 - 1.5 C^2 + 0.5 C

Surface force:
f_st = mu_c grad(C)

Compute this at velocity faces.

## Staggered grid

Cell centers:
C, mu_c, rho, eta, p

Faces:
u on x-faces
v on y-faces

## Core operators

Divergence:
div(u,v)[i,j] =
(u[i+1/2,j] - u[i-1/2,j])/dx
+
(v[i,j+1/2] - v[i,j-1/2])/dy

Gradient:
grad_x(p)[i+1/2,j] = (p[i+1,j] - p[i,j])/dx
grad_y(p)[i,j+1/2] = (p[i,j+1] - p[i,j])/dy

Laplacian:
L(phi)[i,j] =
(phi[i+1,j] - 2 phi[i,j] + phi[i-1,j])/dx^2
+
(phi[i,j+1] - 2 phi[i,j] + phi[i,j-1])/dy^2

Biharmonic:
L2(phi) = L(L(phi))

Variable Poisson:
A(p) = div(beta grad p)
beta = 1/rho

## WENO5 phase advection

Phase advection must be conservative.

Fx[i+1/2,j] = u[i+1/2,j] * Cface[i+1/2,j]
Fy[i,j+1/2] = v[i,j+1/2] * Cface[i,j+1/2]

Cface is reconstructed with WENO5-JS.

If face velocity >= 0, use left/upwind reconstruction.
If face velocity < 0, use right/upwind reconstruction.

Do not compute u dot grad(C).

## WENO5-JS left state

For face i+1/2:

q0 = ( 2*C[i-2] - 7*C[i-1] + 11*C[i]   ) / 6
q1 = (-1*C[i-1] + 5*C[i]   +  2*C[i+1]) / 6
q2 = ( 2*C[i]   + 5*C[i+1] -  1*C[i+2]) / 6

beta0 =
13/12*(C[i-2] - 2*C[i-1] + C[i])^2
+
1/4*(C[i-2] - 4*C[i-1] + 3*C[i])^2

beta1 =
13/12*(C[i-1] - 2*C[i] + C[i+1])^2
+
1/4*(C[i-1] - C[i+1])^2

beta2 =
13/12*(C[i] - 2*C[i+1] + C[i+2])^2
+
1/4*(3*C[i] - 4*C[i+1] + C[i+2])^2

linear weights:
d0 = 0.1
d1 = 0.6
d2 = 0.3

alpha_k = d_k / (eps + beta_k)^2
w_k = alpha_k / sum(alpha)

eps = 1e-12

C_left = w0*q0 + w1*q1 + w2*q2

Right state may be implemented by applying the left-state formula to reversed local data.

## CH split semi-implicit solve

A(C,u)
=
(1/Pe) [ div(M grad(mu_c)) - (a1 L C - a2 L2 C) ]
-
div(u C)

CH solve:
[3/(2dt) I - (a1/Pe) L + (a2/Pe) L2] C_np1
=
(2*C_n - 0.5*C_nm1)/dt + 2*A_n - A_nm1

Default:
a1 = 1/32
a2 = Cn^2/8

## Projection

Pressure:
div((1/rho_mid) grad p) = div(u_star)/dt

Here `rho_mid` denotes the density on the staggered momentum/projection time
level, computed from the updated phase field `C_np1`.

Correction:
u_np1 = u_star - dt * beta_x * grad_x(p)
v_np1 = v_star - dt * beta_y * grad_y(p)

beta_x = 1 / rho_xface
beta_y = 1 / rho_yface

Use arithmetic face average for rho initially.
