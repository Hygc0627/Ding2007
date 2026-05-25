#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

constexpr double defaultCHSplitA1 = 1.0 / 32.0;

// Computes S(C) = C^3 - 1.5 C^2 + 0.5 C at cell centers.
void computeBulkDerivativeS(const Grid &grid, Vec CLocal, Vec SLocal);

// Computes M(C) = C(1-C) at cell centers.
void computeMobility(const Grid &grid, Vec CLocal, Vec MLocal);

// Computes mu_c = S(C) - Cn^2 L(C) at cell centers. C ghosts are filled with
// the supplied scalar boundary before applying the central Laplacian.
void computeChemicalPotential(const Grid &grid, const BoundaryConfig &boundary,
                              Vec CLocal, double Cn, Vec muLocal);

// Computes div(M grad(mu_c)) at cell centers using conservative central face
// fluxes. M is computed from C at cell centers and averaged to faces. mu ghosts
// are filled with fillChemicalPotentialGhosts() before differencing.
void computeCHDiffusiveFluxDivergence(const Grid &grid,
                                      const BoundaryConfig &boundary,
                                      Vec CLocal, Vec muLocal,
                                      Vec divMGradMuLocal);

// Computes Ding 2007's explicit nonlinear CH residual
// A(C,u) = (1/Pe)[div(M grad(mu_c)) - (a1 L(C) - a2 L2(C))] - div(u C),
// where a1 = 1/32 and a2 = Cn^2/8. The phase advection term is conservative
// WENO5 flux divergence, not u dot grad(C).
void computeCHExplicitResidual(const Grid &grid, const BoundaryConfig &boundary,
                               Vec CLocal, Vec velocityLocal, double Pe,
                               double Cn, Vec ALocal);

} // namespace ding2007
