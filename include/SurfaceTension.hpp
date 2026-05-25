#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

// Computes mu_c = S(C) - Cn^2 L(C) at cell centers for the surface-tension
// force. This reuses the CH residual chemical-potential implementation.
void computeChemicalPotentialForSurfaceTension(const Grid &grid,
                                               const BoundaryConfig &boundary,
                                               Vec CLocal, double Cn,
                                               Vec muLocal);

// Computes f_st = mu_c grad(C) on velocity faces. The x component is stored on
// x-faces, and the y component is stored on y-faces.
void computeSurfaceTensionForce(const Grid &grid,
                                const BoundaryConfig &boundary, Vec CLocal,
                                Vec muLocal, Vec forceLocal);

// Computes the time-centered surface tension force as
// 0.5*f_st(C^n) + 0.5*f_st(C^{n+1}). C_mid and mu_mid are diagnostic
// cell-centered averages, and force_mid lives on velocity faces.
void computeMidSurfaceTensionForce(const Grid &grid,
                                   const BoundaryConfig &boundary, Vec CnLocal,
                                   Vec Cnp1Local, double Cn,
                                   Vec CmidLocal, Vec muMidLocal,
                                   Vec forceMidLocal);

// Computes the time-centered force by first forming
// C_mid = 0.5*(C^n + C^{n+1}), then evaluating mu(C_mid) grad(C_mid).
void computeMidpointPhaseSurfaceTensionForce(const Grid &grid,
                                             const BoundaryConfig &boundary,
                                             Vec CnLocal, Vec Cnp1Local,
                                             double Cn, Vec CmidLocal,
                                             Vec muMidLocal,
                                             Vec forceMidLocal);

} // namespace ding2007
