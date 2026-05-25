#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

enum class MomentumConvectionScheme {
  Central,
  WENO5,
  QUICK1,
};

// Applies the explicit momentum convection operator on the MAC grid. H lives on
// velocity faces and approximates the Ding 2007 non-conservative term
// rho (u dot grad)u. WENO5 and QUICK1 are intentionally opt-in because the
// Ding 2007 reproduction path uses central differences for momentum convection.
void applyMomentumConvection(const Grid &grid, const BoundaryConfig &boundary,
                             Vec rhoCellLocal, Vec velocityLocal, Vec HLocal,
                             MomentumConvectionScheme scheme =
                                 MomentumConvectionScheme::Central);

// H_ab2 = 1.5 * H_n - 0.5 * H_nm1 on velocity faces.
void computeAB2MomentumConvection(const Grid &grid,
                                  const BoundaryConfig &boundary, Vec HnLocal,
                                  Vec Hnm1Local, Vec Hab2Local);

// Computes H(u_n), H(u_nm1), then returns the AB2 combination.
void computeAB2MomentumConvectionFromVelocities(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec unLocal, Vec unm1Local, Vec Hab2Local,
    MomentumConvectionScheme scheme = MomentumConvectionScheme::Central);

// Computes H(rho,u_n), H(rho,u_nm1), then returns the AB2 combination.
void computeAB2MomentumConvectionFromTimeLevels(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoNCellLocal,
    Vec unLocal, Vec rhoNm1CellLocal, Vec unm1Local, Vec Hab2Local,
    MomentumConvectionScheme scheme = MomentumConvectionScheme::Central);

} // namespace ding2007
