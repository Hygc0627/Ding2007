#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscsys.h>
#include <petscvec.h>

namespace ding2007 {

struct ProfilePreservationParams {
  double Cn = 1.0e-2;
  double pseudoTimeStep = 1.0e-4;
  double tolerance = 1.0;
  int maxIterations = 5;
  double zeta = 1.0e-16;
};

struct ProfilePreservationInfo {
  int iterations = 0;
  double residual = 0.0;
  double massBefore = 0.0;
  double massAfter = 0.0;
};

void computeSignedDistanceFromPhase(const Grid &grid,
                                    const BoundaryConfig &boundary,
                                    Vec CLocal, double Cn, double zeta,
                                    Vec phiLocal);

void applyProfilePreservationRHS(const Grid &grid,
                                 const BoundaryConfig &boundary, Vec CLocal,
                                 double Cn, double zeta, Vec rhsLocal);

ProfilePreservationInfo preserveInterfaceProfile(
    const Grid &grid, const BoundaryConfig &boundary,
    const ProfilePreservationParams &params, Vec CLocal);

} // namespace ding2007
