#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"
#include "MomentumPredictor.hpp"
#include "Projection.hpp"

#include <petscvec.h>

namespace ding2007 {

struct StokesProjectionStepInfo {
  MomentumSolveInfo momentum;
  ProjectionSolveInfo projection;
  PetscReal divergenceBeforeProjection = 0.0;
  PetscReal divergenceAfterProjection = 0.0;
  double momentumSeconds = 0.0;
  double divergenceBeforeSeconds = 0.0;
  double projectionSeconds = 0.0;
  double divergenceAfterSeconds = 0.0;
};

// Runs the minimal Stokes predictor followed by the variable-density
// incremental pressure projection. This intentionally excludes AB2 momentum
// convection and any full CHNS time integration.
StokesProjectionStepInfo solveStokesProjectionStep(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec forceMidLocal, Vec bodyForceLocal,
    double dt, double Re, Vec uStarLocal, Vec pressureLocal, Vec unp1Local);

// Runs the full Ding 2007 momentum predictor with explicit AB2 convection
// followed by the variable-density incremental pressure projection.
// This is a predictor/projection coupling helper only, not a full CHNS time
// stepper.
StokesProjectionStepInfo solveFullMomentumProjectionStep(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec unm1Local, Vec forceMidLocal,
    Vec bodyForceLocal, double dt, double Re, Vec uStarLocal,
    Vec pressureLocal, Vec unp1Local,
    MomentumConvectionScheme momentumConvectionScheme =
        MomentumConvectionScheme::Central);

// Full momentum/projection step. Density-history arguments are retained for
// compatibility, but the only supported form is Ding's non-conservative
// rho (u dot grad)u.
StokesProjectionStepInfo solveFullMomentumProjectionStepWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec uStarLocal, Vec pressureLocal, Vec unp1Local,
    MomentumConvectionScheme momentumConvectionScheme =
        MomentumConvectionScheme::Central);

// Diagnostic kinetic energy. Convention: use rho averaged to velocity faces and
// sum unique x-faces face_i=0..nx-1 and unique y-faces face_j=0..ny-1 with
// control volume dx*dy for each face component.
PetscReal computeKineticEnergy(const Grid &grid, Vec rhoCellLocal,
                               Vec velocityLocal);

// Diagnostic max cell-centered divergence norm. The caller should ensure
// velocity boundary conditions are already applied.
PetscReal computeMaxDivergence(const Grid &grid, Vec velocityLocal);

} // namespace ding2007
