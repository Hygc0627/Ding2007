#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscksp.h>
#include <petscvec.h>

namespace ding2007 {

struct ProjectionSolveInfo {
  KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
  PetscInt iterations = 0;
  PetscReal residualNorm = 0.0;
};

// Assembles rhsP = div(uStar) / dt at cell centers. uStar uses the velocity
// DM layout and rhsP uses the scalar DM layout.
void assembleProjectionRHS(const Grid &grid, const BoundaryConfig &boundary,
                           Vec uStarLocal, double dt, Vec rhsPLocal);

// Solves div(beta grad p) = rhsP with beta_face = 1 / avg(rhoCell). Pressure
// lives at cell centers. Periodic and homogeneous Neumann pressure boundaries
// are supported.
ProjectionSolveInfo solveProjectionPressure(const Grid &grid,
                                            const BoundaryConfig &boundary,
                                            Vec rhoCellLocal, Vec rhsPLocal,
                                            Vec pressureLocal);

// Corrects face velocities using the same beta_face = 1 / avg(rhoCell)
// convention as solveProjectionPressure().
void correctVelocity(const Grid &grid, const BoundaryConfig &boundary,
                     Vec uStarLocal, Vec rhoCellLocal, Vec pressureLocal,
                     double dt, Vec uNewLocal);

// High-level incremental projection step:
// 1. enforce velocity boundary conditions on uStar,
// 2. solve div(beta grad phi) = div(uStar)/dt,
// 3. correct velocity with phi,
// 4. update pressureLocal <- pressureLocal + phi,
// 5. enforce velocity boundary conditions on uNew.
ProjectionSolveInfo projectVelocity(const Grid &grid,
                                    const BoundaryConfig &boundary,
                                    Vec uStarLocal, Vec rhoCellLocal,
                                    double dt, Vec pressureLocal,
                                    Vec uNewLocal);

} // namespace ding2007
