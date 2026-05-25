#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"
#include "MomentumConvection.hpp"

#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

namespace ding2007 {

struct MomentumSolveInfo {
  KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
  PetscInt iterations = 0;
  PetscReal residualNorm = 0.0;
};

// Applies L_eta(u) = div[eta (grad u + grad u^T)] on velocity faces.
// The x component is stored on x-faces and the y component on y-faces.
void applyFullVariableViscosityOperator(const Grid &grid,
                                        const BoundaryConfig &boundary,
                                        Vec etaCellLocal,
                                        Vec velocityLocal,
                                        Vec LvelocityLocal);

// Assembles A = rho_face/dt I - (1/(2Re)) L_eta into a sequential PETSc Mat.
// The row/column order is all x-faces first, then all y-faces.
void assembleStokesPredictorMatrix(const Grid &grid,
                                   const BoundaryConfig &boundary,
                                   Vec rhoCellLocal, Vec etaCellLocal,
                                   double dt, double Re, Mat A);

// Assembles rhs = rho_face/dt u_n + (1/(2Re))L_eta(u_n) + force_mid
// + body_force - grad(p_old) when pressureOldLocal is provided. rhsLocal uses
// the velocity DM local layout.
void assembleStokesPredictorRHS(const Grid &grid,
                                const BoundaryConfig &boundary,
                                Vec rhoCellLocal, Vec etaCellLocal,
                                Vec unLocal, Vec forceMidLocal,
                                Vec bodyForceLocal, double dt, double Re,
                                Vec rhsLocal,
                                Vec pressureOldLocal = nullptr);

// Solves the minimal Ding 2007 Stokes predictor without momentum convection.
MomentumSolveInfo solveStokesPredictor(const Grid &grid,
                                       const BoundaryConfig &boundary,
                                       Vec rhoCellLocal, Vec etaCellLocal,
                                       Vec unLocal, Vec forceMidLocal,
                                       Vec bodyForceLocal, double dt,
                                       double Re, Vec uStarLocal,
                                       Vec pressureOldLocal = nullptr);

// Assembles the full momentum predictor RHS:
// rho_face/dt*u_n - H_AB2 + (1/(2Re))*L_eta(u_n) + force_mid + body_force,
// with optional -grad(p_old) for incremental pressure correction.
void assembleFullMomentumPredictorRHS(const Grid &grid,
                                      const BoundaryConfig &boundary,
                                      Vec rhoCellLocal, Vec etaCellLocal,
                                      Vec unLocal, Vec unm1Local,
                                      Vec forceMidLocal, Vec bodyForceLocal,
                                      double dt, double Re, Vec rhsLocal,
                                      Vec pressureOldLocal = nullptr,
                                      MomentumConvectionScheme
                                          momentumConvectionScheme =
                                              MomentumConvectionScheme::Central);

// Same as assembleFullMomentumPredictorRHS(), retaining the old density-history
// arguments for call-site compatibility. The non-conservative Ding form uses
// rhoCellLocal for the RHS mass and for rho (u dot grad)u.
void assembleFullMomentumPredictorRHSWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec rhsLocal, Vec pressureOldLocal = nullptr,
    MomentumConvectionScheme momentumConvectionScheme =
        MomentumConvectionScheme::Central);

// Solves the momentum predictor with explicit AB2 convection. The implicit
// matrix is the same as the Stokes predictor matrix.
MomentumSolveInfo solveFullMomentumPredictor(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec unm1Local, Vec forceMidLocal,
    Vec bodyForceLocal, double dt, double Re, Vec uStarLocal,
    Vec pressureOldLocal = nullptr,
    MomentumConvectionScheme momentumConvectionScheme =
        MomentumConvectionScheme::Central);

// Variable-density CHNS variant. Density-history arguments are retained for
// compatibility; the only supported Ding form uses rhoCellLocal in both the
// implicit mass term and explicit rho (u dot grad)u.
MomentumSolveInfo solveFullMomentumPredictorWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec uStarLocal, Vec pressureOldLocal = nullptr,
    MomentumConvectionScheme momentumConvectionScheme =
        MomentumConvectionScheme::Central);

PetscInt stokesVelocityDofCount(const Grid &grid);

} // namespace ding2007
