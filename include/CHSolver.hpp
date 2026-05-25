#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

namespace ding2007 {

struct CHSolveInfo {
  KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
  PetscInt iterations = 0;
  PetscReal residual_norm = 0.0;
};

// Assembles A_ch = 3/(2dt) I - (a1/Pe) L + (a2/Pe) L2 for cell-centered C.
// Periodic and ScalarNeumannZero scalar boundaries are supported. Dirichlet CH
// solves are intentionally not supported in this first-stage Ding 2007 path.
void assembleCHMatrix(const Grid &grid, const BoundaryConfig &boundary,
                      double dt, double Pe, double Cn, Mat A_ch);

// Assembles the first-order startup matrix:
// A_start = 1/dt I - (a1/Pe) L + (a2/Pe) L2.
void assembleCHStartupMatrix(const Grid &grid, const BoundaryConfig &boundary,
                             double dt, double Pe, double Cn, Mat A_start);

// Computes the BDF2 explicit RHS:
// (2*C_n - 0.5*C_nm1)/dt + 2*A(C_n,u_n) - A(C_nm1,u_nm1).
// rhsLocal lives at cell centers in a scalar-layout Vec.
void computeCHRHS(const Grid &grid, const BoundaryConfig &boundary, Vec C_n,
                  Vec C_nm1, Vec u_n, Vec u_nm1, double dt, double Pe,
                  double Cn, Vec rhsLocal);

// Computes first-order startup RHS: C0/dt + A(C0,u0).
void computeCHStartupRHS(const Grid &grid, const BoundaryConfig &boundary,
                         Vec C0, Vec u0, double dt, double Pe, double Cn,
                         Vec rhsLocal);

// Solves one CH-only split semi-implicit step with PETSc KSP. The fixed CH
// matrix/KSP is cached across calls with matching grid, boundary, dt, Pe, and
// Cn. Defaults are KSPCG + PCGAMG with atol=1e-8; command-line options with
// prefix -ch_ may override them.
CHSolveInfo solveCHStep(const Grid &grid, const BoundaryConfig &boundary,
                        Vec C_n, Vec C_nm1, Vec u_n, Vec u_nm1, double dt,
                        double Pe, double Cn, Vec C_np1);

// Solves the first CH step with a first-order semi-implicit startup scheme.
CHSolveInfo solveCHStartupStep(const Grid &grid, const BoundaryConfig &boundary,
                               Vec C0, Vec u0, double dt, double Pe,
                               double Cn, Vec C1);

// Computes sum C_ij dx dy over physical cells.
double computeMass(const Grid &grid, Vec CLocal);

// Legacy BDF2 history helper: copies C0 into C_nm1. Prefer
// solveCHStartupStep() for production CH-only startup.
void initializeFirstStepHistory(const Grid &grid, Vec C0, Vec C_nm1);

} // namespace ding2007
