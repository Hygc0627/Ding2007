#pragma once

#include "Boundary.hpp"
#include "Grid.hpp"

#include <petscmat.h>
#include <petscvec.h>

namespace ding2007 {

// Applies A(p) = div(beta grad p) at cell centers using arithmetic face
// averages of cell-centered beta. betaCellLocal, pLocal, and ApLocal use the
// scalar DM local layout. Periodic and NeumannZero scalar boundaries are
// supported; Dirichlet pressure boundaries are intentionally not implemented.
void applyVariablePoissonCellBeta(const Grid &grid,
                                  const BoundaryConfig &boundary,
                                  Vec betaCellLocal, Vec pLocal, Vec ApLocal);

// Assembles the same cell-centered operator into a PETSc matrix with row/column
// numbering row = j*nx + i. A must already have size nx*ny by nx*ny.
void assembleVariablePoissonCellBetaMatrix(const Grid &grid,
                                           const BoundaryConfig &boundary,
                                           Vec betaCellLocal, Mat A);

// Applies A(p) = div(beta_face grad p) at cell centers using
// beta_face = 1 / arithmetic_average(rhoCell). This is the pressure projection
// convention in Ding 2007 and matches the velocity correction coefficient.
void applyVariablePoissonCellDensity(const Grid &grid,
                                     const BoundaryConfig &boundary,
                                     Vec rhoCellLocal, Vec pLocal,
                                     Vec ApLocal);

// Assembles the same density-based operator. A must already have size nx*ny by
// nx*ny and uses row/column numbering row = j*nx + i.
void assembleVariablePoissonCellDensityMatrix(const Grid &grid,
                                              const BoundaryConfig &boundary,
                                              Vec rhoCellLocal, Mat A);

// Attaches a constant nullspace for pressure-like operators with only periodic
// and/or NeumannZero scalar boundaries.
void attachConstantNullspaceIfNeeded(Mat A, const BoundaryConfig &boundary);

// Removes the mean over owned physical cells from a scalar DM local-layout Vec.
void removeMean(const Grid &grid, Vec pLocal);

} // namespace ding2007
