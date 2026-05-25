#pragma once

#include "CHNSTimeStepper.hpp"
#include "Grid.hpp"

#include <petscvec.h>

#include <string>
#include <vector>

namespace ding2007 {

// Legacy ASCII VTK output convention:
// The 2D Cartesian cell-centered fields are written as STRUCTURED_GRID
// POINT_DATA located at cell-center coordinates (i+1/2,j+1/2,0). MAC face
// velocities are averaged to those same cell centers for visualization.
struct CellCenteredVelocity {
  std::vector<double> u;
  std::vector<double> v;
  std::vector<double> speed;
};

CellCenteredVelocity computeCellCenteredVelocity(const Grid &grid,
                                                 Vec velocityFace);

void writeVTKScalarAndVelocity(const Grid &grid, const std::string &filename,
                               Vec C, Vec pressure, Vec rho, Vec eta, Vec mu,
                               Vec velocity, Vec divU);

void writeVTKForCHNSState(const Grid &grid, CHNSState &state,
                          const std::string &filename);

} // namespace ding2007
