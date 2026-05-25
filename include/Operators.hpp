#pragma once

#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

// Applies grad_x from cell centers to x-faces. Output lives in the x-face
// locations of a velocity-layout Vec.
void gradientCellToXFace(const Grid &grid, Vec phiLocal, Vec gradxLocal);

// Applies grad_y from cell centers to y-faces. Output lives in the y-face
// locations of a velocity-layout Vec.
void gradientCellToYFace(const Grid &grid, Vec phiLocal, Vec gradyLocal);

// Applies divergence from face-centered velocity data to cell centers. Input
// uses the velocity-layout Vec: u on x-faces, v on y-faces. Output lives at
// cell centers.
void divergenceFaceToCell(const Grid &grid, Vec velocityLocal, Vec divLocal);

// Applies the second-order central cell-centered Laplacian. Input ghost cells
// must already be filled consistently with the desired scalar boundary
// condition. Output lives at cell centers.
void laplacianCell(const Grid &grid, Vec phiLocal, Vec lapLocal);

// Applies the discrete biharmonic operator L(L(phi)). Input ghost cells must
// already be filled consistently with the desired scalar boundary condition.
// Output lives at cell centers.
void biharmonicCell(const Grid &grid, Vec phiLocal, Vec bihLocal);

// Averages cell-centered data to x-faces. Output lives in x-face locations of a
// velocity-layout Vec.
void averageCellToXFace(const Grid &grid, Vec phiLocal, Vec phixLocal);

// Averages cell-centered data to y-faces. Output lives in y-face locations of a
// velocity-layout Vec.
void averageCellToYFace(const Grid &grid, Vec phiLocal, Vec phiyLocal);

} // namespace ding2007
