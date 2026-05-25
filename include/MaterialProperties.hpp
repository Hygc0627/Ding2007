#pragma once

#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

// Computes rho(C) = C + (1-C) * rhoRatio at cell centers.
void computeDensityCell(const Grid &grid, Vec CLocal, double rhoRatio,
                        Vec rhoLocal);

// Computes eta(C) = C + (1-C) * muRatio at cell centers.
void computeViscosityCell(const Grid &grid, Vec CLocal, double muRatio,
                          Vec etaLocal);

// Computes beta = 1/rho at cell centers.
void computeBetaCell(const Grid &grid, Vec rhoLocal, Vec betaLocal);

// Computes the phase field used on the staggered momentum/projection time
// level. In the current CHNS splitting this is the updated C_np1 field.
void computeMidC(const Grid &grid, Vec CnLocal, Vec Cnp1Local, Vec CmidLocal);

// Computes arithmetic x-face density averages. Output lives in the x-face
// locations of a velocity-layout Vec.
void computeDensityXFace(const Grid &grid, Vec rhoCellLocal, Vec rhoXLocal);

// Computes arithmetic y-face density averages. Output lives in the y-face
// locations of a velocity-layout Vec.
void computeDensityYFace(const Grid &grid, Vec rhoCellLocal, Vec rhoYLocal);

// Computes beta_x = 1 / rho_x at x-faces. Output lives in the x-face locations
// of a velocity-layout Vec.
void computeBetaXFace(const Grid &grid, Vec rhoCellLocal, Vec betaXLocal);

// Computes beta_y = 1 / rho_y at y-faces. Output lives in the y-face locations
// of a velocity-layout Vec.
void computeBetaYFace(const Grid &grid, Vec rhoCellLocal, Vec betaYLocal);

// Computes arithmetic x-face viscosity averages. Output lives in the x-face
// locations of a velocity-layout Vec.
void computeViscosityXFace(const Grid &grid, Vec etaCellLocal, Vec etaXLocal);

// Computes arithmetic y-face viscosity averages. Output lives in the y-face
// locations of a velocity-layout Vec.
void computeViscosityYFace(const Grid &grid, Vec etaCellLocal, Vec etaYLocal);

// Computes eta at cell corners by four-cell arithmetic averaging. etaCornerLocal
// uses the scalar-layout Vec; entry (i,j) represents the geometric point
// (i+1/2,j+1/2).
void computeViscosityCorner(const Grid &grid, Vec etaCellLocal,
                            Vec etaCornerLocal);

} // namespace ding2007
