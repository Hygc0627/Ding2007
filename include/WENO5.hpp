#pragma once

#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

constexpr double epsilon_weno = 1.0e-12;

// Reconstructs the left/upwind state at face i+1/2 from
// q[i-2], q[i-1], q[i], q[i+1], q[i+2] using WENO5-JS.
double weno5LeftFace(double qm2, double qm1, double q0, double qp1,
                     double qp2);

// Reconstructs the right/upwind state at face i+1/2 from
// q[i-1], q[i], q[i+1], q[i+2], q[i+3] using WENO5-JS.
double weno5RightFace(double qm1, double q0, double qp1, double qp2,
                      double qp3);

// Computes conservative phase fluxes Fx = u*Cface and Fy = v*Cface with
// WENO5-JS upwinding. CLocal is a scalar-layout Vec with WENO-ready physical
// ghost cells already filled. velocityLocal, fluxXLocal, and fluxYLocal use the
// velocity-layout Vec; fluxX stores x-face fluxes, fluxY stores y-face fluxes.
// For nonperiodic wall boundaries, call imposeNoPenetrationPhaseFlux() after
// this function to set wall-normal phase fluxes.
void computePhaseFluxWENO5(const Grid &grid, Vec CLocal, Vec velocityLocal,
                           Vec fluxXLocal, Vec fluxYLocal);

// Applies div(F) from phase fluxes to cell centers. fluxXLocal and fluxYLocal
// use the velocity-layout Vec. divFluxLocal uses the scalar-layout Vec.
void divergencePhaseFlux(const Grid &grid, Vec fluxXLocal, Vec fluxYLocal,
                         Vec divFluxLocal);

} // namespace ding2007
