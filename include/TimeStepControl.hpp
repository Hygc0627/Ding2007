#pragma once

#include "Grid.hpp"

#include <petscvec.h>

namespace ding2007 {

struct VelocityBounds {
  double max_abs_u = 0.0;
  double max_abs_v = 0.0;
  double max_speed = 0.0;
};

struct TimeStepLimits {
  double dt_user = 1.0e-4;
  double dt_max = 1.0e-4;
  double dt_min = 1.0e-12;
  double dt_previous = 1.0e-4;
  double dt_growth = 1.2;
  double cfl = 0.25;
  double ch_cfl = 0.25;
  double Pe = 1.0;
};

struct TimeStepDiagnostics {
  double dt_current = 0.0;
  double dt_adv = 0.0;
  double dt_ch = 0.0;
  double cfl_x = 0.0;
  double cfl_y = 0.0;
  double cfl_sum = 0.0;
  VelocityBounds velocity;
};

VelocityBounds computeMaxVelocity(const Grid &grid, Vec velocityLocal);

double computeConvectiveDt(const Grid &grid, Vec velocityLocal, double cfl,
                           double dtMax);

double computeCHExplicitResidualDt(double Pe, double h, double chCfl);

TimeStepDiagnostics computeStableDt(const Grid &grid, Vec velocityLocal,
                                    const TimeStepLimits &limits);

TimeStepDiagnostics computeFixedDtDiagnostics(const Grid &grid,
                                              Vec velocityLocal, double dt,
                                              double cfl, double Pe,
                                              double chCfl);

} // namespace ding2007
