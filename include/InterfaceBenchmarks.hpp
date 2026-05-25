#pragma once

#include "Boundary.hpp"
#include "CHSolver.hpp"
#include "Grid.hpp"

#include <vector>

namespace ding2007 {

struct CenterOfMass {
  double x = 0.0;
  double y = 0.0;
};

struct InterfaceMetric {
  double max_gradient = 0.0;
  double width_estimate = 0.0;
};

struct CHRunDiagnostics {
  CHSolveInfo last_solve;
  double initial_mass = 0.0;
  double final_mass = 0.0;
  double mass_error = 0.0;
  double min_C = 0.0;
  double max_C = 0.0;
};

void initializeTanhCircle(const Grid &grid, Vec C, double cx, double cy,
                          double radius, double Cn, bool insideIsOne);

void initializeTanhStripe(const Grid &grid, Vec C, double y0, double Cn,
                          bool belowIsOne);

void initializeTanhPerturbedStripe(const Grid &grid, Vec C, double y0,
                                   double amplitude, double wavenumber,
                                   double Cn, bool aboveIsOne);

void setConstantVelocity(const Grid &grid, Vec velocity, double U, double V);

void setSolidBodyRotationVelocity(const Grid &grid, Vec velocity, double cx,
                                  double cy, double omega);

void setVortexInBoxVelocity(const Grid &grid, Vec velocity, double t,
                            double T);

double computeBenchmarkMass(const Grid &grid, Vec C);

CenterOfMass computeCenterOfMass(const Grid &grid, Vec C);

double computeL2Difference(const Grid &grid, Vec A, Vec B);

InterfaceMetric estimateInterfaceThicknessOrGradientMetric(const Grid &grid,
                                                           Vec C);

CHRunDiagnostics runCHOnlySteps(const Grid &grid,
                                const BoundaryConfig &boundary, Vec C,
                                Vec velocity, double dt, double Pe, double Cn,
                                int steps);

CHRunDiagnostics runCHOnlySteps(
    const Grid &grid, const BoundaryConfig &boundary, Vec C, double dt,
    double Pe, double Cn, const std::vector<Vec> &velocity_history);

} // namespace ding2007
