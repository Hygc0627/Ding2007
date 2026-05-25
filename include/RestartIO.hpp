#pragma once

#include "CHNSTimeStepper.hpp"
#include "Grid.hpp"

#include <string>

namespace ding2007 {

struct RestartMetadata {
  int step = 0;
  double time = 0.0;
  double dt_current = 0.0;
  PetscInt nx = 0;
  PetscInt ny = 0;
  double Lx = 0.0;
  double Ly = 0.0;
  double Re = 0.0;
  double Pe = 0.0;
  double Cn = 0.0;
  double rhoRatio = 0.0;
  double muRatio = 0.0;
  double surfaceTensionScale = 1.0;
  SurfaceTensionTimeCentering surfaceTensionTimeCentering =
      SurfaceTensionTimeCentering::EndpointAverage;
  MomentumConvectionScheme momentumConvectionScheme =
      MomentumConvectionScheme::Central;
  bool enableProfilePreservation = false;
  double profilePreservationDtauFactor = 0.01;
  double profilePreservationTolerance = 1.0;
  int profilePreservationMaxIterations = 5;
  double profilePreservationZeta = 1.0e-16;
  std::string boundaryMode;
  bool firstStep = false;
};

void writeCheckpoint(const Grid &grid, const CHNSParams &params,
                     const CHNSState &state, int step, double time,
                     const std::string &dir);

void readCheckpoint(const Grid &grid, CHNSParams &params, CHNSState &state,
                    int &step, double &time, const std::string &dir);

RestartMetadata readCheckpointMetadata(const std::string &dir);

void validateCheckpointCompatibility(const Grid &grid, const CHNSParams &params,
                                     const RestartMetadata &metadata);

} // namespace ding2007
