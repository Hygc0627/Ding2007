#include "Boundary.hpp"
#include "CHNSTimeStepper.hpp"
#include "Grid.hpp"
#include "InterfaceBenchmarks.hpp"
#include "MaterialProperties.hpp"
#include "RestartIO.hpp"
#include "SurfaceTension.hpp"
#include "TimeStepControl.hpp"
#include "VTKOutput.hpp"

#include <petscsys.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                             std::to_string(ierr));
  }
}

PetscInt localIndex(DM dm, PetscInt i, PetscInt j,
                    DMStagStencilLocation location) {
  DMStagStencil stencil{};
  stencil.i = i;
  stencil.j = j;
  stencil.k = 0;
  stencil.loc = location;
  stencil.c = 0;
  PetscInt index = -1;
  checkPetsc(DMStagStencilToIndexLocal(dm, 2, 1, &stencil, &index),
             "DMStagStencilToIndexLocal");
  return index;
}

PetscScalar readAt(DM dm, const PetscScalar *values, PetscInt i, PetscInt j,
                   DMStagStencilLocation location) {
  return values[localIndex(dm, i, j, location)];
}

void writeAt(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  values[localIndex(dm, i, j, location)] = value;
}

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i, PetscInt j) {
  return readAt(dm, values, i, j, DMSTAG_ELEMENT);
}

void writeCell(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
               PetscScalar value) {
  writeAt(dm, values, i, j, DMSTAG_ELEMENT, value);
}

PetscScalar readU(DM dm, const PetscScalar *values, PetscInt face_i,
                  PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, values, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, values, face_i - 1, j, DMSTAG_RIGHT);
}

void writeU(DM dm, PetscScalar *values, PetscInt face_i, PetscInt j,
            PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, values, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, values, face_i - 1, j, DMSTAG_RIGHT, value);
}

PetscScalar readV(DM dm, const PetscScalar *values, PetscInt i,
                  PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, values, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, values, i, face_j - 1, DMSTAG_UP);
}

void writeV(DM dm, PetscScalar *values, PetscInt i, PetscInt face_j,
            PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, values, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, values, i, face_j - 1, DMSTAG_UP, value);
}

struct DriverOptions {
  PetscInt nx = 32;
  PetscInt ny = 32;
  double Lx = 1.0;
  double Ly = 1.0;
  PetscInt nghost = 3;
  int steps = 5;
  int output_interval = 1;
  std::string output_dir = "artifacts/chns_solver";
  std::string output_format = "csv";
  bool write_vtk = false;
  std::string vtk_prefix = "chns";
  std::string boundary = "periodic";
  std::string initial = "droplet";
  std::string velocity = "zero";
  double constant_C = 0.5;
  double droplet_cx = 0.5;
  double droplet_cy = 0.5;
  double droplet_radius = 0.15;
  double stripe_y0 = 0.5;
  double initial_amplitude = 0.04;
  double initial_wavenumber = 1.0;
  double velocity_U = 0.0;
  double velocity_V = 0.0;
  double couette_wall_U = 0.5;
  double rotation_omega = 2.0 * pi;
  double body_force_U = 0.0;
  double body_force_V = 0.0;
  int restart_write_interval = 0;
  std::string restart_dir;
  std::string restart_from;
  bool restart_overwrite = false;
  int restart_keep_last = 0;
  bool adaptive_dt = false;
  double cfl = 0.25;
  double ch_cfl = 0.25;
  double dt_min = 1.0e-12;
  double dt_max = 1.0e-4;
  double dt_growth = 1.2;
  bool print_timestep = true;
  bool profile_timing = false;
  ding2007::CHNSParams params;
};

bool getBoolOption(const char *name, bool default_value) {
  PetscBool value = default_value ? PETSC_TRUE : PETSC_FALSE;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetBool(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetBool");
  return value == PETSC_TRUE;
}

int getIntOption(const char *name, int default_value) {
  PetscInt value = default_value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetInt(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetInt");
  return static_cast<int>(value);
}

PetscInt getPetscIntOption(const char *name, PetscInt default_value) {
  PetscInt value = default_value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetInt(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetInt");
  return value;
}

double getRealOption(const char *name, double default_value) {
  PetscReal value = default_value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetReal(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetReal");
  return static_cast<double>(value);
}

bool getRealOptionIfSet(const char *name, double &value) {
  PetscReal petsc_value = value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetReal(nullptr, nullptr, name, &petsc_value, &set),
             "PetscOptionsGetReal");
  if (set == PETSC_TRUE) {
    value = static_cast<double>(petsc_value);
    return true;
  }
  return false;
}

std::string getStringOption(const char *name, const std::string &default_value) {
  char buffer[256];
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetString(nullptr, nullptr, name, buffer,
                                   sizeof(buffer), &set),
             "PetscOptionsGetString");
  return set == PETSC_TRUE ? std::string(buffer) : default_value;
}

const char *surfaceTensionTimeCenteringName(
    ding2007::SurfaceTensionTimeCentering mode) {
  switch (mode) {
  case ding2007::SurfaceTensionTimeCentering::EndpointAverage:
    return "endpoint_average";
  case ding2007::SurfaceTensionTimeCentering::MidpointPhase:
    return "midpoint_phase";
  }
  return "unknown";
}

const char *
momentumConvectionSchemeName(ding2007::MomentumConvectionScheme scheme) {
  switch (scheme) {
  case ding2007::MomentumConvectionScheme::Central:
    return "central";
  case ding2007::MomentumConvectionScheme::WENO5:
    return "weno5";
  case ding2007::MomentumConvectionScheme::QUICK1:
    return "quick1";
  }
  return "unknown";
}

ding2007::SurfaceTensionTimeCentering
parseSurfaceTensionTimeCentering(const std::string &value) {
  if (value == "endpoint_average" || value == "endpoint") {
    return ding2007::SurfaceTensionTimeCentering::EndpointAverage;
  }
  if (value == "midpoint_phase" || value == "midpoint") {
    return ding2007::SurfaceTensionTimeCentering::MidpointPhase;
  }
  throw std::invalid_argument(
      "-chns_surface_tension_time_centering must be 'endpoint_average' or "
      "'midpoint_phase'");
}

void validateMomentumFormOption(const std::string &value) {
  if (value == "nonconservative" || value == "non_conservative" ||
      value == "advective" || value == "ding") {
    return;
  }
  throw std::invalid_argument(
      "-chns_momentum_form only supports 'nonconservative'; the conservative "
      "momentum form has been removed");
}

ding2007::MomentumConvectionScheme
parseMomentumConvectionScheme(const std::string &value) {
  if (value == "central" || value == "centered" || value == "center") {
    return ding2007::MomentumConvectionScheme::Central;
  }
  if (value == "weno5" || value == "weno" || value == "weno5_js") {
    return ding2007::MomentumConvectionScheme::WENO5;
  }
  if (value == "quick1" || value == "quick") {
    return ding2007::MomentumConvectionScheme::QUICK1;
  }
  throw std::invalid_argument(
      "-chns_momentum_convection_scheme must be 'central', 'weno5', or "
      "'quick1'");
}

void validateBodyForceMode(const std::string &value) {
  if (value == "density" || value == "density_weighted" ||
      value == "rho") {
    return;
  }
  throw std::invalid_argument(
      "-chns_body_force_mode only supports 'density'; gravity is rho*g/Fr");
}

DriverOptions parseOptions() {
  DriverOptions options;
  options.params.dt = 1.0e-4;
  options.params.Re = 10.0;
  options.params.Pe = 100.0;
  options.params.Cn = 0.03;
  options.params.rhoRatio = 1.0;
  options.params.muRatio = 1.0;
  options.params.firstStep = true;
  options.params.enableSurfaceTension = true;
  options.params.enableBodyForce = false;

  options.nx = getPetscIntOption("-chns_nx", options.nx);
  options.ny = getPetscIntOption("-chns_ny", options.ny);
  options.Lx = getRealOption("-chns_Lx", options.Lx);
  options.Ly = getRealOption("-chns_Ly", options.Ly);
  options.nghost = getPetscIntOption("-chns_nghost", options.nghost);
  options.steps = getIntOption("-chns_steps", options.steps);
  options.output_interval =
      getIntOption("-chns_output_interval", options.output_interval);
  options.output_dir = getStringOption("-chns_output_dir", options.output_dir);
  options.output_format =
      getStringOption("-chns_output_format", options.output_format);
  options.write_vtk = getBoolOption("-chns_write_vtk", options.write_vtk);
  options.vtk_prefix = getStringOption("-chns_vtk_prefix", options.vtk_prefix);
  options.boundary = getStringOption("-chns_boundary", options.boundary);
  options.initial = getStringOption("-chns_initial", options.initial);
  options.velocity = getStringOption("-chns_velocity", options.velocity);
  options.constant_C = getRealOption("-chns_constant_C", options.constant_C);
  options.droplet_cx = getRealOption("-chns_droplet_cx", options.droplet_cx);
  options.droplet_cy = getRealOption("-chns_droplet_cy", options.droplet_cy);
  options.droplet_radius =
      getRealOption("-chns_droplet_radius", options.droplet_radius);
  options.stripe_y0 = getRealOption("-chns_stripe_y0", options.stripe_y0);
  options.initial_amplitude =
      getRealOption("-chns_initial_amplitude", options.initial_amplitude);
  options.initial_wavenumber =
      getRealOption("-chns_initial_wavenumber", options.initial_wavenumber);
  options.velocity_U = getRealOption("-chns_velocity_U", options.velocity_U);
  options.velocity_V = getRealOption("-chns_velocity_V", options.velocity_V);
  options.couette_wall_U =
      getRealOption("-chns_couette_wall_U", options.couette_wall_U);
  options.rotation_omega =
      getRealOption("-chns_rotation_omega", options.rotation_omega);
  options.body_force_U = getRealOption("-chns_body_force_U", options.body_force_U);
  options.body_force_V = getRealOption("-chns_body_force_V", options.body_force_V);
  options.restart_write_interval =
      getIntOption("-chns_restart_write_interval",
                   options.restart_write_interval);
  options.restart_dir =
      getStringOption("-chns_restart_dir", options.restart_dir);
  options.restart_from =
      getStringOption("-chns_restart_from", options.restart_from);
  options.restart_overwrite =
      getBoolOption("-chns_restart_overwrite", options.restart_overwrite);
  options.restart_keep_last =
      getIntOption("-chns_restart_keep_last", options.restart_keep_last);
  options.params.dt = getRealOption("-chns_dt", options.params.dt);
  options.dt_max = options.params.dt;
  options.params.Re = getRealOption("-chns_Re", options.params.Re);
  options.params.Pe = getRealOption("-chns_Pe", options.params.Pe);
  options.params.Cn = getRealOption("-chns_Cn", options.params.Cn);
  options.params.rhoRatio =
      getRealOption("-chns_rho_ratio", options.params.rhoRatio);
  options.params.muRatio =
      getRealOption("-chns_mu_ratio", options.params.muRatio);
  options.params.enableSurfaceTension =
      getBoolOption("-chns_surface_tension", options.params.enableSurfaceTension);
  options.params.surfaceTensionTimeCentering =
      parseSurfaceTensionTimeCentering(getStringOption(
          "-chns_surface_tension_time_centering",
          surfaceTensionTimeCenteringName(
              options.params.surfaceTensionTimeCentering)));
  std::string momentum_form =
      getStringOption("-chns_momentum_form", "nonconservative");
  momentum_form =
      getStringOption("-chns_momentum_convection_form", momentum_form);
  validateMomentumFormOption(momentum_form);
  std::string momentum_scheme = getStringOption(
      "-chns_momentum_convection_scheme",
      momentumConvectionSchemeName(options.params.momentumConvectionScheme));
  momentum_scheme =
      getStringOption("-chns_momentum_scheme", momentum_scheme);
  options.params.momentumConvectionScheme =
      parseMomentumConvectionScheme(momentum_scheme);
  options.params.enableProfilePreservation =
      getBoolOption("-chns_profile_preservation",
                    options.params.enableProfilePreservation);
  options.params.profilePreservationDtauFactor = getRealOption(
      "-chns_profile_dtau_factor",
      options.params.profilePreservationDtauFactor);
  options.params.profilePreservationTolerance = getRealOption(
      "-chns_profile_tolerance",
      options.params.profilePreservationTolerance);
  options.params.profilePreservationMaxIterations = getIntOption(
      "-chns_profile_max_iterations",
      options.params.profilePreservationMaxIterations);
  options.params.profilePreservationZeta = getRealOption(
      "-chns_profile_zeta", options.params.profilePreservationZeta);
  options.params.surfaceTensionScale = getRealOption(
      "-chns_surface_tension_scale", options.params.surfaceTensionScale);
  double capillary_number = 0.0;
  if (getRealOptionIfSet("-chns_Ca", capillary_number)) {
    if (capillary_number <= 0.0) {
      throw std::invalid_argument("-chns_Ca must be positive");
    }
    if (options.params.Cn <= 0.0) {
      throw std::invalid_argument("-chns_Cn must be positive when -chns_Ca is set");
    }
    options.params.surfaceTensionScale =
        (6.0 * std::sqrt(2.0) / options.params.Cn) /
        (options.params.Re * capillary_number);
  }
  options.params.enableBodyForce =
      getBoolOption("-chns_body_force", options.params.enableBodyForce);
  validateBodyForceMode(getStringOption("-chns_body_force_mode", "density"));
  options.params.bodyForceFr =
      getRealOption("-chns_Fr", options.params.bodyForceFr);
  options.params.bodyForceFr =
      getRealOption("-chns_body_force_Fr", options.params.bodyForceFr);
  if (options.params.bodyForceFr <= 0.0) {
    throw std::invalid_argument("-chns_Fr must be positive");
  }
  options.params.bodyForceU = options.body_force_U;
  options.params.bodyForceV = options.body_force_V;
  options.adaptive_dt = getBoolOption("-chns_adaptive_dt", options.adaptive_dt);
  options.cfl = getRealOption("-chns_cfl", options.cfl);
  options.ch_cfl = getRealOption("-chns_ch_cfl", options.ch_cfl);
  options.dt_min = getRealOption("-chns_dt_min", options.dt_min);
  options.dt_max = getRealOption("-chns_dt_max", options.dt_max);
  options.dt_growth = getRealOption("-chns_dt_growth", options.dt_growth);
  options.print_timestep =
      getBoolOption("-chns_print_timestep", options.print_timestep);
  options.profile_timing =
      getBoolOption("-chns_profile_timing", options.profile_timing);

  if (options.steps < 0) {
    throw std::invalid_argument("-chns_steps must be nonnegative");
  }
  if (options.output_interval <= 0) {
    throw std::invalid_argument("-chns_output_interval must be positive");
  }
  if (options.restart_write_interval < 0 || options.restart_keep_last < 0) {
    throw std::invalid_argument(
        "-chns_restart_write_interval and -chns_restart_keep_last must be nonnegative");
  }
  if (options.output_format != "csv" && options.output_format != "vtk" &&
      options.output_format != "both") {
    throw std::invalid_argument(
        "-chns_output_format must be 'csv', 'vtk', or 'both'");
  }
  if (options.params.dt <= 0.0 || options.dt_min <= 0.0 ||
      options.dt_max <= 0.0 || options.dt_growth <= 0.0 ||
      options.cfl <= 0.0 || options.ch_cfl <= 0.0) {
    throw std::invalid_argument(
        "timestep options must be positive: dt, dt_min, dt_max, dt_growth, cfl, ch_cfl");
  }
  if (options.adaptive_dt) {
    throw std::invalid_argument(
        "-chns_adaptive_dt is disabled because the current CH BDF2/AB2 update "
        "assumes a constant dt. Use a fixed -chns_dt, or run "
        "benchmarks/scan_stable_dt.py to choose one for a case.");
  }
  if (options.dt_min > options.dt_max) {
    throw std::invalid_argument("-chns_dt_min must be <= -chns_dt_max");
  }
  if (options.params.profilePreservationDtauFactor <= 0.0 ||
      options.params.profilePreservationTolerance < 0.0 ||
      options.params.profilePreservationMaxIterations < 0 ||
      options.params.profilePreservationZeta <= 0.0 ||
      options.params.profilePreservationZeta >= 0.5) {
    throw std::invalid_argument(
        "profile-preservation options require dtau_factor > 0, tolerance >= 0, "
        "max_iterations >= 0, and 0 < zeta < 0.5");
  }
  if (options.restart_dir.empty()) {
    options.restart_dir = options.output_dir + "/restart";
  }
  options.params.boundaryMode = options.boundary;
  return options;
}

ding2007::GridConfig makeGridConfig(const DriverOptions &options) {
  ding2007::GridConfig config;
  config.nx = options.nx;
  config.ny = options.ny;
  config.Lx = options.Lx;
  config.Ly = options.Ly;
  config.nghost = options.nghost;
  if (options.boundary == "periodic") {
    config.x_boundary = ding2007::BoundaryType::Periodic;
    config.y_boundary = ding2007::BoundaryType::Periodic;
  } else if (options.boundary == "wall") {
    config.x_boundary = ding2007::BoundaryType::FreeSlipWall;
    config.y_boundary = ding2007::BoundaryType::FreeSlipWall;
  } else if (options.boundary == "couette") {
    config.x_boundary = ding2007::BoundaryType::Periodic;
    config.y_boundary = ding2007::BoundaryType::FreeSlipWall;
  } else {
    throw std::invalid_argument(
        "-chns_boundary must be 'periodic', 'wall', or 'couette'");
  }
  return config;
}

ding2007::BoundaryConfig makeBoundary(const DriverOptions &options) {
  ding2007::BoundaryConfig boundary;
  if (options.boundary == "periodic") {
    boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
    boundary.scalarRight = ding2007::ScalarBCType::Periodic;
    boundary.scalarBottom = ding2007::ScalarBCType::Periodic;
    boundary.scalarTop = ding2007::ScalarBCType::Periodic;
    boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
    boundary.velocityRight = ding2007::VelocityBCType::Periodic;
    boundary.velocityBottom = ding2007::VelocityBCType::Periodic;
    boundary.velocityTop = ding2007::VelocityBCType::Periodic;
  } else if (options.boundary == "wall") {
    boundary.scalarLeft = ding2007::ScalarBCType::NeumannZero;
    boundary.scalarRight = ding2007::ScalarBCType::NeumannZero;
    boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
    boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
    boundary.velocityLeft = ding2007::VelocityBCType::FreeSlipNoPenetration;
    boundary.velocityRight = ding2007::VelocityBCType::FreeSlipNoPenetration;
    boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
    boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  } else {
    boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
    boundary.scalarRight = ding2007::ScalarBCType::Periodic;
    boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
    boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
    boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
    boundary.velocityRight = ding2007::VelocityBCType::Periodic;
    boundary.velocityBottom = ding2007::VelocityBCType::NoSlipNoPenetration;
    boundary.velocityTop = ding2007::VelocityBCType::NoSlipNoPenetration;
    boundary.wallVelocityUBottom = -options.couette_wall_U;
    boundary.wallVelocityUTop = options.couette_wall_U;
  }
  return boundary;
}

void fillConstantCell(const ding2007::Grid &grid, Vec C, double value) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(dm, values, i, j, value);
    }
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void fillSmoothCell(const ding2007::Grid &grid, Vec C, double amplitude) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      writeCell(dm, values, i, j,
                0.5 + amplitude * std::sin(2.0 * pi * x / grid.config().Lx) *
                          std::cos(2.0 * pi * y / grid.config().Ly));
    }
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void initializePhase(const ding2007::Grid &grid, const DriverOptions &options,
                     Vec C) {
  if (options.initial == "constant") {
    fillConstantCell(grid, C, options.constant_C);
  } else if (options.initial == "smooth") {
    fillSmoothCell(grid, C, options.initial_amplitude);
  } else if (options.initial == "droplet") {
    ding2007::initializeTanhCircle(grid, C, options.droplet_cx,
                                   options.droplet_cy, options.droplet_radius,
                                   options.params.Cn, true);
  } else if (options.initial == "stripe") {
    ding2007::initializeTanhStripe(grid, C, options.stripe_y0, options.params.Cn,
                                   true);
  } else if (options.initial == "rayleigh_taylor") {
    ding2007::initializeTanhPerturbedStripe(
        grid, C, options.stripe_y0, options.initial_amplitude,
        options.initial_wavenumber, options.params.Cn, true);
  } else {
    throw std::invalid_argument(
        "-chns_initial must be 'constant', 'smooth', 'droplet', 'stripe', or "
        "'rayleigh_taylor'");
  }
}

void fillUniformVelocity(const ding2007::Grid &grid, Vec velocity, double U,
                         double V) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(dm, values, face_i, j, U);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(dm, values, i, face_j, V);
    }
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

void fillCouetteVelocity(const ding2007::Grid &grid, Vec velocity,
                         double wall_U) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(couette velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(couette velocity)");
  const double gamma = 2.0 * wall_U / grid.config().Ly;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    const double u = gamma * (y - 0.5 * grid.config().Ly);
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(dm, values, face_i, j, u);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(dm, values, i, face_j, 0.0);
    }
  }
  checkPetsc(VecRestoreArray(velocity, &values),
             "VecRestoreArray(couette velocity)");
}

void initializeVelocity(const ding2007::Grid &grid,
                        const DriverOptions &options, Vec velocity) {
  if (options.velocity == "zero") {
    fillUniformVelocity(grid, velocity, 0.0, 0.0);
  } else if (options.velocity == "constant") {
    fillUniformVelocity(grid, velocity, options.velocity_U, options.velocity_V);
  } else if (options.velocity == "rotation") {
    ding2007::setSolidBodyRotationVelocity(grid, velocity, 0.5 * options.Lx,
                                           0.5 * options.Ly,
                                           options.rotation_omega);
  } else if (options.velocity == "couette") {
    fillCouetteVelocity(grid, velocity, options.couette_wall_U);
  } else {
    throw std::invalid_argument(
        "-chns_velocity must be 'zero', 'constant', 'rotation', or 'couette'");
  }
}

void writeScalarCsv(const ding2007::Grid &grid, Vec field,
                    const std::string &path, const std::string &name) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path);
  }
  out << "i,j,x,y," << name << '\n';
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(field, &values), "VecGetArrayRead(scalar)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      out << i << ',' << j << ',' << x << ',' << y << ','
          << PetscRealPart(readCell(dm, values, i, j)) << '\n';
    }
  }
  checkPetsc(VecRestoreArrayRead(field, &values), "VecRestoreArrayRead(scalar)");
}

void writeVelocityCsv(const ding2007::Grid &grid, Vec velocity,
                      const std::string &path) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path);
  }
  out << "component,i,j,x,y,value\n";
  DM dm = grid.velocityDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(velocity, &values), "VecGetArrayRead(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const double x = static_cast<double>(face_i) * grid.config().dx;
      out << "u," << face_i << ',' << j << ',' << x << ',' << y << ','
          << PetscRealPart(readU(dm, values, face_i, j)) << '\n';
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const double y = static_cast<double>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      out << "v," << i << ',' << face_j << ',' << x << ',' << y << ','
          << PetscRealPart(readV(dm, values, i, face_j)) << '\n';
    }
  }
  checkPetsc(VecRestoreArrayRead(velocity, &values),
             "VecRestoreArrayRead(velocity)");
}

std::string stepTag(int step) {
  std::ostringstream stream;
  stream << std::setw(6) << std::setfill('0') << step;
  return stream.str();
}

std::string checkpointDir(const DriverOptions &options, int step) {
  return (std::filesystem::path(options.restart_dir) /
          ("checkpoint_" + stepTag(step)))
      .string();
}

void pruneOldCheckpoints(const DriverOptions &options) {
  if (options.restart_keep_last <= 0) {
    return;
  }
  std::vector<std::filesystem::path> checkpoints;
  if (!std::filesystem::exists(options.restart_dir)) {
    return;
  }
  for (const auto &entry :
       std::filesystem::directory_iterator(options.restart_dir)) {
    if (entry.is_directory() &&
        entry.path().filename().string().find("checkpoint_") == 0) {
      checkpoints.push_back(entry.path());
    }
  }
  std::sort(checkpoints.begin(), checkpoints.end());
  while (static_cast<int>(checkpoints.size()) > options.restart_keep_last) {
    std::filesystem::remove_all(checkpoints.front());
    checkpoints.erase(checkpoints.begin());
  }
}

void maybeWriteCheckpoint(const ding2007::Grid &grid,
                          const DriverOptions &options,
                          ding2007::CHNSState &state, int step,
                          double time) {
  if (options.restart_write_interval <= 0 ||
      step % options.restart_write_interval != 0) {
    return;
  }
  std::filesystem::create_directories(options.restart_dir);
  const std::string dir = checkpointDir(options, step);
  if (std::filesystem::exists(dir) && !options.restart_overwrite) {
    throw std::runtime_error("checkpoint already exists: " + dir +
                             " (use -chns_restart_overwrite true)");
  }
  if (std::filesystem::exists(dir)) {
    std::filesystem::remove_all(dir);
  }
  ding2007::CHNSParams checkpoint_params = options.params;
  checkpoint_params.firstStep = step == 0;
  ding2007::writeCheckpoint(grid, checkpoint_params, state, step, time, dir);
  pruneOldCheckpoints(options);
}

void writeState(const ding2007::Grid &grid, const ding2007::CHNSState &state,
                const std::string &dir, int step) {
  const std::string tag = stepTag(step);
  writeScalarCsv(grid, state.C_n, dir + "/C_" + tag + ".csv", "C");
  writeScalarCsv(grid, state.pressure, dir + "/pressure_" + tag + ".csv",
                 "pressure");
  writeVelocityCsv(grid, state.u_n, dir + "/velocity_" + tag + ".csv");
}

bool wantsCsvOutput(const DriverOptions &options) {
  return options.output_format == "csv" || options.output_format == "both";
}

bool wantsVtkOutput(const DriverOptions &options) {
  return options.write_vtk || options.output_format == "vtk" ||
         options.output_format == "both";
}

void refreshDerivedOutputFields(const ding2007::Grid &grid,
                                const ding2007::BoundaryConfig &boundary,
                                const DriverOptions &options,
                                ding2007::CHNSState &state) {
  ding2007::computeMidC(grid, state.C_n, state.C_n, state.C_mid);
  ding2007::computeDensityCell(grid, state.C_mid, options.params.rhoRatio,
                               state.rho_mid);
  ding2007::computeViscosityCell(grid, state.C_mid, options.params.muRatio,
                                 state.eta_mid);
  ding2007::computeChemicalPotentialForSurfaceTension(
      grid, boundary, state.C_mid, options.params.Cn, state.mu_mid);
}

void writeOutputs(const ding2007::Grid &grid,
                  const ding2007::BoundaryConfig &boundary,
                  const DriverOptions &options, ding2007::CHNSState &state,
                  int step) {
  refreshDerivedOutputFields(grid, boundary, options, state);
  const std::string tag = stepTag(step);
  if (wantsCsvOutput(options)) {
    writeState(grid, state, options.output_dir, step);
  }
  if (wantsVtkOutput(options)) {
    ding2007::writeVTKForCHNSState(
        grid, state, options.output_dir + "/" + options.vtk_prefix + "_" + tag +
                         ".vtk");
  }
}

void writeDiagnosticsHeader(std::ofstream &out) {
  out << "step,time,dt,dt_adv,dt_ch,cfl_sum,cfl_x,cfl_y,"
         "max_abs_u,max_abs_v,max_speed,"
         "mass_before,mass_after,mass_error,min_C,max_C,"
         "max_div_before_projection,max_div_after_projection,"
         "kinetic_energy_before,kinetic_energy_after,"
         "ch_reason,ch_iterations,ch_residual,"
         "momentum_reason,momentum_iterations,momentum_residual,"
         "projection_reason,projection_iterations,projection_residual\n";
}

void writeDiagnosticsRow(std::ofstream &out, int step, double time,
                         const ding2007::TimeStepDiagnostics &dtDiag,
                         const ding2007::CHNSDiagnostics &diag) {
  out << step << ',' << time << ',' << dtDiag.dt_current << ','
      << dtDiag.dt_adv << ',' << dtDiag.dt_ch << ',' << dtDiag.cfl_sum << ','
      << dtDiag.cfl_x << ',' << dtDiag.cfl_y << ','
      << dtDiag.velocity.max_abs_u << ',' << dtDiag.velocity.max_abs_v << ','
      << dtDiag.velocity.max_speed << ','
      << diag.mass_C_before << ','
      << diag.mass_C_after << ',' << diag.mass_error << ',' << diag.min_C << ','
      << diag.max_C << ',' << diag.max_div_u_before_projection << ','
      << diag.max_div_u_after_projection << ',' << diag.kinetic_energy_before
      << ',' << diag.kinetic_energy_after << ','
      << static_cast<int>(diag.ch_ksp_reason) << ',' << diag.ch_iterations << ','
      << diag.ch_residual << ',' << static_cast<int>(diag.momentum_ksp_reason)
      << ',' << diag.momentum_iterations << ',' << diag.momentum_residual << ','
      << static_cast<int>(diag.projection_ksp_reason) << ','
      << diag.projection_iterations << ',' << diag.projection_residual << '\n';
}

void printStepTiming(int step, double main_loop_seconds,
                     double timestep_diagnostics_seconds,
                     double status_output_seconds, double rotate_seconds,
                     double checkpoint_seconds, double field_output_seconds,
                     const ding2007::CHNSDiagnostics &diag) {
  const auto ms = [](double seconds) { return 1000.0 * seconds; };
  const double accounted =
      diag.timing_initial_diagnostics_seconds +
      diag.timing_work_copy_seconds + diag.timing_ch_seconds +
      diag.timing_phase_material_seconds +
      diag.timing_surface_tension_seconds + diag.timing_body_force_seconds +
      diag.timing_kinetic_before_seconds + diag.timing_momentum_seconds +
      diag.timing_divergence_before_seconds + diag.timing_projection_seconds +
      diag.timing_divergence_after_seconds +
      diag.timing_kinetic_after_seconds +
      diag.timing_final_diagnostics_seconds;
  std::cout << std::fixed << std::setprecision(3)
            << "timing step=" << step
            << " main_loop_ms=" << ms(main_loop_seconds)
            << " total_ms=" << ms(diag.timing_total_seconds)
            << " timestep_diag_ms=" << ms(timestep_diagnostics_seconds)
            << " initial_diag_ms="
            << ms(diag.timing_initial_diagnostics_seconds)
            << " copy_ms=" << ms(diag.timing_work_copy_seconds)
            << " ch_ms=" << ms(diag.timing_ch_seconds)
            << " phase_material_ms="
            << ms(diag.timing_phase_material_seconds)
            << " surface_ms=" << ms(diag.timing_surface_tension_seconds)
            << " body_ms=" << ms(diag.timing_body_force_seconds)
            << " ke_before_ms=" << ms(diag.timing_kinetic_before_seconds)
            << " momentum_ms=" << ms(diag.timing_momentum_seconds)
            << " div_before_ms="
            << ms(diag.timing_divergence_before_seconds)
            << " projection_ms=" << ms(diag.timing_projection_seconds)
            << " div_after_ms=" << ms(diag.timing_divergence_after_seconds)
            << " ke_after_ms=" << ms(diag.timing_kinetic_after_seconds)
            << " final_diag_ms="
            << ms(diag.timing_final_diagnostics_seconds)
            << " status_output_ms=" << ms(status_output_seconds)
            << " rotate_ms=" << ms(rotate_seconds)
            << " checkpoint_ms=" << ms(checkpoint_seconds)
            << " field_output_ms=" << ms(field_output_seconds)
            << " unaccounted_ms="
            << ms(diag.timing_total_seconds - accounted) << '\n'
            << std::defaultfloat;
}

void printRunSummary(const DriverOptions &options,
                     const ding2007::GridConfig &config) {
  std::cout << "Ding 2007 CHNS solver\n"
            << "  grid=" << config.nx << "x" << config.ny
            << " L=(" << config.Lx << "," << config.Ly << ")"
            << " dx=" << config.dx << " dy=" << config.dy << '\n'
            << "  steps=" << options.steps << " dt=" << options.params.dt
            << " adaptive_dt=" << (options.adaptive_dt ? "on" : "off")
            << " Re=" << options.params.Re << " Pe=" << options.params.Pe
            << " Cn=" << options.params.Cn << '\n'
            << "  cfl=" << options.cfl << " ch_cfl=" << options.ch_cfl
            << " dt_min=" << options.dt_min << " dt_max=" << options.dt_max
            << " dt_growth=" << options.dt_growth << '\n'
            << "  profile_timing="
            << (options.profile_timing ? "on" : "off") << '\n'
            << "  rhoRatio=" << options.params.rhoRatio
            << " muRatio=" << options.params.muRatio
            << " momentum_form=nonconservative"
            << " momentum_scheme="
            << momentumConvectionSchemeName(
                   options.params.momentumConvectionScheme)
            << " boundary=" << options.boundary
            << " initial=" << options.initial
            << " velocity=" << options.velocity << '\n'
            << "  output_format=" << options.output_format
            << " write_vtk=" << (wantsVtkOutput(options) ? "on" : "off")
            << " vtk_prefix=" << options.vtk_prefix << '\n'
            << "  restart_from="
            << (options.restart_from.empty() ? "<none>" : options.restart_from)
            << " restart_interval=" << options.restart_write_interval
            << " restart_dir=" << options.restart_dir << '\n'
            << "  surface_tension="
            << (options.params.enableSurfaceTension ? "on" : "off")
            << " surface_tension_scale="
            << options.params.surfaceTensionScale
            << " surface_tension_time_centering="
            << surfaceTensionTimeCenteringName(
                   options.params.surfaceTensionTimeCentering)
            << " body_force="
            << (options.params.enableBodyForce ? "on" : "off")
            << " body_force_form=rho*g/Fr"
            << " Fr=" << options.params.bodyForceFr
            << " body_force_vector=(" << options.params.bodyForceU << ","
            << options.params.bodyForceV << ")" << '\n'
            << "  profile_preservation="
            << (options.params.enableProfilePreservation ? "on" : "off")
            << " profile_dtau_factor="
            << options.params.profilePreservationDtauFactor
            << " profile_max_iterations="
            << options.params.profilePreservationMaxIterations
            << " profile_tolerance="
            << options.params.profilePreservationTolerance << '\n'
            << "  output_dir=" << options.output_dir << '\n';
}

} // namespace

int main(int argc, char **argv) {
  PetscErrorCode ierr = PetscInitialize(&argc, &argv, nullptr, nullptr);
  if (ierr != PETSC_SUCCESS) {
    return static_cast<int>(ierr);
  }

  try {
    int mpi_size = 0;
    if (MPI_Comm_size(PETSC_COMM_WORLD, &mpi_size) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_Comm_size failed");
    }
    if (mpi_size != 1) {
      throw std::runtime_error(
          "ding2007_solver is currently single-core only; run with one MPI rank");
    }

    DriverOptions options = parseOptions();
    ding2007::Grid grid(makeGridConfig(options), PETSC_COMM_WORLD);
    const ding2007::GridConfig config = grid.config();
    const ding2007::BoundaryConfig boundary = makeBoundary(options);
    ding2007::validateBoundaryConfig(grid, boundary);

    std::filesystem::create_directories(options.output_dir);
    std::ofstream diagnostics(options.output_dir + "/diagnostics.csv");
    if (!diagnostics) {
      throw std::runtime_error("failed to open diagnostics.csv");
    }
    diagnostics << std::setprecision(17);
    writeDiagnosticsHeader(diagnostics);

    ding2007::CHNSState state;
    ding2007::initializeCHNSState(grid, state);
    checkPetsc(VecSet(state.pressure, 0.0), "VecSet(pressure)");
    int completed_step = 0;
    double time = 0.0;
    const double requested_user_dt = options.params.dt;
    if (!options.restart_from.empty()) {
      ding2007::readCheckpoint(grid, options.params, state, completed_step, time,
                               options.restart_from);
      std::cout << "Restarted from " << options.restart_from
                << " at step=" << completed_step << " time=" << time
                << " dt=" << options.params.dt << '\n';
    } else {
      initializePhase(grid, options, state.C_n);
      checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C history)");
      initializeVelocity(grid, options, state.u_n);
      ding2007::initializeVelocityHistoryForStartup(grid, state);
    }
    if (options.params.bodyForceFr <= 0.0) {
      throw std::invalid_argument("-chns_Fr must be positive");
    }
    fillUniformVelocity(
        grid, state.body_force,
        options.params.enableBodyForce
            ? options.body_force_U / options.params.bodyForceFr
            : 0.0,
        options.params.enableBodyForce
            ? options.body_force_V / options.params.bodyForceFr
            : 0.0);

    printRunSummary(options, config);
    writeOutputs(grid, boundary, options, state, completed_step);

    ding2007::CHNSDiagnostics diag;
    const double user_dt =
        options.adaptive_dt ? requested_user_dt : options.params.dt;
    double previous_dt = options.params.dt;
    for (int local_step = 0; local_step < options.steps; ++local_step) {
      const auto loop_start = std::chrono::steady_clock::now();
      const auto dt_start = loop_start;
      ding2007::TimeStepDiagnostics dt_diag;
      if (options.adaptive_dt) {
        ding2007::TimeStepLimits limits;
        limits.dt_user = user_dt;
        limits.dt_max = options.dt_max;
        limits.dt_min = options.dt_min;
        limits.dt_previous = previous_dt;
        limits.dt_growth = options.dt_growth;
        limits.cfl = options.cfl;
        limits.ch_cfl = options.ch_cfl;
        limits.Pe = options.params.Pe;
        dt_diag = ding2007::computeStableDt(grid, state.u_n, limits);
        options.params.dt = dt_diag.dt_current;
      } else {
        dt_diag = ding2007::computeFixedDtDiagnostics(
            grid, state.u_n, options.params.dt, options.cfl, options.params.Pe,
            options.ch_cfl);
      }
      const auto dt_stop = std::chrono::steady_clock::now();
      const double timestep_diagnostics_seconds =
          std::chrono::duration<double>(dt_stop - dt_start).count();
      options.params.firstStep = completed_step == 0;
      ding2007::stepCHNS(grid, boundary, options.params, state, diag);
      const int output_step = completed_step + 1;
      time += dt_diag.dt_current;
      previous_dt = dt_diag.dt_current;
      const auto status_start = std::chrono::steady_clock::now();
      writeDiagnosticsRow(diagnostics, output_step, time, dt_diag, diag);
      diagnostics.flush();
      std::cout << "step=" << output_step << " time=" << time
                << " dt=" << dt_diag.dt_current
                << " mass_error=" << diag.mass_error
                << " minC=" << diag.min_C << " maxC=" << diag.max_C
                << " div_after=" << diag.max_div_u_after_projection
                << " KE=" << diag.kinetic_energy_after << '\n';
      if (options.print_timestep) {
        std::cout << "  timestep dt_adv=" << dt_diag.dt_adv
                  << " dt_ch=" << dt_diag.dt_ch
                  << " cfl_sum=" << dt_diag.cfl_sum
                  << " cfl_x=" << dt_diag.cfl_x
                  << " cfl_y=" << dt_diag.cfl_y << '\n';
      }
      const auto status_stop = std::chrono::steady_clock::now();
      const double status_output_seconds =
          std::chrono::duration<double>(status_stop - status_start).count();
      const auto rotate_start = std::chrono::steady_clock::now();
      ding2007::rotateCHNSState(grid, state);
      const auto rotate_stop = std::chrono::steady_clock::now();
      const double rotate_seconds =
          std::chrono::duration<double>(rotate_stop - rotate_start).count();
      completed_step = output_step;
      options.params.firstStep = completed_step == 0;
      const auto checkpoint_start = std::chrono::steady_clock::now();
      maybeWriteCheckpoint(grid, options, state, completed_step, time);
      const auto checkpoint_stop = std::chrono::steady_clock::now();
      const double checkpoint_seconds =
          std::chrono::duration<double>(checkpoint_stop - checkpoint_start)
              .count();
      double field_output_seconds = 0.0;
      if (output_step % options.output_interval == 0 ||
          local_step + 1 == options.steps) {
        const auto output_start = std::chrono::steady_clock::now();
        writeOutputs(grid, boundary, options, state, output_step);
        const auto output_stop = std::chrono::steady_clock::now();
        field_output_seconds =
            std::chrono::duration<double>(output_stop - output_start).count();
      }
      if (options.profile_timing) {
        const auto loop_stop = std::chrono::steady_clock::now();
        const double main_loop_seconds =
            std::chrono::duration<double>(loop_stop - loop_start).count();
        printStepTiming(output_step, main_loop_seconds,
                        timestep_diagnostics_seconds, status_output_seconds,
                        rotate_seconds, checkpoint_seconds,
                        field_output_seconds, diag);
      }
    }

    ding2007::destroyCHNSState(state);
  } catch (const std::exception &ex) {
    std::cerr << "ding2007_solver exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
