#include "Grid.hpp"
#include "TimeStepControl.hpp"

#include <petscsys.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed");
  }
}

void expect(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expectNear(double actual, double expected, double tolerance,
                const char *message) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << message << ": actual=" << actual << " expected=" << expected
              << " tolerance=" << tolerance << '\n';
    throw std::runtime_error(message);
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

void writeAt(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  values[localIndex(dm, i, j, location)] = value;
}

void writeU(DM dm, PetscScalar *values, PetscInt face_i, PetscInt j,
            PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, values, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, values, face_i - 1, j, DMSTAG_RIGHT, value);
}

void writeV(DM dm, PetscScalar *values, PetscInt i, PetscInt face_j,
            PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, values, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, values, i, face_j - 1, DMSTAG_UP, value);
}

ding2007::Grid makeGrid(PetscInt nx, PetscInt ny = 0) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny > 0 ? ny : nx;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::Periodic;
  return ding2007::Grid(config);
}

void fillConstantVelocity(const ding2007::Grid &grid, Vec velocity, double U,
                          double V) {
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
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

void testZeroVelocity() {
  ding2007::Grid grid = makeGrid(64);
  Vec velocity = grid.createVelocityLocal();
  fillConstantVelocity(grid, velocity, 0.0, 0.0);
  const double dt = ding2007::computeConvectiveDt(grid, velocity, 0.25, 7.0);
  expectNear(dt, 7.0, 1.0e-14, "zero velocity dt should return dt_max");
  const ding2007::VelocityBounds bounds =
      ding2007::computeMaxVelocity(grid, velocity);
  expectNear(bounds.max_abs_u, 0.0, 1.0e-14, "zero max u");
  expectNear(bounds.max_abs_v, 0.0, 1.0e-14, "zero max v");
  VecDestroy(&velocity);
}

void testConstantVelocity() {
  ding2007::Grid grid = makeGrid(64);
  Vec velocity = grid.createVelocityLocal();
  fillConstantVelocity(grid, velocity, 1.0, 0.0);
  const double expected = 0.25 * grid.config().dx;
  const double actual =
      ding2007::computeConvectiveDt(grid, velocity, 0.25, 1.0);
  expectNear(actual, expected, 1.0e-14, "constant velocity advective dt");
  VecDestroy(&velocity);
}

void testTwoComponentVelocity() {
  ding2007::Grid grid = makeGrid(64);
  Vec velocity = grid.createVelocityLocal();
  fillConstantVelocity(grid, velocity, 1.0, 2.0);
  const double expected =
      0.25 / (1.0 / grid.config().dx + 2.0 / grid.config().dy);
  const double actual =
      ding2007::computeConvectiveDt(grid, velocity, 0.25, 1.0);
  expectNear(actual, expected, 1.0e-14, "two-component advective dt");
  const ding2007::TimeStepDiagnostics diag =
      ding2007::computeFixedDtDiagnostics(grid, velocity, actual, 0.25, 100.0,
                                          0.25);
  expectNear(diag.cfl_sum, 0.25, 1.0e-14, "CFL sum diagnostic");
  VecDestroy(&velocity);
}

void testCHDt() {
  const double dt = ding2007::computeCHExplicitResidualDt(20.0, 0.125, 0.3);
  expectNear(dt, 0.3 * 20.0 * 0.125 * 0.125, 1.0e-14, "CH residual dt");
}

void testGrowthLimiter() {
  ding2007::Grid grid = makeGrid(64);
  Vec velocity = grid.createVelocityLocal();
  fillConstantVelocity(grid, velocity, 0.0, 0.0);
  ding2007::TimeStepLimits limits;
  limits.dt_user = 1.0;
  limits.dt_max = 1.0;
  limits.dt_min = 1.0e-12;
  limits.dt_previous = 1.0e-3;
  limits.dt_growth = 1.2;
  limits.cfl = 0.25;
  limits.ch_cfl = 1.0;
  limits.Pe = 1.0e6;
  const ding2007::TimeStepDiagnostics diag =
      ding2007::computeStableDt(grid, velocity, limits);
  expectNear(diag.dt_current, 1.2e-3, 1.0e-15, "growth limiter dt");
  VecDestroy(&velocity);
}

void testDriverRejectsAdaptiveDt() {
  const std::string dir = "Testing/timestep_control_driver_adaptive_disabled";
  std::filesystem::create_directories("Testing");
  std::filesystem::create_directories(dir);
  const std::string log_path = dir + "/run.log";
  const std::string command =
      "./ding2007_solver -chns_nx 6 -chns_ny 6 -chns_steps 2 "
      "-chns_adaptive_dt true -chns_output_interval 1 "
      "-chns_output_dir " +
      dir +
      " -chns_initial smooth -chns_velocity constant -chns_velocity_U 1.0 "
      "-chns_velocity_V 0.0 -chns_surface_tension false -chns_dt 1.0e-2 "
      "-chns_Re 10.0 -chns_Pe 20.0 -chns_cfl 0.25 -chns_ch_cfl 0.25 > " +
      log_path + " 2>&1";
  const int status = std::system(command.c_str());
  expect(status != 0, "adaptive driver command unexpectedly succeeded");

  std::ifstream log(log_path);
  expect(static_cast<bool>(log), "failed to open adaptive rejection log");
  const std::string output((std::istreambuf_iterator<char>(log)),
                           std::istreambuf_iterator<char>());
  expect(output.find("-chns_adaptive_dt is disabled") != std::string::npos,
         "adaptive rejection message was not clear");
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
      throw std::runtime_error("test_timestep_control requires one MPI rank");
    }

    testZeroVelocity();
    testConstantVelocity();
    testTwoComponentVelocity();
    testCHDt();
    testGrowthLimiter();
    testDriverRejectsAdaptiveDt();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_timestep_control failure: " << ex.what() << '\n';
    return 1;
  }
  PetscFinalize();
  return 0;
}
