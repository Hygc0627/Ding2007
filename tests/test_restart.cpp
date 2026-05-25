#include "Boundary.hpp"
#include "CHNSTimeStepper.hpp"
#include "Grid.hpp"
#include "RestartIO.hpp"

#include <petscsys.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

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

PetscScalar readAt(DM dm, const PetscScalar *values, PetscInt i, PetscInt j,
                   DMStagStencilLocation location) {
  return values[localIndex(dm, i, j, location)];
}

void writeCell(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
               PetscScalar value) {
  writeAt(dm, values, i, j, DMSTAG_ELEMENT, value);
}

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i,
                     PetscInt j) {
  return readAt(dm, values, i, j, DMSTAG_ELEMENT);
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

ding2007::Grid makeGrid(PetscInt n = 6) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::Periodic;
  return ding2007::Grid(config);
}

ding2007::BoundaryConfig periodicBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.scalarBottom = ding2007::ScalarBCType::Periodic;
  boundary.scalarTop = ding2007::ScalarBCType::Periodic;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  boundary.velocityBottom = ding2007::VelocityBCType::Periodic;
  boundary.velocityTop = ding2007::VelocityBCType::Periodic;
  return boundary;
}

ding2007::CHNSParams params() {
  ding2007::CHNSParams p;
  p.dt = 1.0e-4;
  p.Re = 10.0;
  p.Pe = 20.0;
  p.Cn = 0.04;
  p.rhoRatio = 1.0;
  p.muRatio = 1.0;
  p.boundaryMode = "periodic";
  p.enableSurfaceTension = false;
  p.enableBodyForce = false;
  return p;
}

void fillSmoothC(const ding2007::Grid &grid, Vec C, double phase = 0.0) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      writeCell(dm, values, i, j,
                0.5 + 0.04 * std::sin(2.0 * pi * x + phase) *
                          std::cos(2.0 * pi * y));
    }
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void fillVelocity(const ding2007::Grid &grid, Vec velocity, double phase = 0.0) {
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const double x = static_cast<double>(face_i) * grid.config().dx;
      writeU(dm, values, face_i, j,
             0.03 * std::sin(2.0 * pi * x + phase) *
                 std::cos(2.0 * pi * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const double y = static_cast<double>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      writeV(dm, values, i, face_j,
             -0.02 * std::cos(2.0 * pi * x) *
                 std::sin(2.0 * pi * y + phase));
    }
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

double maxVecDiff(Vec a, Vec b) {
  Vec diff = nullptr;
  checkPetsc(VecDuplicate(a, &diff), "VecDuplicate(diff)");
  checkPetsc(VecCopy(a, diff), "VecCopy(diff)");
  checkPetsc(VecAXPY(diff, -1.0, b), "VecAXPY(diff)");
  PetscReal norm = 0.0;
  checkPetsc(VecNorm(diff, NORM_INFINITY, &norm), "VecNorm(diff)");
  checkPetsc(VecDestroy(&diff), "VecDestroy(diff)");
  return norm;
}

void initializeState(const ding2007::Grid &grid, ding2007::CHNSState &state) {
  ding2007::initializeCHNSState(grid, state);
  fillSmoothC(grid, state.C_n);
  checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C history)");
  fillVelocity(grid, state.u_n);
  checkPetsc(VecCopy(state.u_n, state.u_nm1), "VecCopy(u history)");
  checkPetsc(VecSet(state.pressure, 0.0), "VecSet(pressure)");
}

void advanceSteps(const ding2007::Grid &grid,
                  const ding2007::BoundaryConfig &boundary,
                  ding2007::CHNSParams &p, ding2007::CHNSState &state,
                  int &step, double &time, int count) {
  for (int k = 0; k < count; ++k) {
    p.firstStep = step == 0;
    ding2007::CHNSDiagnostics diag;
    ding2007::stepCHNS(grid, boundary, p, state, diag);
    time += p.dt;
    ++step;
    ding2007::rotateCHNSState(grid, state);
    p.firstStep = step == 0;
  }
}

void testRoundtrip() {
  const std::string dir = "Testing/restart_roundtrip/checkpoint_000003";
  std::filesystem::remove_all("Testing/restart_roundtrip");
  ding2007::Grid grid = makeGrid();
  ding2007::CHNSState state;
  initializeState(grid, state);
  fillSmoothC(grid, state.C_nm1, -0.1);
  fillVelocity(grid, state.u_nm1, 0.2);
  fillVelocity(grid, state.u_n, -0.3);
  ding2007::CHNSParams p = params();
  p.dt = 2.0e-4;
  p.firstStep = false;
  p.surfaceTensionTimeCentering =
      ding2007::SurfaceTensionTimeCentering::MidpointPhase;
  p.momentumConvectionScheme =
      ding2007::MomentumConvectionScheme::QUICK1;

  ding2007::writeCheckpoint(grid, p, state, 3, 6.0e-4, dir);
  const ding2007::RestartMetadata metadata =
      ding2007::readCheckpointMetadata(dir);
  expect(metadata.surfaceTensionTimeCentering ==
             ding2007::SurfaceTensionTimeCentering::MidpointPhase,
         "roundtrip surface tension time-centering metadata mismatch");
  expect(metadata.momentumConvectionScheme ==
             ding2007::MomentumConvectionScheme::QUICK1,
         "roundtrip momentum convection scheme metadata mismatch");

  ding2007::CHNSState loaded;
  ding2007::initializeCHNSState(grid, loaded);
  int step = 0;
  double time = 0.0;
  ding2007::CHNSParams p_read = p;
  ding2007::readCheckpoint(grid, p_read, loaded, step, time, dir);
  expect(step == 3, "roundtrip step mismatch");
  expect(std::abs(time - 6.0e-4) < 1.0e-15, "roundtrip time mismatch");
  expect(maxVecDiff(state.C_nm1, loaded.C_nm1) < 1.0e-14,
         "C_nm1 roundtrip mismatch");
  expect(maxVecDiff(state.C_n, loaded.C_n) < 1.0e-14,
         "C_n roundtrip mismatch");
  expect(maxVecDiff(state.u_nm1, loaded.u_nm1) < 1.0e-14,
         "u_nm1 roundtrip mismatch");
  expect(maxVecDiff(state.u_n, loaded.u_n) < 1.0e-14,
         "u_n roundtrip mismatch");
  expect(maxVecDiff(state.pressure, loaded.pressure) < 1.0e-14,
         "pressure roundtrip mismatch");
  ding2007::destroyCHNSState(loaded);
  ding2007::destroyCHNSState(state);
}

void testRestartEquivalence() {
  std::filesystem::remove_all("Testing/restart_equivalence");
  ding2007::Grid grid = makeGrid();
  const auto boundary = periodicBoundary();

  ding2007::CHNSState continuous;
  initializeState(grid, continuous);
  ding2007::CHNSParams p_cont = params();
  int step_cont = 0;
  double time_cont = 0.0;
  advanceSteps(grid, boundary, p_cont, continuous, step_cont, time_cont, 4);

  ding2007::CHNSState split;
  initializeState(grid, split);
  ding2007::CHNSParams p_split = params();
  int step_split = 0;
  double time_split = 0.0;
  advanceSteps(grid, boundary, p_split, split, step_split, time_split, 2);
  const std::string dir = "Testing/restart_equivalence/checkpoint_000002";
  ding2007::writeCheckpoint(grid, p_split, split, step_split, time_split, dir);

  ding2007::CHNSState restarted;
  ding2007::initializeCHNSState(grid, restarted);
  ding2007::CHNSParams p_restart = params();
  int step_restart = 0;
  double time_restart = 0.0;
  ding2007::readCheckpoint(grid, p_restart, restarted, step_restart,
                           time_restart, dir);
  advanceSteps(grid, boundary, p_restart, restarted, step_restart, time_restart,
               2);

  const double c_diff = maxVecDiff(continuous.C_n, restarted.C_n);
  const double u_diff = maxVecDiff(continuous.u_n, restarted.u_n);
  std::cout << "restart equivalence C_diff=" << c_diff
            << " u_diff=" << u_diff << '\n';
  expect(c_diff < 1.0e-12, "restart C equivalence failed");
  expect(u_diff < 1.0e-11, "restart velocity equivalence failed");
  ding2007::destroyCHNSState(restarted);
  ding2007::destroyCHNSState(split);
  ding2007::destroyCHNSState(continuous);
}

void testCompatibilityRejection() {
  const std::string dir = "Testing/restart_bad_meta/checkpoint_000001";
  std::filesystem::remove_all("Testing/restart_bad_meta");
  ding2007::Grid grid = makeGrid();
  ding2007::CHNSState state;
  initializeState(grid, state);
  ding2007::CHNSParams p = params();
  ding2007::writeCheckpoint(grid, p, state, 1, p.dt, dir);

  {
    std::ofstream meta(dir + "/meta.txt", std::ios::app);
    meta << "nx 999\n";
  }
  ding2007::CHNSState loaded;
  ding2007::initializeCHNSState(grid, loaded);
  int step = 0;
  double time = 0.0;
  bool failed = false;
  try {
    ding2007::readCheckpoint(grid, p, loaded, step, time, dir);
  } catch (const std::exception &) {
    failed = true;
  }
  expect(failed, "readCheckpoint accepted incompatible metadata");
  ding2007::destroyCHNSState(loaded);
  ding2007::destroyCHNSState(state);
}

void testDriverSmoke() {
  std::filesystem::remove_all("Testing/restart_driver");
  std::filesystem::remove_all("Testing/restart_driver_resume");
  const std::string command1 =
      "./ding2007_solver -chns_nx 6 -chns_ny 6 -chns_steps 2 "
      "-chns_output_dir Testing/restart_driver -chns_initial smooth "
      "-chns_velocity zero -chns_surface_tension false -chns_restart_write_interval 1 "
      "-chns_restart_overwrite true -chns_dt 1.0e-4 -chns_Re 10.0 -chns_Pe 20.0";
  expect(std::system(command1.c_str()) == 0, "driver checkpoint write failed");
  expect(std::filesystem::exists(
             "Testing/restart_driver/restart/checkpoint_000001/meta.txt"),
         "checkpoint_000001 metadata missing");
  expect(std::filesystem::exists(
             "Testing/restart_driver/restart/checkpoint_000002/C_n.bin"),
         "checkpoint_000002 C_n missing");

  const std::string command2 =
      "./ding2007_solver -chns_nx 6 -chns_ny 6 -chns_steps 1 "
      "-chns_output_dir Testing/restart_driver_resume -chns_initial smooth "
      "-chns_velocity zero -chns_surface_tension false -chns_dt 1.0e-4 "
      "-chns_Re 10.0 -chns_Pe 20.0 -chns_restart_from "
      "Testing/restart_driver/restart/checkpoint_000002";
  expect(std::system(command2.c_str()) == 0, "driver checkpoint resume failed");

  std::ifstream diagnostics("Testing/restart_driver_resume/diagnostics.csv");
  expect(static_cast<bool>(diagnostics), "resume diagnostics missing");
  std::string header;
  std::string first_row;
  std::getline(diagnostics, header);
  std::getline(diagnostics, first_row);
  expect(first_row.find("3,") == 0, "resume diagnostics did not continue at step 3");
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
      throw std::runtime_error("test_restart requires one MPI rank");
    }
    testRoundtrip();
    testRestartEquivalence();
    testCompatibilityRejection();
    testDriverSmoke();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_restart failure: " << ex.what() << '\n';
    return 1;
  }
  PetscFinalize();
  return 0;
}
