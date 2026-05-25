#include "Boundary.hpp"
#include "CHNSTimeStepper.hpp"
#include "CHSolver.hpp"
#include "InterfaceBenchmarks.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr PetscReal pi = 3.141592653589793238462643383279502884;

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

PetscScalar readAt(DM dm, Vec vec, PetscInt i, PetscInt j,
                   DMStagStencilLocation location) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(vec, &values), "VecGetArrayRead");
  const PetscScalar value = values[localIndex(dm, i, j, location)];
  checkPetsc(VecRestoreArrayRead(vec, &values), "VecRestoreArrayRead");
  return value;
}

void writeAt(DM dm, Vec vec, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray");
  values[localIndex(dm, i, j, location)] = value;
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray");
}

PetscScalar readCell(const ding2007::Grid &grid, Vec vec, PetscInt i,
                     PetscInt j) {
  return readAt(grid.scalarDM(), vec, i, j, DMSTAG_ELEMENT);
}

void writeCell(const ding2007::Grid &grid, Vec vec, PetscInt i, PetscInt j,
               PetscScalar value) {
  writeAt(grid.scalarDM(), vec, i, j, DMSTAG_ELEMENT, value);
}

PetscScalar readU(const ding2007::Grid &grid, Vec vec, PetscInt face_i,
                  PetscInt j) {
  if (face_i == 0) {
    return readAt(grid.velocityDM(), vec, 0, j, DMSTAG_LEFT);
  }
  return readAt(grid.velocityDM(), vec, face_i - 1, j, DMSTAG_RIGHT);
}

void writeU(const ding2007::Grid &grid, Vec vec, PetscInt face_i, PetscInt j,
            PetscScalar value) {
  if (face_i == 0) {
    writeAt(grid.velocityDM(), vec, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(grid.velocityDM(), vec, face_i - 1, j, DMSTAG_RIGHT, value);
}

PetscScalar readV(const ding2007::Grid &grid, Vec vec, PetscInt i,
                  PetscInt face_j) {
  if (face_j == 0) {
    return readAt(grid.velocityDM(), vec, i, 0, DMSTAG_DOWN);
  }
  return readAt(grid.velocityDM(), vec, i, face_j - 1, DMSTAG_UP);
}

void writeV(const ding2007::Grid &grid, Vec vec, PetscInt i, PetscInt face_j,
            PetscScalar value) {
  if (face_j == 0) {
    writeAt(grid.velocityDM(), vec, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(grid.velocityDM(), vec, i, face_j - 1, DMSTAG_UP, value);
}

ding2007::Grid makeGrid(PetscInt n,
                        ding2007::BoundaryType type =
                            ding2007::BoundaryType::Periodic) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = type;
  config.y_boundary = type;
  return ding2007::Grid(config);
}

ding2007::Grid makeRectGrid(PetscInt nx, PetscInt ny, double Lx, double Ly) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = Lx;
  config.Ly = Ly;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::FreeSlipWall;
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

void fillConstantCell(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, vec, i, j, value);
    }
  }
}

void fillSmoothC(const ding2007::Grid &grid, Vec C, PetscReal phase = 0.0) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeCell(grid, C, i, j,
                0.5 + 0.04 * std::sin(2.0 * pi * x + phase) *
                          std::cos(2.0 * pi * y));
    }
  }
}

void zeroVelocity(const ding2007::Grid &grid, Vec velocity) {
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, velocity, face_i, j, 0.0);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, velocity, i, face_j, 0.0);
    }
  }
}

void fillSmoothVelocity(const ding2007::Grid &grid, Vec velocity,
                        PetscReal phase = 0.0) {
  zeroVelocity(grid, velocity);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      writeU(grid, velocity, face_i, j,
             0.05 * std::sin(2.0 * pi * x + phase) *
                 std::cos(2.0 * pi * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, velocity, i, face_j,
             -0.04 * std::cos(2.0 * pi * x) *
                 std::sin(2.0 * pi * y + phase));
    }
  }
}

void fillConstantBodyForceX(const ding2007::Grid &grid, Vec body,
                            PetscScalar value) {
  zeroVelocity(grid, body);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, body, face_i, j, value);
    }
  }
}

PetscReal maxScalarDiff(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readCell(grid, a, i, j) -
                                         readCell(grid, b, i, j))));
    }
  }
  return result;
}

PetscReal maxVelocityDiff(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(
          result, std::abs(PetscRealPart(readU(grid, a, face_i, j) -
                                         readU(grid, b, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readV(grid, a, i, face_j) -
                                         readV(grid, b, i, face_j))));
    }
  }
  return result;
}

PetscReal maxVelocityAbs(const ding2007::Grid &grid, Vec velocity) {
  Vec zero = grid.createVelocityLocal();
  zeroVelocity(grid, zero);
  const PetscReal result = maxVelocityDiff(grid, velocity, zero);
  VecDestroy(&zero);
  return result;
}

PetscReal maxVecDiff(Vec a, Vec b) {
  Vec diff = nullptr;
  checkPetsc(VecDuplicate(a, &diff), "VecDuplicate(diff)");
  checkPetsc(VecCopy(a, diff), "VecCopy(diff)");
  checkPetsc(VecAXPY(diff, -1.0, b), "VecAXPY(diff)");
  PetscReal norm = 0.0;
  checkPetsc(VecNorm(diff, NORM_INFINITY, &norm), "VecNorm(diff)");
  checkPetsc(VecDestroy(&diff), "VecDestroy(diff)");
  return norm;
}

ding2007::CHNSParams defaultParams() {
  ding2007::CHNSParams params;
  params.dt = 2.0e-4;
  params.Re = 10.0;
  params.Pe = 20.0;
  params.Cn = 0.04;
  params.rhoRatio = 2.0;
  params.muRatio = 1.5;
  params.firstStep = true;
  params.enableSurfaceTension = false;
  params.enableBodyForce = false;
  return params;
}

void testRestConstantState() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillConstantCell(grid, state.C_nm1, 0.35);
  fillConstantCell(grid, state.C_n, 0.35);
  zeroVelocity(grid, state.u_nm1);
  zeroVelocity(grid, state.u_n);
  auto params = defaultParams();
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  std::cout << std::setprecision(8)
            << "CHNS rest: mass_error=" << diag.mass_error
            << " div_after=" << diag.max_div_u_after_projection << '\n';
  expect(maxScalarDiff(grid, state.C_np1, state.C_n) < 1.0e-12,
         "constant C changed in rest CHNS step");
  expect(maxVelocityAbs(grid, state.u_star) < 1.0e-12,
         "rest CHNS produced u_star");
  expect(maxVelocityAbs(grid, state.u_np1) < 1.0e-12,
         "rest CHNS produced u_np1");
  expect(std::abs(diag.mass_error) < 1.0e-12, "rest CHNS did not conserve mass");
  expect(diag.max_div_u_after_projection < 1.0e-12,
         "rest CHNS projected velocity was divergent");
  ding2007::destroyCHNSState(state);
}

void testNoAutomaticRotation() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillSmoothC(grid, state.C_nm1, -0.1);
  fillSmoothC(grid, state.C_n, 0.2);
  fillSmoothVelocity(grid, state.u_nm1, -0.2);
  fillSmoothVelocity(grid, state.u_n, 0.3);
  Vec old_Cnm1 = grid.createScalarLocal();
  Vec old_Cn = grid.createScalarLocal();
  Vec old_unm1 = grid.createVelocityLocal();
  Vec old_un = grid.createVelocityLocal();
  Vec old_Cnp1 = grid.createScalarLocal();
  Vec old_unp1 = grid.createVelocityLocal();
  checkPetsc(VecCopy(state.C_nm1, old_Cnm1), "VecCopy(old_Cnm1)");
  checkPetsc(VecCopy(state.C_n, old_Cn), "VecCopy(old_Cn)");
  checkPetsc(VecCopy(state.u_nm1, old_unm1), "VecCopy(old_unm1)");
  checkPetsc(VecCopy(state.u_n, old_un), "VecCopy(old_un)");
  auto params = defaultParams();
  params.firstStep = false;
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  checkPetsc(VecCopy(state.C_np1, old_Cnp1), "VecCopy(old_Cnp1)");
  checkPetsc(VecCopy(state.u_np1, old_unp1), "VecCopy(old_unp1)");
  expect(maxVecDiff(state.C_nm1, old_Cnm1) < 1.0e-14,
         "stepCHNS overwrote C_nm1");
  expect(maxVecDiff(state.C_n, old_Cn) < 1.0e-14,
         "stepCHNS overwrote C_n");
  expect(maxVecDiff(state.u_nm1, old_unm1) < 1.0e-14,
         "stepCHNS overwrote u_nm1");
  expect(maxVecDiff(state.u_n, old_un) < 1.0e-14,
         "stepCHNS overwrote u_n");
  ding2007::rotateCHNSState(grid, state);
  expect(maxScalarDiff(grid, state.C_nm1, old_Cn) < 1.0e-14,
         "rotateCHNSState did not copy old C_n to C_nm1");
  expect(maxScalarDiff(grid, state.C_n, old_Cnp1) < 1.0e-14,
         "rotateCHNSState did not copy C_np1 to C_n");
  expect(maxVelocityDiff(grid, state.u_nm1, old_un) < 1.0e-14,
         "rotateCHNSState did not copy old u_n to u_nm1");
  expect(maxVelocityDiff(grid, state.u_n, old_unp1) < 1.0e-14,
         "rotateCHNSState did not copy u_np1 to u_n");
  VecDestroy(&old_unp1);
  VecDestroy(&old_Cnp1);
  VecDestroy(&old_un);
  VecDestroy(&old_unm1);
  VecDestroy(&old_Cn);
  VecDestroy(&old_Cnm1);
  ding2007::destroyCHNSState(state);
}

void testPureCHNoFlowEquivalence() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillSmoothC(grid, state.C_nm1, 0.0);
  fillSmoothC(grid, state.C_n, 0.1);
  zeroVelocity(grid, state.u_nm1);
  zeroVelocity(grid, state.u_n);
  Vec C_ch = grid.createScalarLocal();
  auto params = defaultParams();
  params.firstStep = true;
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  ding2007::solveCHStartupStep(grid, boundary, state.C_n, state.u_n, params.dt,
                               params.Pe, params.Cn, C_ch);
  const PetscReal diff = maxScalarDiff(grid, state.C_np1, C_ch);
  const PetscReal staggered_c_diff = maxScalarDiff(grid, state.C_mid, state.C_np1);
  std::cout << std::setprecision(8)
            << "CHNS pure CH equivalence max_diff=" << diff
            << " staggered_c_diff=" << staggered_c_diff << '\n';
  expect(diff < 1.0e-10, "CHNS C_np1 did not match standalone CH startup step");
  expect(staggered_c_diff < 1.0e-14,
         "CHNS staggered C field did not use C_np1");
  VecDestroy(&C_ch);
  ding2007::destroyCHNSState(state);
}

void testProfilePreservationUsesCorrectedPhaseAsMidpoint() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillSmoothC(grid, state.C_nm1, 0.0);
  fillSmoothC(grid, state.C_n, 0.3);
  zeroVelocity(grid, state.u_nm1);
  zeroVelocity(grid, state.u_n);
  auto params = defaultParams();
  params.firstStep = true;
  params.enableSurfaceTension = false;
  params.enableProfilePreservation = true;
  params.profilePreservationDtauFactor = 0.005;
  params.profilePreservationTolerance = 0.0;
  params.profilePreservationMaxIterations = 1;
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  const PetscReal c_mid_diff = maxScalarDiff(grid, state.C_mid, state.C_np1);
  std::cout << std::setprecision(8)
            << "CHNS profile preservation iterations="
            << diag.profile_preservation_iterations
            << " residual=" << diag.profile_preservation_residual
            << " c_mid_diff=" << c_mid_diff << '\n';
  expect(diag.profile_preservation_iterations == 1,
         "profile preservation did not run inside CHNS step");
  expect(c_mid_diff < 1.0e-14,
         "profile-preserved CHNS step did not use corrected C_np1 as C_mid");
  expect(std::abs(diag.mass_C_after_profile - diag.mass_C_after) < 1.0e-11,
         "profile-preserved CHNS diagnostics used inconsistent final mass");
  ding2007::destroyCHNSState(state);
}

void testMomentumProjectionNoPhaseChange() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillConstantCell(grid, state.C_nm1, 0.5);
  fillConstantCell(grid, state.C_n, 0.5);
  fillSmoothVelocity(grid, state.u_nm1, -0.2);
  fillSmoothVelocity(grid, state.u_n, 0.1);
  auto params = defaultParams();
  params.firstStep = false;
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  std::cout << std::setprecision(8)
            << "CHNS momentum smoke: div_before="
            << diag.max_div_u_before_projection << " div_after="
            << diag.max_div_u_after_projection << '\n';
  expect(std::isfinite(maxVelocityAbs(grid, state.u_star)),
         "CHNS momentum smoke produced non-finite u_star");
  expect(std::isfinite(maxVelocityAbs(grid, state.u_np1)),
         "CHNS momentum smoke produced non-finite u_np1");
  expect(diag.max_div_u_after_projection < 1.0e-8,
         "CHNS momentum smoke projection divergence too large");
  expect(std::abs(diag.mass_error) < 1.0e-10,
         "CHNS momentum smoke did not conserve phase mass");
  ding2007::destroyCHNSState(state);
}

void testSurfaceTensionSmoke() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  auto params = defaultParams();
  params.dt = 5.0e-5;
  params.Cn = 2.0 * grid.config().dx;
  params.enableSurfaceTension = true;
  ding2007::initializeTanhCircle(grid, state.C_n, 0.5, 0.5, 0.18, params.Cn,
                                 true);
  checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C history)");
  zeroVelocity(grid, state.u_n);
  zeroVelocity(grid, state.u_nm1);
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  std::cout << std::setprecision(8)
            << "CHNS surface smoke: force_max="
            << maxVelocityAbs(grid, state.force_mid)
            << " div_after=" << diag.max_div_u_after_projection
            << " mass_error=" << diag.mass_error << '\n';
  expect(std::isfinite(maxVelocityAbs(grid, state.force_mid)),
         "CHNS surface force was not finite");
  expect(std::isfinite(maxVelocityAbs(grid, state.u_star)),
         "CHNS surface smoke produced non-finite u_star");
  expect(std::isfinite(maxVelocityAbs(grid, state.u_np1)),
         "CHNS surface smoke produced non-finite u_np1");
  expect(diag.max_div_u_after_projection < 1.0e-8,
         "CHNS surface smoke projection divergence too large");
  expect(std::abs(diag.mass_error) < 1.0e-9,
         "CHNS surface smoke did not conserve mass");
  ding2007::destroyCHNSState(state);
}

void testMidpointSurfaceTensionSmoke() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  auto params = defaultParams();
  params.dt = 5.0e-5;
  params.Cn = 2.0 * grid.config().dx;
  params.enableSurfaceTension = true;
  params.surfaceTensionTimeCentering =
      ding2007::SurfaceTensionTimeCentering::MidpointPhase;
  ding2007::initializeTanhCircle(grid, state.C_n, 0.5, 0.5, 0.18, params.Cn,
                                 true);
  checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C history)");
  zeroVelocity(grid, state.u_n);
  zeroVelocity(grid, state.u_nm1);
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  std::cout << std::setprecision(8)
            << "CHNS midpoint surface smoke: force_max="
            << maxVelocityAbs(grid, state.force_mid)
            << " div_after=" << diag.max_div_u_after_projection
            << " mass_error=" << diag.mass_error << '\n';
  expect(std::isfinite(maxVelocityAbs(grid, state.force_mid)),
         "CHNS midpoint surface force was not finite");
  expect(std::isfinite(maxVelocityAbs(grid, state.u_star)),
         "CHNS midpoint surface smoke produced non-finite u_star");
  expect(std::isfinite(maxVelocityAbs(grid, state.u_np1)),
         "CHNS midpoint surface smoke produced non-finite u_np1");
  expect(diag.max_div_u_after_projection < 1.0e-8,
         "CHNS midpoint surface smoke projection divergence too large");
  expect(std::abs(diag.mass_error) < 1.0e-9,
         "CHNS midpoint surface smoke did not conserve mass");
  ding2007::destroyCHNSState(state);
}

void testBodyForceUsesRhoGOverFr() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillConstantCell(grid, state.C_nm1, 0.5);
  fillConstantCell(grid, state.C_n, 0.5);
  zeroVelocity(grid, state.u_nm1);
  zeroVelocity(grid, state.u_n);
  fillConstantBodyForceX(grid, state.body_force, 99.0);
  auto params = defaultParams();
  params.enableBodyForce = true;
  params.bodyForceFr = 2.0;
  params.bodyForceU = 0.25;
  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  const PetscReal rho = 0.5 + (1.0 - 0.5) * params.rhoRatio;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      expect(std::abs(PetscRealPart(readU(grid, state.body_force, face_i, j)) -
                      params.bodyForceU * rho / params.bodyForceFr) < 1.0e-12,
             "body force was not rebuilt as rho*g/Fr");
    }
  }
  expect(maxVelocityAbs(grid, state.u_np1) > 0.0,
         "body force did not produce velocity response");
  params.enableBodyForce = false;
  fillConstantBodyForceX(grid, state.body_force, 0.25);
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  expect(maxVelocityAbs(grid, state.body_force) < 1.0e-14,
         "enableBodyForce=false did not zero body_force");
  ding2007::destroyCHNSState(state);
}

void testDensityWeightedBodyForce() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillConstantCell(grid, state.C_nm1, 0.25);
  fillConstantCell(grid, state.C_n, 0.25);
  zeroVelocity(grid, state.u_nm1);
  zeroVelocity(grid, state.u_n);
  auto params = defaultParams();
  params.enableBodyForce = true;
  params.bodyForceFr = 4.0;
  params.bodyForceU = 0.5;
  params.bodyForceV = -2.0;

  ding2007::CHNSDiagnostics diag;
  ding2007::stepCHNS(grid, boundary, params, state, diag);
  const PetscReal rho = 0.25 + (1.0 - 0.25) * params.rhoRatio;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      expect(std::abs(PetscRealPart(readU(grid, state.body_force, face_i, j)) -
                      params.bodyForceU * rho / params.bodyForceFr) < 1.0e-12,
             "density-weighted body force used wrong x-face density");
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(std::abs(PetscRealPart(readV(grid, state.body_force, i, face_j)) -
                      params.bodyForceV * rho / params.bodyForceFr) < 1.0e-12,
             "density-weighted body force used wrong y-face density");
    }
  }
  ding2007::destroyCHNSState(state);
}

void testRayleighTaylorInitialCondition() {
  ding2007::Grid grid = makeRectGrid(32, 128, 1.0, 4.0);
  Vec C = grid.createScalarLocal();
  const double Cn = 0.0015;
  ding2007::initializeTanhPerturbedStripe(grid, C, 2.0, 0.1, 1.0, Cn, true);

  const PetscInt i_crest = 0;
  const PetscInt i_trough = grid.config().nx / 2;
  const PetscInt j_mid = grid.config().ny / 2;
  const PetscReal c_near_crest =
      PetscRealPart(readCell(grid, C, i_crest, j_mid));
  const PetscReal c_near_trough =
      PetscRealPart(readCell(grid, C, i_trough, j_mid));
  const PetscReal c_bottom = PetscRealPart(readCell(grid, C, i_crest, 0));
  const PetscReal c_top = PetscRealPart(
      readCell(grid, C, i_crest, grid.config().ny - 1));

  expect(c_near_crest < 1.0e-3,
         "Rayleigh-Taylor crest side should be light fluid below high interface");
  expect(c_near_trough > 1.0 - 1.0e-3,
         "Rayleigh-Taylor trough side should be heavy fluid above low interface");
  expect(c_bottom < 1.0e-12, "Rayleigh-Taylor bottom should be light fluid");
  expect(c_top > 1.0 - 1.0e-12, "Rayleigh-Taylor top should be heavy fluid");
  VecDestroy(&C);
}

void testMultipleStepSmoke() {
  ding2007::Grid grid = makeGrid(6);
  const auto boundary = periodicBoundary();
  ding2007::CHNSState state;
  ding2007::initializeCHNSState(grid, state);
  fillSmoothC(grid, state.C_n, 0.0);
  checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C history)");
  zeroVelocity(grid, state.u_n);
  ding2007::initializeVelocityHistoryForStartup(grid, state);
  auto params = defaultParams();
  params.dt = 1.0e-4;
  params.enableSurfaceTension = false;
  for (int step = 0; step < 4; ++step) {
    params.firstStep = step == 0;
    ding2007::CHNSDiagnostics diag;
    ding2007::stepCHNS(grid, boundary, params, state, diag);
    std::cout << std::setprecision(8)
              << "CHNS smoke step=" << step
              << " mass_error=" << diag.mass_error
              << " minC=" << diag.min_C << " maxC=" << diag.max_C
              << " div=" << diag.max_div_u_after_projection
              << " KE=" << diag.kinetic_energy_after << '\n';
    expect(std::isfinite(diag.min_C) && std::isfinite(diag.max_C),
           "CHNS smoke produced non-finite C");
    expect(std::isfinite(diag.kinetic_energy_after),
           "CHNS smoke produced non-finite kinetic energy");
    expect(std::abs(diag.mass_error) < 1.0e-9,
           "CHNS smoke mass conservation failed");
    expect(diag.max_div_u_after_projection < 1.0e-8,
           "CHNS smoke projected velocity divergence too large");
    expect(std::isfinite(diag.timing_total_seconds) &&
               diag.timing_total_seconds >= 0.0,
           "CHNS smoke timing total is invalid");
    expect(std::isfinite(diag.timing_ch_seconds) &&
               diag.timing_ch_seconds >= 0.0,
           "CHNS smoke CH timing is invalid");
    expect(std::isfinite(diag.timing_momentum_seconds) &&
               diag.timing_momentum_seconds >= 0.0,
           "CHNS smoke momentum timing is invalid");
    expect(std::isfinite(diag.timing_projection_seconds) &&
               diag.timing_projection_seconds >= 0.0,
           "CHNS smoke projection timing is invalid");
    ding2007::rotateCHNSState(grid, state);
  }
  ding2007::destroyCHNSState(state);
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
      PetscFinalize();
      std::cerr << "test_chns_timestep failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_chns_timestep must be run with exactly one MPI rank\n";
      return 1;
    }

    testRestConstantState();
    testNoAutomaticRotation();
    testPureCHNoFlowEquivalence();
    testProfilePreservationUsesCorrectedPhaseAsMidpoint();
    testMomentumProjectionNoPhaseChange();
    testSurfaceTensionSmoke();
    testMidpointSurfaceTensionSmoke();
    testBodyForceUsesRhoGOverFr();
    testDensityWeightedBodyForce();
    testRayleighTaylorInitialCondition();
    testMultipleStepSmoke();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_chns_timestep failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
