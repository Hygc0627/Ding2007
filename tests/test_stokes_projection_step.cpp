#include "Boundary.hpp"
#include "StokesProjectionStep.hpp"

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

ding2007::BoundaryConfig wallBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarRight = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
  boundary.velocityLeft = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityRight = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  return boundary;
}

void fillConstantCell(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, vec, i, j, value);
    }
  }
}

void fillVariableDensity(const ding2007::Grid &grid, Vec rho) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeCell(grid, rho, i, j,
                1.0 + 0.25 * std::cos(2.0 * pi * x) *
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

void fillSmoothForce(const ding2007::Grid &grid, Vec force) {
  zeroVelocity(grid, force);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      writeU(grid, force, face_i, j,
             0.5 * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y) +
                 0.2 * std::sin(4.0 * pi * x + 0.3));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, force, i, face_j,
             0.35 * std::cos(2.0 * pi * x) * std::sin(2.0 * pi * y) +
                 0.1 * std::cos(4.0 * pi * y - 0.2));
    }
  }
}

PetscReal streamFunction(PetscInt i, PetscInt j, PetscInt nx, PetscInt ny) {
  return std::sin(2.0 * pi * static_cast<PetscReal>(i) /
                  static_cast<PetscReal>(nx)) *
         std::sin(2.0 * pi * static_cast<PetscReal>(j) /
                  static_cast<PetscReal>(ny));
}

void fillDivergenceFreeVelocity(const ding2007::Grid &grid, Vec velocity) {
  zeroVelocity(grid, velocity);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, velocity, face_i, j,
             (streamFunction(face_i, j + 1, grid.config().nx, grid.config().ny) -
              streamFunction(face_i, j, grid.config().nx, grid.config().ny)) /
                 grid.config().dy);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, velocity, i, face_j,
             -(streamFunction(i + 1, face_j, grid.config().nx, grid.config().ny) -
               streamFunction(i, face_j, grid.config().nx, grid.config().ny)) /
                 grid.config().dx);
    }
  }
}

PetscReal maxVelocityAbs(const ding2007::Grid &grid, Vec velocity) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(result, std::abs(PetscRealPart(readU(grid, velocity, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(result, std::abs(PetscRealPart(readV(grid, velocity, i, face_j))));
    }
  }
  return result;
}

PetscReal pressureMean(const ding2007::Grid &grid, Vec pressure) {
  PetscReal sum = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      sum += PetscRealPart(readCell(grid, pressure, i, j));
    }
  }
  return sum / static_cast<PetscReal>(grid.config().nx * grid.config().ny);
}

PetscReal referencePressure(const ding2007::Grid &grid, Vec pressure) {
  return PetscRealPart(readCell(grid, pressure, 0, 0));
}

PetscReal maxWallNormalVelocity(const ding2007::Grid &grid, Vec velocity) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    result = std::max(result, std::abs(PetscRealPart(readU(grid, velocity, 0, j))));
    result = std::max(result, std::abs(PetscRealPart(
                                  readU(grid, velocity, grid.config().nx, j))));
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    result = std::max(result, std::abs(PetscRealPart(readV(grid, velocity, i, 0))));
    result = std::max(result, std::abs(PetscRealPart(
                                  readV(grid, velocity, i, grid.config().ny))));
  }
  return result;
}

void runStep(const ding2007::Grid &grid, const ding2007::BoundaryConfig &boundary,
             Vec rho, Vec eta, Vec un, Vec force, Vec body, double dt,
             double Re, Vec ustar, Vec pressure, Vec unp1,
             ding2007::StokesProjectionStepInfo &info) {
  checkPetsc(VecSet(pressure, 0.0), "VecSet(stokes pressure)");
  info = ding2007::solveStokesProjectionStep(grid, boundary, rho, eta, un,
                                             force, body, dt, Re, ustar,
                                             pressure, unp1);
}

void testZeroForceRestState() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  ding2007::StokesProjectionStepInfo info;
  runStep(grid, boundary, rho, eta, un, force, body, 0.01, 10.0, ustar,
          pressure, unp1, info);
  std::cout << "stokes-projection rest: div_after="
            << info.divergenceAfterProjection << " mom_it="
            << info.momentum.iterations << " proj_it="
            << info.projection.iterations << '\n';
  expect(maxVelocityAbs(grid, ustar) < 1.0e-12, "rest state produced u_star");
  expect(maxVelocityAbs(grid, unp1) < 1.0e-12, "rest state produced u_np1");
  expect(info.divergenceAfterProjection < 1.0e-12,
         "rest state projected velocity was divergent");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testPeriodicForceResponse() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  fillSmoothForce(grid, force);
  zeroVelocity(grid, body);
  ding2007::StokesProjectionStepInfo info;
  runStep(grid, boundary, rho, eta, un, force, body, 0.01, 8.0, ustar,
          pressure, unp1, info);
  std::cout << std::setprecision(8)
            << "stokes-projection periodic force: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection << " pressure_ref="
            << referencePressure(grid, pressure) << '\n';
  expect(maxVelocityAbs(grid, unp1) > 0.0, "periodic force produced no velocity");
  expect(std::isfinite(maxVelocityAbs(grid, unp1)),
         "periodic force produced non-finite velocity");
  expect(std::abs(referencePressure(grid, pressure)) < 1.0e-9,
         "periodic force pressure reference point was not fixed");
  expect(info.divergenceAfterProjection < 1.0e-8,
         "periodic force projection did not make velocity divergence small");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testVariableDensityProjectionCoupling() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  fillSmoothForce(grid, force);
  zeroVelocity(grid, body);
  ding2007::StokesProjectionStepInfo info;
  runStep(grid, boundary, rho, eta, un, force, body, 0.01, 8.0, ustar,
          pressure, unp1, info);
  std::cout << std::setprecision(8)
            << "stokes-projection variable rho: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection << " pressure_ref="
            << referencePressure(grid, pressure) << '\n';
  expect(info.divergenceBeforeProjection > 1.0e-4,
         "variable-density coupling did not create divergent u_star");
  expect(info.divergenceAfterProjection < 1.0e-8 ||
             info.divergenceAfterProjection < 1.0e-8 * info.divergenceBeforeProjection,
         "variable-density projection did not strongly reduce divergence");
  expect(std::abs(referencePressure(grid, pressure)) < 1.0e-9,
         "variable-density pressure reference point was not fixed");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testViscousDampingWithProjection() {
  ding2007::Grid grid = makeGrid(10);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillDivergenceFreeVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  const PetscReal e0 = ding2007::computeKineticEnergy(grid, rho, un);
  ding2007::StokesProjectionStepInfo info;
  runStep(grid, boundary, rho, eta, un, force, body, 0.02, 5.0, ustar,
          pressure, unp1, info);
  const PetscReal e1 = ding2007::computeKineticEnergy(grid, rho, unp1);
  std::cout << std::setprecision(8)
            << "stokes-projection damping: energy_before=" << e0
            << " energy_after=" << e1 << " div_after="
            << info.divergenceAfterProjection << '\n';
  expect(e1 < e0, "Stokes-projection step did not damp kinetic energy");
  expect(info.divergenceAfterProjection < 1.0e-8,
         "damped projected velocity was divergent");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testWallNoPenetrationCoupling() {
  ding2007::Grid grid = makeGrid(8, ding2007::BoundaryType::FreeSlipWall);
  const auto boundary = wallBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  zeroVelocity(grid, force);
  fillSmoothForce(grid, body);
  ding2007::StokesProjectionStepInfo info;
  runStep(grid, boundary, rho, eta, un, force, body, 0.01, 8.0, ustar,
          pressure, unp1, info);
  const PetscReal wall_normal = maxWallNormalVelocity(grid, unp1);
  std::cout << std::setprecision(8)
            << "stokes-projection wall: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection << " wall_normal="
            << wall_normal << '\n';
  expect(wall_normal < 1.0e-14,
         "Stokes-projection wall normal velocity was not zero");
  expect(info.divergenceAfterProjection < 1.0e-8,
         "wall Stokes-projection velocity was divergent");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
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
      std::cerr << "test_stokes_projection_step failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr
          << "test_stokes_projection_step must be run with exactly one MPI rank\n";
      return 1;
    }

    testZeroForceRestState();
    testPeriodicForceResponse();
    testVariableDensityProjectionCoupling();
    testViscousDampingWithProjection();
    testWallNoPenetrationCoupling();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_stokes_projection_step failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
