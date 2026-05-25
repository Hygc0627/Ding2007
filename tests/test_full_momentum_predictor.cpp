#include "Boundary.hpp"
#include "MomentumConvection.hpp"
#include "MomentumPredictor.hpp"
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

void fillVariableFields(const ding2007::Grid &grid, Vec rho, Vec eta) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      const PetscReal mode = std::cos(2.0 * pi * x) * std::cos(2.0 * pi * y);
      writeCell(grid, rho, i, j, 1.0 + 0.25 * mode);
      writeCell(grid, eta, i, j, 1.0 + 0.5 * mode);
    }
  }
}

void fillVariableDensity(const ding2007::Grid &grid, Vec rho,
                         PetscReal phase) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeCell(grid, rho, i, j,
                1.2 + 0.2 * std::sin(2.0 * pi * x + phase) +
                    0.1 * std::cos(2.0 * pi * y - phase));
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

void fillConstantVelocity(const ding2007::Grid &grid, Vec velocity,
                          PetscScalar u, PetscScalar v) {
  zeroVelocity(grid, velocity);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, velocity, face_i, j, u);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, velocity, i, face_j, v);
    }
  }
}

void fillSmoothVelocity(const ding2007::Grid &grid, Vec velocity,
                        PetscReal phase) {
  zeroVelocity(grid, velocity);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      writeU(grid, velocity, face_i, j,
             0.5 * std::sin(2.0 * pi * x + phase) *
                     std::cos(2.0 * pi * y) +
                 0.15 * std::sin(4.0 * pi * y - 0.3 * phase));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, velocity, i, face_j,
             -0.4 * std::cos(2.0 * pi * x) *
                     std::sin(2.0 * pi * y + phase) +
                 0.1 * std::cos(4.0 * pi * x + 0.2 * phase));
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
             0.15 * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, force, i, face_j,
             0.12 * std::cos(2.0 * pi * x) * std::sin(2.0 * pi * y));
    }
  }
}

PetscReal maxVelocityAbs(const ding2007::Grid &grid, Vec velocity) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result =
          std::max(result, std::abs(PetscRealPart(readU(grid, velocity, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result =
          std::max(result, std::abs(PetscRealPart(readV(grid, velocity, i, face_j))));
    }
  }
  return result;
}

PetscReal maxVelocityDifference(const ding2007::Grid &grid, Vec a, Vec b) {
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

void testZeroConvectionRegression() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec stokes = grid.createVelocityLocal();
  Vec full = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillConstantVelocity(grid, un, 0.4, -0.2);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  const auto info_stokes =
      ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                     0.01, 10.0, stokes);
  const auto info_full = ding2007::solveFullMomentumPredictor(
      grid, boundary, rho, eta, un, un, force, body, 0.01, 10.0, full);
  const PetscReal diff = maxVelocityDifference(grid, stokes, full);
  std::cout << std::setprecision(8)
            << "full momentum zero-convection diff=" << diff
            << " stokes_it=" << info_stokes.iterations
            << " full_it=" << info_full.iterations << '\n';
  expect(diff < 1.0e-9,
         "full predictor did not match Stokes predictor for zero convection");
  VecDestroy(&full);
  VecDestroy(&stokes);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testRhsSign() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec rhs_stokes = grid.createVelocityLocal();
  Vec rhs_full = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.2);
  fillSmoothVelocity(grid, um, -0.4);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, un, force,
                                       body, 0.015, 6.0, rhs_stokes);
  ding2007::assembleFullMomentumPredictorRHS(grid, boundary, rho, eta, un, um,
                                             force, body, 0.015, 6.0,
                                             rhs_full);
  ding2007::computeAB2MomentumConvectionFromVelocities(grid, boundary, rho, un,
                                                       um, Hab2);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, rhs_full, face_i, j,
             readU(grid, rhs_full, face_i, j) -
                 readU(grid, rhs_stokes, face_i, j) +
                 readU(grid, Hab2, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, rhs_full, i, face_j,
             readV(grid, rhs_full, i, face_j) -
                 readV(grid, rhs_stokes, i, face_j) +
                 readV(grid, Hab2, i, face_j));
    }
  }
  const PetscReal residual = maxVelocityAbs(grid, rhs_full);
  std::cout << std::setprecision(8)
            << "full momentum RHS sign residual=" << residual << '\n';
  expect(residual < 1.0e-12, "full RHS did not include -H_AB2");
  VecDestroy(&Hab2);
  VecDestroy(&rhs_full);
  VecDestroy(&rhs_stokes);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testRhsUsesTimeLevelDensitiesForConvection() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho_mid = grid.createScalarLocal();
  Vec rho_n = grid.createScalarLocal();
  Vec rho_m = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec rhs_stokes = grid.createVelocityLocal();
  Vec rhs_full = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho_mid, 0.0);
  fillVariableDensity(grid, rho_n, 0.3);
  fillVariableDensity(grid, rho_m, -0.6);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.2);
  fillSmoothVelocity(grid, um, -0.4);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  ding2007::assembleStokesPredictorRHS(
      grid, boundary, rho_mid, eta, un, force, body, 0.015, 6.0,
      rhs_stokes);
  ding2007::assembleFullMomentumPredictorRHSWithConvectionDensity(
      grid, boundary, rho_mid, eta, rho_n, un, rho_m, um, force, body, 0.015,
      6.0, rhs_full);
  ding2007::computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rho_n, un, rho_m, um, Hab2);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, rhs_full, face_i, j,
             readU(grid, rhs_full, face_i, j) -
                 readU(grid, rhs_stokes, face_i, j) +
                 readU(grid, Hab2, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, rhs_full, i, face_j,
             readV(grid, rhs_full, i, face_j) -
                 readV(grid, rhs_stokes, i, face_j) +
                 readV(grid, Hab2, i, face_j));
    }
  }
  const PetscReal residual = maxVelocityAbs(grid, rhs_full);
  std::cout << std::setprecision(8)
            << "full momentum time-level rho RHS residual=" << residual
            << '\n';
  expect(residual < 1.0e-12,
         "full RHS did not use time-level densities for AB2 convection");
  VecDestroy(&Hab2);
  VecDestroy(&rhs_full);
  VecDestroy(&rhs_stokes);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho_m);
  VecDestroy(&rho_n);
  VecDestroy(&rho_mid);
}

void testRhsUsesNonConservativeConvection() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec rhs_stokes = grid.createVelocityLocal();
  Vec rhs_full = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho, 0.1);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.2);
  fillSmoothVelocity(grid, um, -0.4);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  ding2007::assembleStokesPredictorRHS(
      grid, boundary, rho, eta, un, force, body, 0.015, 6.0, rhs_stokes);
  ding2007::assembleFullMomentumPredictorRHS(
      grid, boundary, rho, eta, un, um, force, body, 0.015, 6.0, rhs_full,
      nullptr);
  ding2007::computeAB2MomentumConvectionFromVelocities(
      grid, boundary, rho, un, um, Hab2);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, rhs_full, face_i, j,
             readU(grid, rhs_full, face_i, j) -
                 readU(grid, rhs_stokes, face_i, j) +
                 readU(grid, Hab2, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, rhs_full, i, face_j,
             readV(grid, rhs_full, i, face_j) -
                 readV(grid, rhs_stokes, i, face_j) +
                 readV(grid, Hab2, i, face_j));
    }
  }
  const PetscReal residual = maxVelocityAbs(grid, rhs_full);
  std::cout << std::setprecision(8)
            << "full momentum nonconservative RHS residual=" << residual
            << '\n';
  expect(residual < 1.0e-12,
         "full RHS did not use non-conservative convection");
  VecDestroy(&Hab2);
  VecDestroy(&rhs_full);
  VecDestroy(&rhs_stokes);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testFullPredictorFinite() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.1);
  fillSmoothVelocity(grid, um, -0.2);
  fillSmoothForce(grid, force);
  zeroVelocity(grid, body);
  const auto info = ding2007::solveFullMomentumPredictor(
      grid, boundary, rho, eta, un, um, force, body, 0.01, 8.0, ustar);
  const PetscReal max_u = maxVelocityAbs(grid, ustar);
  std::cout << std::setprecision(8)
            << "full momentum predictor finite max_ustar=" << max_u
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';
  expect(info.reason > 0, "full momentum predictor KSP did not converge");
  expect(std::isfinite(max_u), "full momentum predictor produced non-finite output");
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testFullMomentumProjection() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.0);
  fillSmoothVelocity(grid, um, -0.3);
  fillSmoothForce(grid, force);
  zeroVelocity(grid, body);
  checkPetsc(VecSet(pressure, 0.0), "VecSet(full momentum pressure)");
  const auto info = ding2007::solveFullMomentumProjectionStep(
      grid, boundary, rho, eta, un, um, force, body, 0.01, 8.0, ustar,
      pressure, unp1);
  std::cout << std::setprecision(8)
            << "full momentum projection: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection << " pressure_ref="
            << referencePressure(grid, pressure) << '\n';
  expect(info.divergenceBeforeProjection > 1.0e-4,
         "full predictor u_star was not meaningfully divergent");
  expect(info.divergenceAfterProjection < 1.0e-8,
         "full predictor projection did not reduce divergence to tolerance");
  expect(std::abs(referencePressure(grid, pressure)) < 1.0e-9,
         "full predictor projection pressure reference point was not fixed");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testVariableDensityViscosityProjection() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillVariableFields(grid, rho, eta);
  fillSmoothVelocity(grid, un, 0.15);
  fillSmoothVelocity(grid, um, -0.25);
  fillSmoothForce(grid, force);
  zeroVelocity(grid, body);
  checkPetsc(VecSet(pressure, 0.0), "VecSet(variable pressure)");
  const auto info = ding2007::solveFullMomentumProjectionStep(
      grid, boundary, rho, eta, un, um, force, body, 0.008, 6.0, ustar,
      pressure, unp1);
  const PetscReal max_u = maxVelocityAbs(grid, unp1);
  std::cout << std::setprecision(8)
            << "full momentum variable projection: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection << " max_unp1=" << max_u
            << " mom_it=" << info.momentum.iterations
            << " proj_it=" << info.projection.iterations << '\n';
  expect(info.momentum.reason > 0 && info.projection.reason > 0,
         "variable full momentum projection KSP did not converge");
  expect(std::isfinite(max_u), "variable full momentum projection produced NaN");
  expect(info.divergenceAfterProjection < 1.0e-8 ||
             info.divergenceAfterProjection <
                 1.0e-8 * info.divergenceBeforeProjection,
         "variable full momentum projection did not strongly reduce divergence");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testWallNoPenetration() {
  ding2007::Grid grid = makeGrid(8, ding2007::BoundaryType::FreeSlipWall);
  const auto boundary = wallBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec unp1 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, un, 0.1);
  fillSmoothVelocity(grid, um, -0.1);
  zeroVelocity(grid, force);
  fillSmoothForce(grid, body);
  checkPetsc(VecSet(pressure, 0.0), "VecSet(wall pressure)");
  const auto info = ding2007::solveFullMomentumProjectionStep(
      grid, boundary, rho, eta, un, um, force, body, 0.008, 6.0, ustar,
      pressure, unp1);
  const PetscReal wall_normal = maxWallNormalVelocity(grid, unp1);
  std::cout << std::setprecision(8)
            << "full momentum wall: div_before="
            << info.divergenceBeforeProjection << " div_after="
            << info.divergenceAfterProjection
            << " wall_normal=" << wall_normal << '\n';
  expect(wall_normal < 1.0e-14,
         "full momentum wall normal velocity was not zero");
  expect(info.divergenceAfterProjection < 1.0e-8,
         "full momentum wall projection divergence too large");
  VecDestroy(&unp1);
  VecDestroy(&pressure);
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&um);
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
      std::cerr << "test_full_momentum_predictor failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr
          << "test_full_momentum_predictor must be run with exactly one MPI rank\n";
      return 1;
    }

    testZeroConvectionRegression();
    testRhsSign();
    testRhsUsesTimeLevelDensitiesForConvection();
    testRhsUsesNonConservativeConvection();
    testFullPredictorFinite();
    testFullMomentumProjection();
    testVariableDensityViscosityProjection();
    testWallNoPenetration();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_full_momentum_predictor failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
