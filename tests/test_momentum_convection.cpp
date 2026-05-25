#include "Boundary.hpp"
#include "MomentumConvection.hpp"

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

void fillVariableDensity(const ding2007::Grid &grid, Vec vec,
                         PetscReal phase) {
  const PetscReal k = 2.0 * pi;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeCell(grid, vec, i, j,
                1.3 + 0.2 * std::sin(k * x + phase) +
                    0.1 * std::cos(k * y - phase));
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

void fillManufacturedVelocity(const ding2007::Grid &grid, Vec velocity) {
  zeroVelocity(grid, velocity);
  const PetscReal k = 2.0 * pi;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      writeU(grid, velocity, face_i, j, std::sin(k * x) * std::cos(k * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, velocity, i, face_j, -std::cos(k * x) * std::sin(k * y));
    }
  }
}

void fillCrossVelocity(const ding2007::Grid &grid, Vec velocity) {
  zeroVelocity(grid, velocity);
  const PetscReal k = 2.0 * pi;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, velocity, face_i, j, 0.7 * std::sin(k * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeV(grid, velocity, i, face_j, 0.4 * std::sin(k * x));
    }
  }
}

void fillArtificialH(const ding2007::Grid &grid, Vec H, PetscReal phase) {
  zeroVelocity(grid, H);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, H, face_i, j,
             0.13 * static_cast<PetscReal>(face_i) -
                 0.07 * static_cast<PetscReal>(j) + phase);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, H, i, face_j,
             -0.05 * static_cast<PetscReal>(i) +
                 0.11 * static_cast<PetscReal>(face_j) - 0.5 * phase);
    }
  }
}

PetscReal maxVelocityAbs(const ding2007::Grid &grid, Vec vec) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result =
          std::max(result, std::abs(PetscRealPart(readU(grid, vec, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result =
          std::max(result, std::abs(PetscRealPart(readV(grid, vec, i, face_j))));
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

PetscReal manufacturedError(PetscInt n) {
  ding2007::Grid grid = makeGrid(n);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillManufacturedVelocity(grid, velocity);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);

  const PetscReal k = 2.0 * pi;
  PetscReal sum = 0.0;
  PetscInt count = 0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i < grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      const PetscReal exact = k * std::sin(k * x) * std::cos(k * x);
      const PetscReal error = PetscRealPart(readU(grid, H, face_i, j)) - exact;
      sum += error * error;
      ++count;
    }
  }
  for (PetscInt face_j = 0; face_j < grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
      const PetscReal exact = k * std::sin(k * y) * std::cos(k * y);
      const PetscReal error = PetscRealPart(readV(grid, H, i, face_j)) - exact;
      sum += error * error;
      ++count;
    }
  }

  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
  return std::sqrt(sum / static_cast<PetscReal>(count));
}

void testConstantVelocityPeriodic() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantVelocity(grid, velocity, 0.7, -0.25);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  expect(maxVelocityAbs(grid, H) < 1.0e-12,
         "constant velocity produced nonzero momentum convection");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testZeroVelocity() {
  ding2007::Grid grid = makeGrid(10);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, rho, i, j,
                1.0 + 0.2 * std::cos(2.0 * pi * (i + 0.5) * grid.config().dx));
    }
  }
  zeroVelocity(grid, velocity);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  expect(maxVelocityAbs(grid, H) < 1.0e-12,
         "zero velocity produced nonzero momentum convection");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testConstantVelocityIgnoresDensityGradient() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillVariableDensity(grid, rho, 0.35);
  fillConstantVelocity(grid, velocity, 0.7, -0.25);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  const PetscReal max_h = maxVelocityAbs(grid, H);
  std::cout << std::setprecision(8)
            << "momentum convection constant velocity density-gradient max="
            << max_h << '\n';
  expect(max_h < 1.0e-12,
         "non-conservative form should vanish for constant velocity");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testWENOConstantVelocityPeriodic() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantVelocity(grid, velocity, 0.7, -0.25);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, H,
      ding2007::MomentumConvectionScheme::WENO5);
  expect(maxVelocityAbs(grid, H) < 1.0e-12,
         "WENO5 constant velocity produced nonzero momentum convection");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testWENOSchemeSwitchChangesOperator() {
  ding2007::Grid grid = makeGrid(20);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec central = grid.createVelocityLocal();
  Vec weno = grid.createVelocityLocal();
  fillVariableDensity(grid, rho, -0.2);
  fillManufacturedVelocity(grid, velocity);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, central,
      ding2007::MomentumConvectionScheme::Central);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, weno,
      ding2007::MomentumConvectionScheme::WENO5);
  const PetscReal diff = maxVelocityDifference(grid, central, weno);
  std::cout << std::setprecision(8)
            << "momentum convection scheme switch max_diff=" << diff << '\n';
  expect(diff > 1.0e-5,
         "WENO5 momentum scheme did not change the convection operator");
  VecDestroy(&weno);
  VecDestroy(&central);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testQUICKConstantVelocityPeriodic() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantVelocity(grid, velocity, 0.7, -0.25);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, H,
      ding2007::MomentumConvectionScheme::QUICK1);
  expect(maxVelocityAbs(grid, H) < 1.0e-12,
         "QUICK1 constant velocity produced nonzero momentum convection");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testQUICKSchemeSwitchChangesOperator() {
  ding2007::Grid grid = makeGrid(20);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec central = grid.createVelocityLocal();
  Vec quick = grid.createVelocityLocal();
  fillVariableDensity(grid, rho, -0.2);
  fillManufacturedVelocity(grid, velocity);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, central,
      ding2007::MomentumConvectionScheme::Central);
  ding2007::applyMomentumConvection(
      grid, boundary, rho, velocity, quick,
      ding2007::MomentumConvectionScheme::QUICK1);
  const PetscReal diff = maxVelocityDifference(grid, central, quick);
  std::cout << std::setprecision(8)
            << "QUICK1 momentum scheme switch max_diff=" << diff << '\n';
  expect(diff > 1.0e-5,
         "QUICK1 momentum scheme did not change the convection operator");
  VecDestroy(&quick);
  VecDestroy(&central);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testManufacturedSmoothFinite() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillManufacturedVelocity(grid, velocity);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  const PetscReal max_h = maxVelocityAbs(grid, H);
  std::cout << std::setprecision(8)
            << "momentum convection manufactured max_H=" << max_h << '\n';
  expect(std::isfinite(max_h), "manufactured momentum convection was not finite");
  expect(max_h > 0.0, "manufactured momentum convection unexpectedly vanished");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testSecondOrderConvergence() {
  const PetscReal coarse = manufacturedError(32);
  const PetscReal fine = manufacturedError(64);
  const PetscReal order = std::log(coarse / fine) / std::log(2.0);
  std::cout << std::setprecision(8)
            << "momentum convection periodic L2: n32=" << coarse
            << " n64=" << fine << " order=" << order << '\n';
  expect(order > 1.85 && order < 2.15,
         "momentum convection manufactured test is not second order");
}

void testCrossInterpolation() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillCrossVelocity(grid, velocity);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  const PetscReal max_h = maxVelocityAbs(grid, H);
  std::cout << std::setprecision(8)
            << "momentum convection cross-interpolation max_H=" << max_h << '\n';
  expect(max_h > 0.5,
         "cross-interpolation terms did not contribute to momentum convection");
  VecDestroy(&H);
  VecDestroy(&velocity);
  VecDestroy(&rho);
}

void testAB2Combination() {
  ding2007::Grid grid = makeGrid(7);
  const auto boundary = periodicBoundary();
  Vec Hn = grid.createVelocityLocal();
  Vec Hm = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  fillArtificialH(grid, Hn, 0.3);
  fillArtificialH(grid, Hm, -0.8);
  fillArtificialH(grid, expected, 0.0);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, expected, face_i, j,
             1.5 * readU(grid, Hn, face_i, j) -
                 0.5 * readU(grid, Hm, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, expected, i, face_j,
             1.5 * readV(grid, Hn, i, face_j) -
                 0.5 * readV(grid, Hm, i, face_j));
    }
  }

  ding2007::computeAB2MomentumConvection(grid, boundary, Hn, Hm, Hab2);
  expect(maxVelocityDifference(grid, Hab2, expected) < 1.0e-14,
         "AB2 momentum convection combination was incorrect");
  VecDestroy(&expected);
  VecDestroy(&Hab2);
  VecDestroy(&Hm);
  VecDestroy(&Hn);
}

void testAB2FromVelocities() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillManufacturedVelocity(grid, un);
  fillCrossVelocity(grid, um);
  ding2007::computeAB2MomentumConvectionFromVelocities(grid, boundary, rho, un,
                                                       um, Hab2);
  expect(std::isfinite(maxVelocityAbs(grid, Hab2)),
         "AB2 from velocities produced non-finite values");
  VecDestroy(&Hab2);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&rho);
}

void testAB2FromTimeLevelDensities() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho_n = grid.createScalarLocal();
  Vec rho_m = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec Hn = grid.createVelocityLocal();
  Vec Hm = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho_n, 0.2);
  fillVariableDensity(grid, rho_m, -0.7);
  fillManufacturedVelocity(grid, un);
  fillCrossVelocity(grid, um);
  ding2007::applyMomentumConvection(grid, boundary, rho_n, un, Hn);
  ding2007::applyMomentumConvection(grid, boundary, rho_m, um, Hm);
  ding2007::computeAB2MomentumConvection(grid, boundary, Hn, Hm, expected);
  ding2007::computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rho_n, un, rho_m, um, Hab2);
  expect(maxVelocityDifference(grid, Hab2, expected) < 1.0e-14,
         "AB2 time-level density convection used the wrong density history");
  VecDestroy(&Hab2);
  VecDestroy(&expected);
  VecDestroy(&Hm);
  VecDestroy(&Hn);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&rho_m);
  VecDestroy(&rho_n);
}

void testAB2FromTimeLevelDensitiesWENO() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec rho_n = grid.createScalarLocal();
  Vec rho_m = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec Hn = grid.createVelocityLocal();
  Vec Hm = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho_n, 0.2);
  fillVariableDensity(grid, rho_m, -0.7);
  fillManufacturedVelocity(grid, un);
  fillCrossVelocity(grid, um);
  ding2007::applyMomentumConvection(
      grid, boundary, rho_n, un, Hn,
      ding2007::MomentumConvectionScheme::WENO5);
  ding2007::applyMomentumConvection(
      grid, boundary, rho_m, um, Hm,
      ding2007::MomentumConvectionScheme::WENO5);
  ding2007::computeAB2MomentumConvection(grid, boundary, Hn, Hm, expected);
  ding2007::computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rho_n, un, rho_m, um, Hab2,
      ding2007::MomentumConvectionScheme::WENO5);
  expect(maxVelocityDifference(grid, Hab2, expected) < 1.0e-14,
         "AB2 WENO time-level density convection used the wrong scheme");
  VecDestroy(&Hab2);
  VecDestroy(&expected);
  VecDestroy(&Hm);
  VecDestroy(&Hn);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&rho_m);
  VecDestroy(&rho_n);
}

void testAB2FromTimeLevelDensitiesQUICK() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec rho_n = grid.createScalarLocal();
  Vec rho_m = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec um = grid.createVelocityLocal();
  Vec Hn = grid.createVelocityLocal();
  Vec Hm = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  Vec Hab2 = grid.createVelocityLocal();
  fillVariableDensity(grid, rho_n, 0.2);
  fillVariableDensity(grid, rho_m, -0.7);
  fillManufacturedVelocity(grid, un);
  fillCrossVelocity(grid, um);
  ding2007::applyMomentumConvection(
      grid, boundary, rho_n, un, Hn,
      ding2007::MomentumConvectionScheme::QUICK1);
  ding2007::applyMomentumConvection(
      grid, boundary, rho_m, um, Hm,
      ding2007::MomentumConvectionScheme::QUICK1);
  ding2007::computeAB2MomentumConvection(grid, boundary, Hn, Hm, expected);
  ding2007::computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rho_n, un, rho_m, um, Hab2,
      ding2007::MomentumConvectionScheme::QUICK1);
  expect(maxVelocityDifference(grid, Hab2, expected) < 1.0e-14,
         "AB2 QUICK1 time-level density convection used the wrong scheme");
  VecDestroy(&Hab2);
  VecDestroy(&expected);
  VecDestroy(&Hm);
  VecDestroy(&Hn);
  VecDestroy(&um);
  VecDestroy(&un);
  VecDestroy(&rho_m);
  VecDestroy(&rho_n);
}

void testWallBoundarySmoke() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::FreeSlipWall);
  const auto boundary = wallBoundary();
  Vec rho = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec H = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillCrossVelocity(grid, velocity);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  ding2007::applyMomentumConvection(grid, boundary, rho, velocity, H);
  const PetscReal max_h = maxVelocityAbs(grid, H);
  const PetscReal wall_normal = maxWallNormalVelocity(grid, velocity);
  std::cout << std::setprecision(8)
            << "momentum convection wall smoke max_H=" << max_h
            << " wall_normal=" << wall_normal << '\n';
  expect(std::isfinite(max_h), "wall momentum convection produced non-finite output");
  expect(wall_normal < 1.0e-14,
         "wall normal velocity was not consistent after boundary application");
  VecDestroy(&H);
  VecDestroy(&velocity);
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
      std::cerr << "test_momentum_convection failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr
          << "test_momentum_convection must be run with exactly one MPI rank\n";
      return 1;
    }

    testConstantVelocityPeriodic();
    testZeroVelocity();
    testConstantVelocityIgnoresDensityGradient();
    testWENOConstantVelocityPeriodic();
    testWENOSchemeSwitchChangesOperator();
    testQUICKConstantVelocityPeriodic();
    testQUICKSchemeSwitchChangesOperator();
    testManufacturedSmoothFinite();
    testSecondOrderConvergence();
    testCrossInterpolation();
    testAB2Combination();
    testAB2FromVelocities();
    testAB2FromTimeLevelDensities();
    testAB2FromTimeLevelDensitiesWENO();
    testAB2FromTimeLevelDensitiesQUICK();
    testWallBoundarySmoke();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_momentum_convection failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
