#include "Boundary.hpp"
#include "Operators.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr PetscReal pi = 3.141592653589793238462643383279502884;

struct ErrorPair {
  PetscReal all = 0.0;
  PetscReal boundary = 0.0;
};

struct FaceErrors {
  PetscReal x = 0.0;
  PetscReal y = 0.0;
};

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

PetscScalar readCell(DM dm, Vec vec, PetscInt i, PetscInt j) {
  return readAt(dm, vec, i, j, DMSTAG_ELEMENT);
}

void writeCell(DM dm, Vec vec, PetscInt i, PetscInt j, PetscScalar value) {
  writeAt(dm, vec, i, j, DMSTAG_ELEMENT, value);
}

PetscScalar readU(DM dm, Vec vec, PetscInt face_i, PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, vec, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, vec, face_i - 1, j, DMSTAG_RIGHT);
}

void writeU(DM dm, Vec vec, PetscInt face_i, PetscInt j, PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, vec, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, vec, face_i - 1, j, DMSTAG_RIGHT, value);
}

PetscScalar readV(DM dm, Vec vec, PetscInt i, PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, vec, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, vec, i, face_j - 1, DMSTAG_UP);
}

void writeV(DM dm, Vec vec, PetscInt i, PetscInt face_j, PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, vec, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, vec, i, face_j - 1, DMSTAG_UP, value);
}

ding2007::Grid makeGrid(PetscInt nx, PetscInt ny,
                        ding2007::BoundaryType boundary =
                            ding2007::BoundaryType::Periodic) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = 1.25;
  config.Ly = 0.75;
  config.x_boundary = boundary;
  config.y_boundary = boundary;
  return ding2007::Grid(config);
}

ding2007::BoundaryConfig scalarBoundary(ding2007::ScalarBCType type) {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = type;
  boundary.scalarRight = type;
  boundary.scalarBottom = type;
  boundary.scalarTop = type;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  boundary.velocityBottom = ding2007::VelocityBCType::Periodic;
  boundary.velocityTop = ding2007::VelocityBCType::Periodic;
  return boundary;
}

PetscReal neumannPhi(const ding2007::GridConfig &config, PetscReal x,
                     PetscReal y) {
  return std::cos(pi * x / config.Lx) * std::cos(pi * y / config.Ly);
}

PetscReal neumannGradX(const ding2007::GridConfig &config, PetscReal x,
                       PetscReal y) {
  return -(pi / config.Lx) * std::sin(pi * x / config.Lx) *
         std::cos(pi * y / config.Ly);
}

PetscReal neumannGradY(const ding2007::GridConfig &config, PetscReal x,
                       PetscReal y) {
  return -(pi / config.Ly) * std::cos(pi * x / config.Lx) *
         std::sin(pi * y / config.Ly);
}

PetscReal neumannK2(const ding2007::GridConfig &config) {
  return std::pow(pi / config.Lx, 2) + std::pow(pi / config.Ly, 2);
}

void fillConstantScalar(const ding2007::Grid &grid, Vec scalar,
                        PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), scalar, i, j, value);
    }
  }
}

void fillManufacturedScalar(const ding2007::Grid &grid, Vec scalar) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), scalar, i, j,
                std::sin(2.0 * pi * x / config.Lx) *
                    std::sin(2.0 * pi * y / config.Ly));
    }
  }
}

void fillNeumannManufacturedScalar(const ding2007::Grid &grid, Vec scalar) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), scalar, i, j, neumannPhi(config, x, y));
    }
  }
}

PetscReal maxAbsCell(const ding2007::Grid &grid, Vec scalar) {
  PetscReal max_abs = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_abs = std::max(
          max_abs, std::abs(PetscRealPart(readCell(grid.scalarDM(), scalar, i, j))));
    }
  }
  return max_abs;
}

PetscReal maxAbsU(const ding2007::Grid &grid, Vec velocity) {
  PetscReal max_abs = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      max_abs = std::max(
          max_abs,
          std::abs(PetscRealPart(readU(grid.velocityDM(), velocity, face_i, j))));
    }
  }
  return max_abs;
}

PetscReal maxAbsV(const ding2007::Grid &grid, Vec velocity) {
  PetscReal max_abs = 0.0;
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_abs = std::max(
          max_abs,
          std::abs(PetscRealPart(readV(grid.velocityDM(), velocity, i, face_j))));
    }
  }
  return max_abs;
}

PetscReal manufacturedLaplacianError(PetscInt n) {
  ding2007::Grid grid = makeGrid(n, n);
  Vec phi = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  checkPetsc(VecSet(phi, 0.0), "VecSet(phi)");
  checkPetsc(VecSet(lap, 0.0), "VecSet(lap)");

  fillManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::laplacianCell(grid, phi, lap);

  const auto &config = grid.config();
  const PetscReal k2 =
      std::pow(2.0 * pi / config.Lx, 2) + std::pow(2.0 * pi / config.Ly, 2);
  PetscReal max_error = 0.0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal phi_exact = std::sin(2.0 * pi * x / config.Lx) *
                                  std::sin(2.0 * pi * y / config.Ly);
      const PetscReal lap_exact = -k2 * phi_exact;
      max_error = std::max(
          max_error,
          std::abs(PetscRealPart(readCell(grid.scalarDM(), lap, i, j)) -
                   lap_exact));
    }
  }

  VecDestroy(&lap);
  VecDestroy(&phi);
  return max_error;
}

FaceErrors periodicGradientErrors(PetscInt n) {
  ding2007::Grid grid = makeGrid(n, n);
  Vec phi = grid.createScalarLocal();
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  checkPetsc(VecSet(gradx, 0.0), "VecSet(gradx)");
  checkPetsc(VecSet(grady, 0.0), "VecSet(grady)");

  fillManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::gradientCellToXFace(grid, phi, gradx);
  ding2007::gradientCellToYFace(grid, phi, grady);

  const auto &config = grid.config();
  PetscReal x_sum = 0.0;
  PetscInt x_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      const PetscReal exact =
          (2.0 * pi / config.Lx) * std::cos(2.0 * pi * x / config.Lx) *
          std::sin(2.0 * pi * y / config.Ly);
      const PetscReal error =
          PetscRealPart(readU(grid.velocityDM(), gradx, face_i, j)) - exact;
      x_sum += error * error;
      ++x_count;
    }
  }

  PetscReal y_sum = 0.0;
  PetscInt y_count = 0;
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact =
          (2.0 * pi / config.Ly) * std::sin(2.0 * pi * x / config.Lx) *
          std::cos(2.0 * pi * y / config.Ly);
      const PetscReal error =
          PetscRealPart(readV(grid.velocityDM(), grady, i, face_j)) - exact;
      y_sum += error * error;
      ++y_count;
    }
  }

  VecDestroy(&grady);
  VecDestroy(&gradx);
  VecDestroy(&phi);
  return {std::sqrt(x_sum / static_cast<PetscReal>(x_count)),
          std::sqrt(y_sum / static_cast<PetscReal>(y_count))};
}

FaceErrors periodicAverageErrors(PetscInt n) {
  ding2007::Grid grid = makeGrid(n, n);
  Vec phi = grid.createScalarLocal();
  Vec avgx = grid.createVelocityLocal();
  Vec avgy = grid.createVelocityLocal();
  checkPetsc(VecSet(avgx, 0.0), "VecSet(avgx)");
  checkPetsc(VecSet(avgy, 0.0), "VecSet(avgy)");

  fillManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::averageCellToXFace(grid, phi, avgx);
  ding2007::averageCellToYFace(grid, phi, avgy);

  const auto &config = grid.config();
  PetscReal x_sum = 0.0;
  PetscInt x_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      const PetscReal exact =
          std::sin(2.0 * pi * x / config.Lx) *
          std::sin(2.0 * pi * y / config.Ly);
      const PetscReal error =
          PetscRealPart(readU(grid.velocityDM(), avgx, face_i, j)) - exact;
      x_sum += error * error;
      ++x_count;
    }
  }

  PetscReal y_sum = 0.0;
  PetscInt y_count = 0;
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact =
          std::sin(2.0 * pi * x / config.Lx) *
          std::sin(2.0 * pi * y / config.Ly);
      const PetscReal error =
          PetscRealPart(readV(grid.velocityDM(), avgy, i, face_j)) - exact;
      y_sum += error * error;
      ++y_count;
    }
  }

  VecDestroy(&avgy);
  VecDestroy(&avgx);
  VecDestroy(&phi);
  return {std::sqrt(x_sum / static_cast<PetscReal>(x_count)),
          std::sqrt(y_sum / static_cast<PetscReal>(y_count))};
}

ErrorPair neumannLaplacianErrors(PetscInt n,
                                 ding2007::ScalarBCType scalar_bc =
                                     ding2007::ScalarBCType::NeumannZero) {
  ding2007::Grid grid =
      makeGrid(n, n, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  checkPetsc(VecSet(phi, 0.0), "VecSet(phi)");
  checkPetsc(VecSet(lap, 0.0), "VecSet(lap)");

  fillNeumannManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(scalar_bc), phi);
  ding2007::laplacianCell(grid, phi, lap);

  const auto &config = grid.config();
  const PetscReal k2 = neumannK2(config);
  PetscReal all_sum = 0.0;
  PetscReal boundary_sum = 0.0;
  PetscInt boundary_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact = -k2 * neumannPhi(config, x, y);
      const PetscReal error =
          PetscRealPart(readCell(grid.scalarDM(), lap, i, j)) - exact;
      all_sum += error * error;
      if (i == 0 || i == config.nx - 1 || j == 0 || j == config.ny - 1) {
        boundary_sum += error * error;
        ++boundary_count;
      }
    }
  }

  VecDestroy(&lap);
  VecDestroy(&phi);
  return {std::sqrt(all_sum / static_cast<PetscReal>(config.nx * config.ny)),
          std::sqrt(boundary_sum / static_cast<PetscReal>(boundary_count))};
}

FaceErrors neumannInteriorGradientErrors(PetscInt n) {
  ding2007::Grid grid =
      makeGrid(n, n, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  checkPetsc(VecSet(gradx, 0.0), "VecSet(gradx)");
  checkPetsc(VecSet(grady, 0.0), "VecSet(grady)");

  fillNeumannManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid,
                             scalarBoundary(ding2007::ScalarBCType::NeumannZero),
                             phi);
  ding2007::gradientCellToXFace(grid, phi, gradx);
  ding2007::gradientCellToYFace(grid, phi, grady);

  const auto &config = grid.config();
  PetscReal x_sum = 0.0;
  PetscInt x_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 1; face_i < config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      const PetscReal error =
          PetscRealPart(readU(grid.velocityDM(), gradx, face_i, j)) -
          neumannGradX(config, x, y);
      x_sum += error * error;
      ++x_count;
    }
  }

  PetscReal y_sum = 0.0;
  PetscInt y_count = 0;
  for (PetscInt face_j = 1; face_j < config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal error =
          PetscRealPart(readV(grid.velocityDM(), grady, i, face_j)) -
          neumannGradY(config, x, y);
      y_sum += error * error;
      ++y_count;
    }
  }

  VecDestroy(&grady);
  VecDestroy(&gradx);
  VecDestroy(&phi);
  return {std::sqrt(x_sum / static_cast<PetscReal>(x_count)),
          std::sqrt(y_sum / static_cast<PetscReal>(y_count))};
}

FaceErrors neumannAverageErrors(PetscInt n) {
  ding2007::Grid grid =
      makeGrid(n, n, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec avgx = grid.createVelocityLocal();
  Vec avgy = grid.createVelocityLocal();
  checkPetsc(VecSet(avgx, 0.0), "VecSet(avgx)");
  checkPetsc(VecSet(avgy, 0.0), "VecSet(avgy)");

  fillNeumannManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid,
                             scalarBoundary(ding2007::ScalarBCType::NeumannZero),
                             phi);
  ding2007::averageCellToXFace(grid, phi, avgx);
  ding2007::averageCellToYFace(grid, phi, avgy);

  const auto &config = grid.config();
  PetscReal x_sum = 0.0;
  PetscInt x_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      const PetscReal value =
          PetscRealPart(readU(grid.velocityDM(), avgx, face_i, j));
      expect(std::isfinite(value), "x-face average returned a non-finite value");
      const PetscReal error = value - neumannPhi(config, x, y);
      x_sum += error * error;
      ++x_count;
    }
  }

  PetscReal y_sum = 0.0;
  PetscInt y_count = 0;
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal value =
          PetscRealPart(readV(grid.velocityDM(), avgy, i, face_j));
      expect(std::isfinite(value), "y-face average returned a non-finite value");
      const PetscReal error = value - neumannPhi(config, x, y);
      y_sum += error * error;
      ++y_count;
    }
  }

  VecDestroy(&avgy);
  VecDestroy(&avgx);
  VecDestroy(&phi);
  return {std::sqrt(x_sum / static_cast<PetscReal>(x_count)),
          std::sqrt(y_sum / static_cast<PetscReal>(y_count))};
}

PetscReal neumannBiharmonicError(PetscInt n) {
  ding2007::Grid grid =
      makeGrid(n, n, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec bih = grid.createScalarLocal();
  checkPetsc(VecSet(phi, 0.0), "VecSet(phi)");
  checkPetsc(VecSet(bih, 0.0), "VecSet(bih)");

  fillNeumannManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid,
                             scalarBoundary(ding2007::ScalarBCType::NeumannZero),
                             phi);
  ding2007::biharmonicCell(grid, phi, bih);

  const auto &config = grid.config();
  const PetscReal exact_factor = neumannK2(config) * neumannK2(config);
  PetscReal sum = 0.0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact = exact_factor * neumannPhi(config, x, y);
      const PetscReal error =
          PetscRealPart(readCell(grid.scalarDM(), bih, i, j)) - exact;
      sum += error * error;
    }
  }

  VecDestroy(&bih);
  VecDestroy(&phi);
  return std::sqrt(sum / static_cast<PetscReal>(config.nx * config.ny));
}

PetscReal observedOrder(PetscReal coarse_error, PetscReal fine_error) {
  return std::log(coarse_error / fine_error) / std::log(2.0);
}

void testConstantScalarLaplacian() {
  ding2007::Grid grid = makeGrid(12, 10);
  Vec phi = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  fillConstantScalar(grid, phi, 2.75);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::laplacianCell(grid, phi, lap);
  expect(maxAbsCell(grid, lap) < 1.0e-12, "constant scalar Laplacian is nonzero");
  VecDestroy(&lap);
  VecDestroy(&phi);
}

void testConstantGradientAndAverages() {
  ding2007::Grid grid = makeGrid(10, 8);
  Vec phi = grid.createScalarLocal();
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  Vec avgx = grid.createVelocityLocal();
  Vec avgy = grid.createVelocityLocal();
  const PetscScalar constant = 6.125;

  fillConstantScalar(grid, phi, constant);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::gradientCellToXFace(grid, phi, gradx);
  ding2007::gradientCellToYFace(grid, phi, grady);
  ding2007::averageCellToXFace(grid, phi, avgx);
  ding2007::averageCellToYFace(grid, phi, avgy);

  expect(maxAbsU(grid, gradx) < 1.0e-12,
         "constant scalar x-face gradient is nonzero");
  expect(maxAbsV(grid, grady) < 1.0e-12,
         "constant scalar y-face gradient is nonzero");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      expect(std::abs(PetscRealPart(readU(grid.velocityDM(), avgx, face_i, j) -
                                    constant)) < 1.0e-12,
             "constant scalar x-face average changed value");
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(std::abs(PetscRealPart(readV(grid.velocityDM(), avgy, i, face_j) -
                                    constant)) < 1.0e-12,
             "constant scalar y-face average changed value");
    }
  }

  VecDestroy(&avgy);
  VecDestroy(&avgx);
  VecDestroy(&grady);
  VecDestroy(&gradx);
  VecDestroy(&phi);
}

void testPeriodicManufacturedLaplacian() {
  const PetscReal error = manufacturedLaplacianError(32);
  expect(error < 0.8, "periodic manufactured Laplacian error is too large");
}

void testSecondOrderConvergence() {
  const PetscReal coarse = manufacturedLaplacianError(32);
  const PetscReal fine = manufacturedLaplacianError(64);
  expect(coarse / fine > 3.8 && coarse / fine < 4.2,
         "manufactured Laplacian is not approximately second order");
}

void testPeriodicGradientAndAverageConvergence() {
  const FaceErrors grad_coarse = periodicGradientErrors(32);
  const FaceErrors grad_fine = periodicGradientErrors(64);
  const PetscReal grad_x_order = observedOrder(grad_coarse.x, grad_fine.x);
  const PetscReal grad_y_order = observedOrder(grad_coarse.y, grad_fine.y);

  const FaceErrors avg_coarse = periodicAverageErrors(32);
  const FaceErrors avg_fine = periodicAverageErrors(64);
  const PetscReal avg_x_order = observedOrder(avg_coarse.x, avg_fine.x);
  const PetscReal avg_y_order = observedOrder(avg_coarse.y, avg_fine.y);

  std::cout << std::setprecision(8)
            << "Periodic grad L2 x: n32=" << grad_coarse.x
            << " n64=" << grad_fine.x << " order=" << grad_x_order << '\n'
            << "Periodic grad L2 y: n32=" << grad_coarse.y
            << " n64=" << grad_fine.y << " order=" << grad_y_order << '\n'
            << "Periodic average L2 x-face: n32=" << avg_coarse.x
            << " n64=" << avg_fine.x << " order=" << avg_x_order << '\n'
            << "Periodic average L2 y-face: n32=" << avg_coarse.y
            << " n64=" << avg_fine.y << " order=" << avg_y_order << '\n';

  expect(grad_x_order > 1.85 && grad_x_order < 2.15,
         "periodic x-gradient convergence is not second order");
  expect(grad_y_order > 1.85 && grad_y_order < 2.15,
         "periodic y-gradient convergence is not second order");
  expect(avg_x_order > 1.85 && avg_x_order < 2.15,
         "periodic x-face average convergence is not second order");
  expect(avg_y_order > 1.85 && avg_y_order < 2.15,
         "periodic y-face average convergence is not second order");
}

void testDivGradMatchesLaplacian() {
  ding2007::Grid grid = makeGrid(18, 14);
  Vec phi = grid.createScalarLocal();
  Vec grad = grid.createVelocityLocal();
  Vec div_grad = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  checkPetsc(VecSet(grad, 0.0), "VecSet(grad)");

  fillManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::gradientCellToXFace(grid, phi, grad);
  ding2007::gradientCellToYFace(grid, phi, grad);
  ding2007::divergenceFaceToCell(grid, grad, div_grad);
  ding2007::laplacianCell(grid, phi, lap);

  PetscReal max_difference = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_difference = std::max(
          max_difference,
          std::abs(PetscRealPart(readCell(grid.scalarDM(), div_grad, i, j) -
                                 readCell(grid.scalarDM(), lap, i, j))));
    }
  }
  expect(max_difference < 1.0e-11, "div(grad(phi)) does not match Laplacian");

  VecDestroy(&lap);
  VecDestroy(&div_grad);
  VecDestroy(&grad);
  VecDestroy(&phi);
}

void testConstantFaceVelocityDivergence() {
  ding2007::Grid grid = makeGrid(9, 7);
  Vec velocity = grid.createVelocityLocal();
  Vec div = grid.createScalarLocal();
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j, 1.25);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid.velocityDM(), velocity, i, face_j, -0.75);
    }
  }

  ding2007::divergenceFaceToCell(grid, velocity, div);
  expect(maxAbsCell(grid, div) < 1.0e-12,
         "constant face velocity divergence is nonzero");

  VecDestroy(&div);
  VecDestroy(&velocity);
}

void testBiharmonicConsistency() {
  ding2007::Grid grid = makeGrid(16, 12);
  Vec phi = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  Vec lap_lap = grid.createScalarLocal();
  Vec bih = grid.createScalarLocal();

  fillManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             phi);
  ding2007::laplacianCell(grid, phi, lap);
  ding2007::fillScalarGhosts(grid, scalarBoundary(ding2007::ScalarBCType::Periodic),
                             lap);
  ding2007::laplacianCell(grid, lap, lap_lap);
  ding2007::biharmonicCell(grid, phi, bih);

  PetscReal max_difference = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_difference = std::max(
          max_difference,
          std::abs(PetscRealPart(readCell(grid.scalarDM(), bih, i, j) -
                                 readCell(grid.scalarDM(), lap_lap, i, j))));
    }
  }
  expect(max_difference < 1.0e-8, "biharmonicCell does not match L(L(phi))");

  VecDestroy(&bih);
  VecDestroy(&lap_lap);
  VecDestroy(&lap);
  VecDestroy(&phi);
}

void testNeumannConstantLaplacianNearBoundaries() {
  ding2007::Grid grid = makeGrid(11, 8, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  fillConstantScalar(grid, phi, -4.5);
  ding2007::fillScalarGhosts(grid,
                             scalarBoundary(ding2007::ScalarBCType::NeumannZero),
                             phi);
  ding2007::laplacianCell(grid, phi, lap);
  expect(maxAbsCell(grid, lap) < 1.0e-12,
         "Neumann constant scalar Laplacian is nonzero near boundaries");
  VecDestroy(&lap);
  VecDestroy(&phi);
}

void testNeumannManufacturedLaplacianConvergence() {
  const ErrorPair coarse = neumannLaplacianErrors(32);
  const ErrorPair fine = neumannLaplacianErrors(64);
  const PetscReal all_order = observedOrder(coarse.all, fine.all);
  const PetscReal boundary_order = observedOrder(coarse.boundary, fine.boundary);
  std::cout << std::setprecision(8)
            << "Neumann Laplacian L2 all: n32=" << coarse.all
            << " n64=" << fine.all << " order=" << all_order << '\n'
            << "Neumann Laplacian L2 boundary: n32=" << coarse.boundary
            << " n64=" << fine.boundary << " order=" << boundary_order
            << '\n';
  expect(all_order > 1.85 && all_order < 2.15,
         "Neumann manufactured Laplacian all-cell convergence is not second order");
  expect(boundary_order > 1.85 && boundary_order < 2.15,
         "Neumann manufactured Laplacian boundary-cell convergence is not second order");

  const ErrorPair symmetry = neumannLaplacianErrors(
      32, ding2007::ScalarBCType::SymmetryEven);
  expect(std::abs(symmetry.all - coarse.all) < 1.0e-13,
         "SymmetryEven Laplacian differs from NeumannZero for even reflection");
}

void testNeumannGradientBoundaryFacesAndConvergence() {
  ding2007::Grid grid =
      makeGrid(32, 32, ding2007::BoundaryType::ZeroNormalGradient);
  Vec phi = grid.createScalarLocal();
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  fillNeumannManufacturedScalar(grid, phi);
  ding2007::fillScalarGhosts(grid,
                             scalarBoundary(ding2007::ScalarBCType::NeumannZero),
                             phi);
  ding2007::gradientCellToXFace(grid, phi, gradx);
  ding2007::gradientCellToYFace(grid, phi, grady);

  PetscReal normal_max = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    normal_max =
        std::max(normal_max, std::abs(PetscRealPart(readU(grid.velocityDM(), gradx, 0, j))));
    normal_max = std::max(
        normal_max,
        std::abs(PetscRealPart(readU(grid.velocityDM(), gradx, grid.config().nx, j))));
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    normal_max =
        std::max(normal_max, std::abs(PetscRealPart(readV(grid.velocityDM(), grady, i, 0))));
    normal_max = std::max(
        normal_max,
        std::abs(PetscRealPart(readV(grid.velocityDM(), grady, i, grid.config().ny))));
  }
  expect(normal_max < 1.0e-12,
         "Neumann normal gradient is not zero at boundary faces");

  VecDestroy(&grady);
  VecDestroy(&gradx);
  VecDestroy(&phi);

  const FaceErrors coarse = neumannInteriorGradientErrors(32);
  const FaceErrors fine = neumannInteriorGradientErrors(64);
  const PetscReal x_order = observedOrder(coarse.x, fine.x);
  const PetscReal y_order = observedOrder(coarse.y, fine.y);
  std::cout << std::setprecision(8)
            << "Neumann interior grad L2 x: n32=" << coarse.x
            << " n64=" << fine.x << " order=" << x_order << '\n'
            << "Neumann interior grad L2 y: n32=" << coarse.y
            << " n64=" << fine.y << " order=" << y_order << '\n';
  expect(x_order > 1.85 && x_order < 2.15,
         "Neumann x-gradient interior convergence is not second order");
  expect(y_order > 1.85 && y_order < 2.15,
         "Neumann y-gradient interior convergence is not second order");
}

void testNeumannAverageFaceConvergence() {
  const FaceErrors coarse = neumannAverageErrors(32);
  const FaceErrors fine = neumannAverageErrors(64);
  const PetscReal x_order = observedOrder(coarse.x, fine.x);
  const PetscReal y_order = observedOrder(coarse.y, fine.y);
  std::cout << std::setprecision(8)
            << "Neumann average L2 x-face: n32=" << coarse.x
            << " n64=" << fine.x << " order=" << x_order << '\n'
            << "Neumann average L2 y-face: n32=" << coarse.y
            << " n64=" << fine.y << " order=" << y_order << '\n';
  expect(x_order > 1.85 && x_order < 2.15,
         "Neumann x-face average convergence is not second order");
  expect(y_order > 1.85 && y_order < 2.15,
         "Neumann y-face average convergence is not second order");
}

void testNeumannBiharmonicSmokeAndObservedConvergence() {
  const PetscReal coarse = neumannBiharmonicError(32);
  const PetscReal fine = neumannBiharmonicError(64);
  const PetscReal order = observedOrder(coarse, fine);
  std::cout << std::setprecision(8)
            << "Neumann biharmonic L2 all: n32=" << coarse << " n64=" << fine
            << " order=" << order << '\n';
  expect(std::isfinite(coarse) && std::isfinite(fine),
         "Neumann biharmonic produced a non-finite error");
  expect(fine < coarse,
         "Neumann biharmonic smoke test did not improve under refinement");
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
      std::cerr << "test_operators failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_operators must be run with exactly one MPI rank\n";
      return 1;
    }

    testConstantScalarLaplacian();
    testConstantGradientAndAverages();
    testPeriodicManufacturedLaplacian();
    testSecondOrderConvergence();
    testPeriodicGradientAndAverageConvergence();
    testDivGradMatchesLaplacian();
    testConstantFaceVelocityDivergence();
    testBiharmonicConsistency();
    testNeumannConstantLaplacianNearBoundaries();
    testNeumannManufacturedLaplacianConvergence();
    testNeumannGradientBoundaryFacesAndConvergence();
    testNeumannAverageFaceConvergence();
    testNeumannBiharmonicSmokeAndObservedConvergence();
  } catch (const std::exception &ex) {
    std::cerr << "test_operators exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
