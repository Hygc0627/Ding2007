#include "MaterialProperties.hpp"

#include <cmath>
#include <exception>
#include <iostream>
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

void expectNear(double value, double expected, double tol, const char *message) {
  if (std::abs(value - expected) > tol) {
    std::cerr << message << ": value=" << value << " expected=" << expected
              << " diff=" << std::abs(value - expected) << '\n';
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

double readAt(DM dm, Vec vec, PetscInt i, PetscInt j,
              DMStagStencilLocation location) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(vec, &values), "VecGetArrayRead");
  const double value = PetscRealPart(values[localIndex(dm, i, j, location)]);
  checkPetsc(VecRestoreArrayRead(vec, &values), "VecRestoreArrayRead");
  return value;
}

void writeAt(DM dm, Vec vec, PetscInt i, PetscInt j,
             DMStagStencilLocation location, double value) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray");
  values[localIndex(dm, i, j, location)] = value;
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray");
}

double readCell(const ding2007::Grid &grid, Vec vec, PetscInt i, PetscInt j) {
  return readAt(grid.scalarDM(), vec, i, j, DMSTAG_ELEMENT);
}

void writeCell(const ding2007::Grid &grid, Vec vec, PetscInt i, PetscInt j,
               double value) {
  writeAt(grid.scalarDM(), vec, i, j, DMSTAG_ELEMENT, value);
}

double readU(const ding2007::Grid &grid, Vec vec, PetscInt face_i,
             PetscInt j) {
  if (face_i == 0) {
    return readAt(grid.velocityDM(), vec, 0, j, DMSTAG_LEFT);
  }
  return readAt(grid.velocityDM(), vec, face_i - 1, j, DMSTAG_RIGHT);
}

double readV(const ding2007::Grid &grid, Vec vec, PetscInt i,
             PetscInt face_j) {
  if (face_j == 0) {
    return readAt(grid.velocityDM(), vec, i, 0, DMSTAG_DOWN);
  }
  return readAt(grid.velocityDM(), vec, i, face_j - 1, DMSTAG_UP);
}

ding2007::Grid makeGrid(PetscInt nx, PetscInt ny,
                        ding2007::BoundaryType boundary) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = boundary;
  config.y_boundary = boundary;
  return ding2007::Grid(config);
}

void fillConstantCell(const ding2007::Grid &grid, Vec vec, double value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, vec, i, j, value);
    }
  }
}

void fillLinearCell(const ding2007::Grid &grid, Vec vec) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, vec, i, j, 1.0 + static_cast<double>(i) +
                                  10.0 * static_cast<double>(j));
    }
  }
}

double linearValue(PetscInt i, PetscInt j) {
  return 1.0 + static_cast<double>(i) + 10.0 * static_cast<double>(j);
}

void testPurePhases() {
  ding2007::Grid grid = makeGrid(4, 3, ding2007::BoundaryType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  constexpr double rho_ratio = 1000.0;
  constexpr double mu_ratio = 50.0;

  fillConstantCell(grid, C, 1.0);
  ding2007::computeDensityCell(grid, C, rho_ratio, rho);
  ding2007::computeViscosityCell(grid, C, mu_ratio, eta);
  expectNear(readCell(grid, rho, 1, 1), 1.0, 1.0e-14, "C=1 rho was not one");
  expectNear(readCell(grid, eta, 1, 1), 1.0, 1.0e-14, "C=1 eta was not one");

  fillConstantCell(grid, C, 0.0);
  ding2007::computeDensityCell(grid, C, rho_ratio, rho);
  ding2007::computeViscosityCell(grid, C, mu_ratio, eta);
  expectNear(readCell(grid, rho, 2, 1), rho_ratio, 1.0e-14,
             "C=0 rho was not rhoRatio");
  expectNear(readCell(grid, eta, 2, 1), mu_ratio, 1.0e-14,
             "C=0 eta was not muRatio");

  VecDestroy(&eta);
  VecDestroy(&rho);
  VecDestroy(&C);
}

void testMidValueAndBeta() {
  ding2007::Grid grid =
      makeGrid(5, 4, ding2007::BoundaryType::ZeroNormalGradient);
  Vec C = grid.createScalarLocal();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec beta = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec C_mid = grid.createScalarLocal();
  constexpr double rho_ratio = 7.0;
  constexpr double mu_ratio = 3.0;

  fillConstantCell(grid, C, 0.5);
  ding2007::computeDensityCell(grid, C, rho_ratio, rho);
  ding2007::computeViscosityCell(grid, C, mu_ratio, eta);
  ding2007::computeBetaCell(grid, rho, beta);
  expectNear(readCell(grid, rho, 3, 2), 0.5 + 0.5 * rho_ratio, 1.0e-14,
             "C=0.5 rho was incorrect");
  expectNear(readCell(grid, eta, 3, 2), 0.5 + 0.5 * mu_ratio, 1.0e-14,
             "C=0.5 eta was incorrect");
  expectNear(readCell(grid, beta, 3, 2), 1.0 / (0.5 + 0.5 * rho_ratio),
             1.0e-14, "beta was not 1/rho");

  fillConstantCell(grid, C, 0.25);
  fillConstantCell(grid, C_np1, 0.75);
  ding2007::computeMidC(grid, C, C_np1, C_mid);
  expectNear(readCell(grid, C_mid, 4, 3), 0.75, 1.0e-14,
             "C_mid did not use the updated C_np1 value");

  VecDestroy(&C_mid);
  VecDestroy(&C_np1);
  VecDestroy(&beta);
  VecDestroy(&eta);
  VecDestroy(&rho);
  VecDestroy(&C);
}

void testFaceInterpolationNeumann() {
  ding2007::Grid grid =
      makeGrid(4, 3, ding2007::BoundaryType::ZeroNormalGradient);
  Vec rho = grid.createScalarLocal();
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  Vec betaX = grid.createVelocityLocal();
  Vec betaY = grid.createVelocityLocal();
  fillLinearCell(grid, rho);

  ding2007::computeDensityXFace(grid, rho, rhoX);
  ding2007::computeDensityYFace(grid, rho, rhoY);
  ding2007::computeBetaXFace(grid, rho, betaX);
  ding2007::computeBetaYFace(grid, rho, betaY);

  const double x_interior = 0.5 * (linearValue(1, 1) + linearValue(2, 1));
  const double y_interior = 0.5 * (linearValue(2, 0) + linearValue(2, 1));
  expectNear(readU(grid, rhoX, 2, 1), x_interior, 1.0e-14,
             "x-face density average was incorrect");
  expectNear(readV(grid, rhoY, 2, 1), y_interior, 1.0e-14,
             "y-face density average was incorrect");
  expectNear(readU(grid, betaX, 2, 1), 1.0 / x_interior, 1.0e-14,
             "x-face beta was incorrect");
  expectNear(readV(grid, betaY, 2, 1), 1.0 / y_interior, 1.0e-14,
             "y-face beta was incorrect");

  expectNear(readU(grid, rhoX, 0, 1), linearValue(0, 1), 1.0e-14,
             "left Neumann x-face density should equal adjacent cell");
  expectNear(readU(grid, rhoX, grid.config().nx, 1), linearValue(3, 1),
             1.0e-14, "right Neumann x-face density should equal adjacent cell");
  expectNear(readV(grid, rhoY, 2, 0), linearValue(2, 0), 1.0e-14,
             "bottom Neumann y-face density should equal adjacent cell");
  expectNear(readV(grid, rhoY, 2, grid.config().ny), linearValue(2, 2),
             1.0e-14, "top Neumann y-face density should equal adjacent cell");

  VecDestroy(&betaY);
  VecDestroy(&betaX);
  VecDestroy(&rhoY);
  VecDestroy(&rhoX);
  VecDestroy(&rho);
}

void testFaceInterpolationPeriodicAndCorner() {
  ding2007::Grid grid = makeGrid(4, 3, ding2007::BoundaryType::Periodic);
  Vec eta = grid.createScalarLocal();
  Vec etaX = grid.createVelocityLocal();
  Vec etaY = grid.createVelocityLocal();
  Vec etaCorner = grid.createScalarLocal();
  fillLinearCell(grid, eta);

  ding2007::computeViscosityXFace(grid, eta, etaX);
  ding2007::computeViscosityYFace(grid, eta, etaY);
  ding2007::computeViscosityCorner(grid, eta, etaCorner);

  expectNear(readU(grid, etaX, 0, 1),
             0.5 * (linearValue(3, 1) + linearValue(0, 1)), 1.0e-14,
             "periodic x-face viscosity average was incorrect");
  expectNear(readV(grid, etaY, 2, 0),
             0.5 * (linearValue(2, 2) + linearValue(2, 0)), 1.0e-14,
             "periodic y-face viscosity average was incorrect");
  expectNear(readCell(grid, etaCorner, 1, 1),
             0.25 * (linearValue(1, 1) + linearValue(2, 1) +
                     linearValue(1, 2) + linearValue(2, 2)),
             1.0e-14, "interior corner viscosity average was incorrect");
  expectNear(readCell(grid, etaCorner, 3, 2),
             0.25 * (linearValue(3, 2) + linearValue(0, 2) +
                     linearValue(3, 0) + linearValue(0, 0)),
             1.0e-14, "periodic corner viscosity average was incorrect");

  VecDestroy(&etaCorner);
  VecDestroy(&etaY);
  VecDestroy(&etaX);
  VecDestroy(&eta);
}

void testPositivity() {
  ding2007::Grid grid = makeGrid(8, 6, ding2007::BoundaryType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  constexpr double rho_ratio = 0.001;
  constexpr double mu_ratio = 100.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double c = static_cast<double>(i + j) /
                       static_cast<double>(grid.config().nx + grid.config().ny - 2);
      writeCell(grid, C, i, j, c);
    }
  }
  ding2007::computeDensityCell(grid, C, rho_ratio, rho);
  ding2007::computeViscosityCell(grid, C, mu_ratio, eta);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(readCell(grid, rho, i, j) > 0.0, "rho was not positive");
      expect(readCell(grid, eta, i, j) > 0.0, "eta was not positive");
    }
  }
  VecDestroy(&eta);
  VecDestroy(&rho);
  VecDestroy(&C);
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
      std::cerr << "test_material_properties failure: MPI_Comm_size failed\n";
      PetscFinalize();
      return 1;
    }
    if (mpi_size != 1) {
      std::cerr << "test_material_properties must run with exactly one MPI rank\n";
      PetscFinalize();
      return 1;
    }
    testPurePhases();
    testMidValueAndBeta();
    testFaceInterpolationNeumann();
    testFaceInterpolationPeriodicAndCorner();
    testPositivity();
  } catch (const std::exception &ex) {
    std::cerr << "test_material_properties exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }
  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
