#include "Boundary.hpp"
#include "WENO5.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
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
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = boundary;
  config.y_boundary = boundary;
  return ding2007::Grid(config);
}

ding2007::Grid makeXPeriodicYWallGrid(PetscInt nx, PetscInt ny) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::ZeroNormalGradient;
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

ding2007::BoundaryConfig xPeriodicYWallBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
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

void fillPolynomialC(const ding2007::Grid &grid, Vec C) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), C, i, j,
                1.0 + 0.1 * static_cast<double>(i) +
                    0.01 * static_cast<double>(i * i) +
                    0.2 * static_cast<double>(j));
    }
  }
}

void fillSmoothPeriodicC(const ding2007::Grid &grid, Vec C) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.25 + std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y));
    }
  }
}

void fillConstantVelocity(const ding2007::Grid &grid, Vec velocity,
                          PetscScalar u_value, PetscScalar v_value) {
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j, u_value);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid.velocityDM(), velocity, i, face_j, v_value);
    }
  }
}

double observedOrder(double coarse, double fine) {
  return std::log(coarse / fine) / std::log(2.0);
}

double periodicBoundaryFaceError(PetscInt n) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  ding2007::Grid grid = makeGrid(n, n);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec fluxX = grid.createVelocityLocal();
  Vec fluxY = grid.createVelocityLocal();

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      const double half_kdx = pi * grid.config().dx / grid.config().Lx;
      const double cell_average =
          std::sin(2.0 * pi * x / grid.config().Lx) *
          std::cos(2.0 * pi * y / grid.config().Ly) *
          std::sin(half_kdx) / half_kdx;
      writeCell(grid.scalarDM(), C, i, j, cell_average);
    }
  }
  ding2007::fillPhaseGhostsForWENO(grid, periodicBoundary(), C);
  fillConstantVelocity(grid, velocity, 1.0, 0.0);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, fluxX, fluxY);

  double sum = 0.0;
  PetscInt count = 0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    const PetscInt boundary_faces[] = {0, grid.config().nx};
    for (PetscInt face_i : boundary_faces) {
      const double x = static_cast<double>(face_i) * grid.config().dx;
      const double exact =
          std::sin(2.0 * pi * x / grid.config().Lx) *
          std::cos(2.0 * pi * y / grid.config().Ly);
      const double error =
          PetscRealPart(readU(grid.velocityDM(), fluxX, face_i, j)) - exact;
      sum += error * error;
      ++count;
    }
  }

  VecDestroy(&fluxY);
  VecDestroy(&fluxX);
  VecDestroy(&velocity);
  VecDestroy(&C);
  return std::sqrt(sum / static_cast<double>(count));
}

double wallAdjacentTangentialFaceError(PetscInt n) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  ding2007::Grid grid = makeXPeriodicYWallGrid(n, n);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec fluxX = grid.createVelocityLocal();
  Vec fluxY = grid.createVelocityLocal();

  const double half_kdx = pi * grid.config().dx / grid.config().Lx;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      const double cell_average =
          std::sin(2.0 * pi * x / grid.config().Lx) *
          std::cos(pi * y / grid.config().Ly) * std::sin(half_kdx) / half_kdx;
      writeCell(grid.scalarDM(), C, i, j, cell_average);
    }
  }

  ding2007::fillPhaseGhostsForWENO(grid, xPeriodicYWallBoundary(), C);
  fillConstantVelocity(grid, velocity, 1.0, 0.0);
  ding2007::applyVelocityBoundary(grid, xPeriodicYWallBoundary(), velocity);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, fluxX, fluxY);

  double sum = 0.0;
  PetscInt count = 0;
  const PetscInt adjacent_rows[] = {0, grid.config().ny - 1};
  for (PetscInt j : adjacent_rows) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const double x = static_cast<double>(face_i) * grid.config().dx;
      const double exact = std::sin(2.0 * pi * x / grid.config().Lx) *
                           std::cos(pi * y / grid.config().Ly);
      const double error =
          PetscRealPart(readU(grid.velocityDM(), fluxX, face_i, j)) - exact;
      sum += error * error;
      ++count;
    }
  }

  VecDestroy(&fluxY);
  VecDestroy(&fluxX);
  VecDestroy(&velocity);
  VecDestroy(&C);
  return std::sqrt(sum / static_cast<double>(count));
}

void testUpwindSign() {
  ding2007::Grid grid = makeGrid(8, 6);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec fluxX = nullptr;
  Vec fluxY = nullptr;
  checkPetsc(VecDuplicate(velocity, &fluxX), "VecDuplicate(fluxX)");
  checkPetsc(VecDuplicate(velocity, &fluxY), "VecDuplicate(fluxY)");

  fillPolynomialC(grid, C);
  ding2007::fillPhaseGhostsForWENO(grid, periodicBoundary(), C);
  fillConstantVelocity(grid, velocity, 1.0, 0.0);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, fluxX, fluxY);

  const PetscInt face_i = 3;
  const PetscInt j = 2;
  const PetscInt i_left = face_i - 1;
  const double expected_left =
      ding2007::weno5LeftFace(PetscRealPart(readCell(grid.scalarDM(), C, i_left - 2, j)),
                              PetscRealPart(readCell(grid.scalarDM(), C, i_left - 1, j)),
                              PetscRealPart(readCell(grid.scalarDM(), C, i_left, j)),
                              PetscRealPart(readCell(grid.scalarDM(), C, i_left + 1, j)),
                              PetscRealPart(readCell(grid.scalarDM(), C, i_left + 2, j)));
  expect(std::abs(PetscRealPart(readU(grid.velocityDM(), fluxX, face_i, j)) -
                  expected_left) < 1.0e-12,
         "positive x-face velocity did not use left WENO state");

  fillConstantVelocity(grid, velocity, -2.0, 0.0);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, fluxX, fluxY);
  const double expected_right =
      -2.0 * ding2007::weno5RightFace(
                 PetscRealPart(readCell(grid.scalarDM(), C, i_left - 1, j)),
                 PetscRealPart(readCell(grid.scalarDM(), C, i_left, j)),
                 PetscRealPart(readCell(grid.scalarDM(), C, i_left + 1, j)),
                 PetscRealPart(readCell(grid.scalarDM(), C, i_left + 2, j)),
                 PetscRealPart(readCell(grid.scalarDM(), C, i_left + 3, j)));
  expect(std::abs(PetscRealPart(readU(grid.velocityDM(), fluxX, face_i, j)) -
                  expected_right) < 1.0e-12,
         "negative x-face velocity did not use right WENO state");

  VecDestroy(&fluxY);
  VecDestroy(&fluxX);
  VecDestroy(&velocity);
  VecDestroy(&C);
}

void testPeriodicBoundaryFaceConvergence() {
  const double coarse = periodicBoundaryFaceError(32);
  const double fine = periodicBoundaryFaceError(64);
  const double order = observedOrder(coarse, fine);
  std::cout << std::setprecision(8)
            << "Periodic boundary WENO x-face L2: n32=" << coarse
            << " n64=" << fine << " order=" << order << '\n';
  expect(order > 4.7,
         "periodic boundary WENO x-face convergence is not fifth order");
}

void testWallAdjacentTangentialFaceConvergence() {
  const double coarse = wallAdjacentTangentialFaceError(32);
  const double fine = wallAdjacentTangentialFaceError(64);
  const double order = observedOrder(coarse, fine);
  std::cout << std::setprecision(8)
            << "Wall-adjacent tangential WENO x-face L2: n32=" << coarse
            << " n64=" << fine << " order=" << order << '\n';
  expect(order > 4.7,
         "wall-adjacent tangential WENO x-face convergence is not fifth order");
}

void testConservativePeriodicFlux() {
  ding2007::Grid grid = makeGrid(24, 20);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec fluxX = grid.createVelocityLocal();
  Vec fluxY = grid.createVelocityLocal();
  Vec divFlux = grid.createScalarLocal();

  fillSmoothPeriodicC(grid, C);
  ding2007::fillPhaseGhostsForWENO(grid, periodicBoundary(), C);
  fillConstantVelocity(grid, velocity, 0.8, -0.35);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, fluxX, fluxY);
  ding2007::divergencePhaseFlux(grid, fluxX, fluxY, divFlux);

  double integral = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      integral += PetscRealPart(readCell(grid.scalarDM(), divFlux, i, j)) *
                  grid.config().dx * grid.config().dy;
    }
  }
  expect(std::abs(integral) < 1.0e-12,
         "periodic phase flux divergence is not conservative");

  VecDestroy(&divFlux);
  VecDestroy(&fluxY);
  VecDestroy(&fluxX);
  VecDestroy(&velocity);
  VecDestroy(&C);
}

void testNoPenetrationWallFlux() {
  ding2007::Grid grid = makeGrid(6, 5, ding2007::BoundaryType::ZeroNormalGradient);
  Vec fluxX = grid.createVelocityLocal();
  Vec fluxY = grid.createVelocityLocal();

  checkPetsc(VecSet(fluxX, 9.0), "VecSet(fluxX)");
  checkPetsc(VecSet(fluxY, 8.0), "VecSet(fluxY)");
  ding2007::imposeNoPenetrationPhaseFlux(grid, wallBoundary(), fluxX, fluxY);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(std::abs(PetscRealPart(readU(grid.velocityDM(), fluxX, 0, j))) <
               1.0e-14,
           "left wall phase flux is not zero");
    expect(std::abs(PetscRealPart(readU(grid.velocityDM(), fluxX, grid.config().nx,
                                        j))) < 1.0e-14,
           "right wall phase flux is not zero");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(std::abs(PetscRealPart(readV(grid.velocityDM(), fluxY, i, 0))) <
               1.0e-14,
           "bottom wall phase flux is not zero");
    expect(std::abs(PetscRealPart(readV(grid.velocityDM(), fluxY, i,
                                        grid.config().ny))) < 1.0e-14,
           "top wall phase flux is not zero");
  }

  VecDestroy(&fluxX);
  VecDestroy(&fluxY);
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
      std::cerr << "test_phase_flux failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_phase_flux must be run with exactly one MPI rank\n";
      return 1;
    }

    testUpwindSign();
    testPeriodicBoundaryFaceConvergence();
    testWallAdjacentTangentialFaceConvergence();
    testConservativePeriodicFlux();
    testNoPenetrationWallFlux();
  } catch (const std::exception &ex) {
    std::cerr << "test_phase_flux exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
