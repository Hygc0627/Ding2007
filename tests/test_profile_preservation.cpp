#include "Boundary.hpp"
#include "Grid.hpp"
#include "ProfilePreservation.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double sqrt2 = 1.41421356237309504880168872420969808;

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

PetscScalar readCell(const ding2007::Grid &grid, Vec vec, PetscInt i,
                     PetscInt j) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(vec, &values), "VecGetArrayRead");
  const PetscScalar value =
      values[localIndex(grid.scalarDM(), i, j, DMSTAG_ELEMENT)];
  checkPetsc(VecRestoreArrayRead(vec, &values), "VecRestoreArrayRead");
  return value;
}

void writeCell(const ding2007::Grid &grid, Vec vec, PetscInt i, PetscInt j,
               PetscScalar value) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray");
  values[localIndex(grid.scalarDM(), i, j, DMSTAG_ELEMENT)] = value;
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray");
}

ding2007::Grid makeGrid(PetscInt n, ding2007::BoundaryType boundary_type =
                                         ding2007::BoundaryType::Periodic) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = boundary_type;
  config.y_boundary = boundary_type;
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

ding2007::BoundaryConfig neumannBoundary() {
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

double maxAbs(const ding2007::Grid &grid, Vec vec) {
  double max_value = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_value =
          std::max(max_value, std::abs(PetscRealPart(readCell(grid, vec, i, j))));
    }
  }
  return max_value;
}

void testSignedDistanceInverseTanh() {
  ding2007::Grid grid = makeGrid(16);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec phi = grid.createScalarLocal();
  const double Cn = 0.04;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx - 0.5;
      const double c = 0.5 * (1.0 + std::tanh(x / (2.0 * sqrt2 * Cn)));
      writeCell(grid, C, i, j, c);
    }
  }
  ding2007::computeSignedDistanceFromPhase(grid, boundary, C, Cn, 1.0e-16,
                                           phi);
  double max_error = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 2; i < grid.config().nx - 2; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx - 0.5;
      max_error = std::max(
          max_error, std::abs(PetscRealPart(readCell(grid, phi, i, j)) - x));
    }
  }
  expect(max_error < 1.0e-10,
         "signed-distance inverse did not recover tanh coordinate");
  VecDestroy(&phi);
  VecDestroy(&C);
}

void testConstantProfileRhsVanishes() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec rhs = grid.createScalarLocal();
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, C, i, j, 0.5);
    }
  }
  ding2007::applyProfilePreservationRHS(grid, boundary, C, 0.03, 1.0e-16,
                                        rhs);
  expect(maxAbs(grid, rhs) < 1.0e-12,
         "constant profile produced nonzero preservation RHS");
  VecDestroy(&rhs);
  VecDestroy(&C);
}

double equilibriumTanhRhsMax(PetscInt n) {
  ding2007::Grid grid = makeGrid(n, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = neumannBoundary();
  Vec C = grid.createScalarLocal();
  Vec rhs = grid.createScalarLocal();
  const double Cn = 0.04;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx - 0.5;
      const double c = 0.5 * (1.0 + std::tanh(x / (2.0 * sqrt2 * Cn)));
      writeCell(grid, C, i, j, c);
    }
  }
  ding2007::applyProfilePreservationRHS(grid, boundary, C, Cn, 1.0e-16,
                                        rhs);
  const double result = maxAbs(grid, rhs);
  VecDestroy(&rhs);
  VecDestroy(&C);
  return result;
}

void testEquilibriumTanhProfileRhsSmallAndConvergent() {
  const double coarse = equilibriumTanhRhsMax(64);
  const double fine = equilibriumTanhRhsMax(128);
  const double order = std::log(coarse / fine) / std::log(2.0);
  std::cout << "profile preservation tanh RHS max coarse=" << coarse
            << " fine=" << fine << " order=" << order << '\n';
  expect(fine < 0.05, "equilibrium tanh profile produced large preservation RHS");
  expect(order > 1.5,
         "equilibrium tanh profile RHS does not converge under refinement");
}

void testPeriodicMassConservation() {
  ding2007::Grid grid = makeGrid(24);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
      writeCell(grid, C, i, j,
                0.5 + 0.18 * std::sin(2.0 * pi * x) *
                          std::cos(2.0 * pi * y));
    }
  }
  ding2007::ProfilePreservationParams params;
  params.Cn = 0.03;
  params.pseudoTimeStep = 0.01 * grid.config().dx;
  params.tolerance = 0.0;
  params.maxIterations = 3;
  params.zeta = 1.0e-16;
  const auto info =
      ding2007::preserveInterfaceProfile(grid, boundary, params, C);
  std::cout << "profile preservation mass before=" << info.massBefore
            << " after=" << info.massAfter
            << " residual=" << info.residual << '\n';
  expect(std::abs(info.massAfter - info.massBefore) < 1.0e-11,
         "periodic profile preservation did not conserve mass");
  expect(info.iterations == 3, "profile preservation stopped unexpectedly");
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
      PetscFinalize();
      std::cerr << "test_profile_preservation failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr
          << "test_profile_preservation must be run with exactly one MPI rank\n";
      return 1;
    }
    testSignedDistanceInverseTanh();
    testConstantProfileRhsVanishes();
    testEquilibriumTanhProfileRhsSmallAndConvergent();
    testPeriodicMassConservation();
  } catch (const std::exception &ex) {
    std::cerr << "test_profile_preservation failure: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }
  PetscFinalize();
  return 0;
}
