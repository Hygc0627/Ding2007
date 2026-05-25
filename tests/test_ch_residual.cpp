#include "Boundary.hpp"
#include "CHResidual.hpp"
#include "WENO5.hpp"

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

void fillZeroVelocity(const ding2007::Grid &grid, Vec velocity);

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

ding2007::Grid makeGrid(PetscInt n, ding2007::BoundaryType type) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.25;
  config.Ly = 0.75;
  config.dx = config.Lx / static_cast<PetscReal>(config.nx);
  config.dy = config.Ly / static_cast<PetscReal>(config.ny);
  config.nghost = 3;
  config.x_boundary = type;
  config.y_boundary = type;
  return ding2007::Grid(config);
}

ding2007::BoundaryConfig scalarBoundary(ding2007::ScalarBCType type) {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = type;
  boundary.scalarRight = type;
  boundary.scalarBottom = type;
  boundary.scalarTop = type;
  boundary.velocityLeft = type == ding2007::ScalarBCType::Periodic
                              ? ding2007::VelocityBCType::Periodic
                              : ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityRight = boundary.velocityLeft;
  boundary.velocityBottom = boundary.velocityLeft;
  boundary.velocityTop = boundary.velocityLeft;
  return boundary;
}

void fillConstantCell(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), vec, i, j, value);
    }
  }
}

void fillPeriodicC(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.15 * std::sin(2.0 * pi * x / config.Lx) *
                          std::cos(2.0 * pi * y / config.Ly));
    }
  }
}

void fillNeumannC(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.15 * std::cos(pi * x / config.Lx) *
                          std::cos(pi * y / config.Ly));
    }
  }
}

PetscReal observedOrder(PetscReal coarse, PetscReal fine) {
  return std::log(coarse / fine) / std::log(2.0);
}

PetscReal manufacturedNeumannC(const ding2007::GridConfig &config, PetscReal x,
                               PetscReal y) {
  return 0.5 + 0.08 * std::cos(pi * x / config.Lx) *
                   std::cos(pi * y / config.Ly);
}

PetscReal exactCHResidualNeumann(const ding2007::GridConfig &config,
                                 PetscReal x, PetscReal y, PetscReal Pe,
                                 PetscReal Cn) {
  const PetscReal amplitude = 0.08;
  const PetscReal kx = pi / config.Lx;
  const PetscReal ky = pi / config.Ly;
  const PetscReal k2 = kx * kx + ky * ky;
  const PetscReal cosx = std::cos(kx * x);
  const PetscReal cosy = std::cos(ky * y);
  const PetscReal sinx = std::sin(kx * x);
  const PetscReal siny = std::sin(ky * y);
  const PetscReal phi = cosx * cosy;
  const PetscReal c = 0.5 + amplitude * phi;
  const PetscReal lap_c = -k2 * amplitude * phi;
  const PetscReal bih_c = k2 * k2 * amplitude * phi;
  const PetscReal grad_c_sq =
      amplitude * amplitude *
      (kx * kx * sinx * sinx * cosy * cosy +
       ky * ky * cosx * cosx * siny * siny);

  const PetscReal mobility = c * (1.0 - c);
  const PetscReal mobility_prime = 1.0 - 2.0 * c;
  const PetscReal q = 3.0 * c * c - 3.0 * c + 0.5 + Cn * Cn * k2;
  const PetscReal q_prime = 6.0 * c - 3.0;
  const PetscReal f = mobility * q;
  const PetscReal f_prime = mobility_prime * q + mobility * q_prime;
  const PetscReal div_m_grad_mu = f * lap_c + f_prime * grad_c_sq;

  const PetscReal a1 = ding2007::defaultCHSplitA1;
  const PetscReal a2 = Cn * Cn / 8.0;
  const PetscReal split = a1 * lap_c - a2 * bih_c;
  return (div_m_grad_mu - split) / Pe;
}

ErrorPair neumannFullCHResidualErrors(PetscInt n) {
  ding2007::Grid grid =
      makeGrid(n, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::NeumannZero);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec residual = grid.createScalarLocal();
  fillZeroVelocity(grid, velocity);
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j, manufacturedNeumannC(config, x, y));
    }
  }

  constexpr PetscReal Pe = 7.5;
  constexpr PetscReal Cn = 0.03;
  ding2007::computeCHExplicitResidual(grid, boundary, C, velocity, Pe, Cn,
                                      residual);

  PetscReal all_sum = 0.0;
  PetscReal boundary_sum = 0.0;
  PetscInt boundary_count = 0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact = exactCHResidualNeumann(config, x, y, Pe, Cn);
      const PetscReal error =
          PetscRealPart(readCell(grid.scalarDM(), residual, i, j)) - exact;
      all_sum += error * error;
      if (i == 0 || i == config.nx - 1 || j == 0 || j == config.ny - 1) {
        boundary_sum += error * error;
        ++boundary_count;
      }
    }
  }

  VecDestroy(&residual);
  VecDestroy(&velocity);
  VecDestroy(&C);
  return {std::sqrt(all_sum / static_cast<PetscReal>(config.nx * config.ny)),
          std::sqrt(boundary_sum / static_cast<PetscReal>(boundary_count))};
}

void fillZeroVelocity(const ding2007::Grid &grid, Vec velocity) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j, 0.0);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid.velocityDM(), velocity, i, face_j, 0.0);
    }
  }
}

void fillConstantVelocity(const ding2007::Grid &grid, Vec velocity,
                          PetscScalar u0, PetscScalar v0) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j, u0);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid.velocityDM(), velocity, i, face_j, v0);
    }
  }
}

void fillPeriodicDivergenceFreeVelocity(const ding2007::Grid &grid,
                                        Vec velocity) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j,
             0.35 * std::sin(2.0 * pi * y / config.Ly));
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeV(grid.velocityDM(), velocity, i, face_j,
             0.25 * std::cos(2.0 * pi * x / config.Lx));
    }
  }
}

PetscReal maxAbsCell(const ding2007::Grid &grid, Vec vec) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(result, std::abs(PetscRealPart(readCell(
                                    grid.scalarDM(), vec, i, j))));
    }
  }
  return result;
}

PetscReal sumCellsVolumeWeighted(const ding2007::Grid &grid, Vec vec) {
  PetscReal sum = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      sum += PetscRealPart(readCell(grid.scalarDM(), vec, i, j)) *
             grid.config().dx * grid.config().dy;
    }
  }
  return sum;
}

void expectAllFinite(const ding2007::Grid &grid, Vec vec,
                     const char *message) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(std::isfinite(PetscRealPart(readCell(grid.scalarDM(), vec, i, j))),
             message);
    }
  }
}

void testConstantResidualZero() {
  ding2007::Grid grid = makeGrid(18, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec residual = grid.createScalarLocal();
  fillConstantCell(grid, C, 0.37);
  fillZeroVelocity(grid, velocity);
  ding2007::computeCHExplicitResidual(grid, boundary, C, velocity, 10.0, 0.02,
                                      residual);
  expect(maxAbsCell(grid, residual) < 1.0e-11,
         "A(C,0) was nonzero for constant C");
  VecDestroy(&residual);
  VecDestroy(&velocity);
  VecDestroy(&C);
}

void testConstantAdvectionZero() {
  ding2007::Grid grid = makeGrid(18, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec flux_x = grid.createVelocityLocal();
  Vec flux_y = grid.createVelocityLocal();
  Vec div_uc = grid.createScalarLocal();
  fillConstantCell(grid, C, 0.42);
  fillConstantVelocity(grid, velocity, 0.7, -0.2);
  fillZeroVelocity(grid, flux_x);
  fillZeroVelocity(grid, flux_y);
  ding2007::fillPhaseGhostsForWENO(grid, boundary, C);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, flux_x, flux_y);
  ding2007::divergencePhaseFlux(grid, flux_x, flux_y, div_uc);
  expect(maxAbsCell(grid, div_uc) < 1.0e-12,
         "div(uC) was nonzero for constant C and constant periodic velocity");
  VecDestroy(&div_uc);
  VecDestroy(&flux_y);
  VecDestroy(&flux_x);
  VecDestroy(&velocity);
  VecDestroy(&C);
}

void testPeriodicAdvectionConservation() {
  ding2007::Grid grid = makeGrid(24, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec flux_x = grid.createVelocityLocal();
  Vec flux_y = grid.createVelocityLocal();
  Vec div_uc = grid.createScalarLocal();
  fillPeriodicC(grid, C);
  fillPeriodicDivergenceFreeVelocity(grid, velocity);
  fillZeroVelocity(grid, flux_x);
  fillZeroVelocity(grid, flux_y);
  ding2007::fillPhaseGhostsForWENO(grid, boundary, C);
  ding2007::computePhaseFluxWENO5(grid, C, velocity, flux_x, flux_y);
  ding2007::divergencePhaseFlux(grid, flux_x, flux_y, div_uc);
  expect(std::abs(sumCellsVolumeWeighted(grid, div_uc)) < 1.0e-13,
         "periodic conservative div(uC) did not sum to zero");
  VecDestroy(&div_uc);
  VecDestroy(&flux_y);
  VecDestroy(&flux_x);
  VecDestroy(&velocity);
  VecDestroy(&C);
}

void testNoFluxDiffusiveConservation() {
  ding2007::Grid grid =
      makeGrid(24, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::NeumannZero);
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec div_m_grad_mu = grid.createScalarLocal();
  fillNeumannC(grid, C);
  ding2007::computeChemicalPotential(grid, boundary, C, 0.02, mu);
  ding2007::computeCHDiffusiveFluxDivergence(grid, boundary, C, mu,
                                             div_m_grad_mu);
  expect(std::abs(sumCellsVolumeWeighted(grid, div_m_grad_mu)) < 1.0e-12,
         "no-flux div(M grad(mu)) did not sum to zero");
  VecDestroy(&div_m_grad_mu);
  VecDestroy(&mu);
  VecDestroy(&C);
}

void testNeumannFullCHResidualConvergence() {
  const ErrorPair coarse = neumannFullCHResidualErrors(32);
  const ErrorPair fine = neumannFullCHResidualErrors(64);
  const PetscReal all_order = observedOrder(coarse.all, fine.all);
  const PetscReal boundary_order = observedOrder(coarse.boundary, fine.boundary);
  std::cout << std::setprecision(8)
            << "Neumann full CH residual L2 all: n32=" << coarse.all
            << " n64=" << fine.all << " order=" << all_order << '\n'
            << "Neumann full CH residual L2 boundary: n32="
            << coarse.boundary << " n64=" << fine.boundary
            << " order=" << boundary_order << '\n';
  expect(all_order > 1.85 && all_order < 2.15,
         "Neumann full CH residual all-cell convergence is not second order");
  expect(boundary_order > 1.85 && boundary_order < 2.15,
         "Neumann full CH residual boundary-cell convergence is not second order");
}

void testChemicalPotentialConstant() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  const PetscScalar c0 = 0.3;
  const PetscScalar expected = c0 * c0 * c0 - 1.5 * c0 * c0 + 0.5 * c0;
  fillConstantCell(grid, C, c0);
  ding2007::computeChemicalPotential(grid, boundary, C, 0.04, mu);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(std::abs(PetscRealPart(readCell(grid.scalarDM(), mu, i, j) -
                                    expected)) < 1.0e-12,
             "constant chemical potential did not equal S(C)");
    }
  }
  VecDestroy(&mu);
  VecDestroy(&C);
}

void testMobilitySanity() {
  ding2007::Grid grid = makeGrid(4, ding2007::BoundaryType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec M = grid.createScalarLocal();
  fillConstantCell(grid, C, 0.0);
  writeCell(grid.scalarDM(), C, 0, 0, 0.0);
  writeCell(grid.scalarDM(), C, 1, 0, 1.0);
  writeCell(grid.scalarDM(), C, 2, 0, 0.5);
  ding2007::computeMobility(grid, C, M);
  expect(std::abs(PetscRealPart(readCell(grid.scalarDM(), M, 0, 0))) < 1.0e-12,
         "M(0) was nonzero");
  expect(std::abs(PetscRealPart(readCell(grid.scalarDM(), M, 1, 0))) < 1.0e-12,
         "M(1) was nonzero");
  expect(std::abs(PetscRealPart(readCell(grid.scalarDM(), M, 2, 0)) - 0.25) <
             1.0e-12,
         "M(0.5) did not equal 0.25");
  VecDestroy(&M);
  VecDestroy(&C);
}

void testResidualFiniteOutput() {
  ding2007::Grid grid = makeGrid(24, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec residual = grid.createScalarLocal();
  fillPeriodicC(grid, C);
  fillPeriodicDivergenceFreeVelocity(grid, velocity);
  ding2007::computeCHExplicitResidual(grid, boundary, C, velocity, 12.0, 0.02,
                                      residual);
  expectAllFinite(grid, residual, "CH residual produced non-finite output");
  const PetscReal norm = maxAbsCell(grid, residual);
  expect(norm > 1.0e-10 && norm < 1.0e4,
         "CH residual norm was outside a reasonable smoke-test range");
  VecDestroy(&residual);
  VecDestroy(&velocity);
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
      std::cerr << "test_ch_residual failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_ch_residual must be run with exactly one MPI rank\n";
      return 1;
    }

    testConstantResidualZero();
    testConstantAdvectionZero();
    testPeriodicAdvectionConservation();
    testNoFluxDiffusiveConservation();
    testNeumannFullCHResidualConvergence();
    testChemicalPotentialConstant();
    testMobilitySanity();
    testResidualFiniteOutput();
  } catch (const std::exception &ex) {
    std::cerr << "test_ch_residual exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
