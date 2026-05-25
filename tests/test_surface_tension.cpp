#include "Boundary.hpp"
#include "InterfaceBenchmarks.hpp"
#include "SurfaceTension.hpp"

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

PetscScalar readV(DM dm, Vec vec, PetscInt i, PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, vec, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, vec, i, face_j - 1, DMSTAG_UP);
}

ding2007::Grid makeGrid(PetscInt nx, PetscInt ny,
                        ding2007::BoundaryType type =
                            ding2007::BoundaryType::Periodic) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = type;
  config.y_boundary = type;
  return ding2007::Grid(config);
}

ding2007::BoundaryConfig makeBoundary(ding2007::ScalarBCType scalar_type,
                                      ding2007::VelocityBCType velocity_type) {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = scalar_type;
  boundary.scalarRight = scalar_type;
  boundary.scalarBottom = scalar_type;
  boundary.scalarTop = scalar_type;
  boundary.velocityLeft = velocity_type;
  boundary.velocityRight = velocity_type;
  boundary.velocityBottom = velocity_type;
  boundary.velocityTop = velocity_type;
  return boundary;
}

ding2007::BoundaryConfig periodicBoundary() {
  return makeBoundary(ding2007::ScalarBCType::Periodic,
                      ding2007::VelocityBCType::Periodic);
}

ding2007::BoundaryConfig neumannBoundary() {
  return makeBoundary(ding2007::ScalarBCType::NeumannZero,
                      ding2007::VelocityBCType::FreeSlipNoPenetration);
}

void fillConstant(const ding2007::Grid &grid, Vec C, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), C, i, j, value);
    }
  }
}

void fillOneDimensionalPeriodic(const ding2007::Grid &grid, Vec C,
                                PetscReal amplitude) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + amplitude * std::sin(2.0 * pi * x / config.Lx));
    }
  }
}

void fillSmoothPeriodic2D(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.08 * std::sin(2.0 * pi * x / config.Lx) *
                          std::cos(2.0 * pi * y / config.Ly));
    }
  }
}

void fillPhasePair(const ding2007::Grid &grid, Vec Cn, Vec Cnp1) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal base =
          0.5 + 0.07 * std::sin(2.0 * pi * x / config.Lx) *
                    std::cos(2.0 * pi * y / config.Ly);
      writeCell(grid.scalarDM(), Cn, i, j, base);
      writeCell(grid.scalarDM(), Cnp1, i, j,
                base + 0.02 * std::cos(4.0 * pi * x / config.Lx - 0.1) *
                           std::sin(2.0 * pi * y / config.Ly));
    }
  }
}

PetscReal bulkDerivativeS(PetscReal c) {
  return c * c * c - 1.5 * c * c + 0.5 * c;
}

PetscReal maxAbsForce(const ding2007::Grid &grid, Vec force) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(
          result, std::abs(PetscRealPart(readU(grid.velocityDM(), force, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readV(grid.velocityDM(), force, i, face_j))));
    }
  }
  return result;
}

PetscReal maxForceDifference(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(
          result,
          std::abs(PetscRealPart(readU(grid.velocityDM(), a, face_i, j) -
                                 readU(grid.velocityDM(), b, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result,
          std::abs(PetscRealPart(readV(grid.velocityDM(), a, i, face_j) -
                                 readV(grid.velocityDM(), b, i, face_j))));
    }
  }
  return result;
}

PetscReal maxAbsYForce(const ding2007::Grid &grid, Vec force) {
  PetscReal result = 0.0;
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readV(grid.velocityDM(), force, i, face_j))));
    }
  }
  return result;
}

PetscReal oneDimensionalForceError(PetscInt n) {
  ding2007::Grid grid = makeGrid(n, 8);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  const PetscReal Cn = 0.035;
  const PetscReal amplitude = 0.1;
  const PetscReal k = 2.0 * pi / grid.config().Lx;

  fillOneDimensionalPeriodic(grid, C, amplitude);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, Cn, mu);
  ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);

  PetscReal sum = 0.0;
  PetscInt count = 0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      const PetscReal c = 0.5 + amplitude * std::sin(k * x);
      const PetscReal mu_exact =
          bulkDerivativeS(c) + Cn * Cn * k * k * amplitude * std::sin(k * x);
      const PetscReal exact = mu_exact * amplitude * k * std::cos(k * x);
      const PetscReal error =
          PetscRealPart(readU(grid.velocityDM(), force, face_i, j)) - exact;
      sum += error * error;
      ++count;
    }
  }

  expect(maxAbsYForce(grid, force) < 1.0e-13,
         "1D periodic field produced nonzero y surface force");

  VecDestroy(&force);
  VecDestroy(&mu);
  VecDestroy(&C);
  return std::sqrt(sum / static_cast<PetscReal>(count));
}

void testConstantC() {
  ding2007::Grid grid = makeGrid(18, 14);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  fillConstant(grid, C, 0.37);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, 0.04, mu);
  ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal exact = bulkDerivativeS(0.37);
      expect(std::abs(PetscRealPart(readCell(grid.scalarDM(), mu, i, j)) - exact) <
                 1.0e-13,
             "constant C chemical potential did not equal S(C)");
    }
  }
  expect(maxAbsForce(grid, force) < 1.0e-13,
         "constant C produced nonzero surface force");

  VecDestroy(&force);
  VecDestroy(&mu);
  VecDestroy(&C);
}

void testOneDimensionalPeriodicConvergence() {
  const PetscReal coarse = oneDimensionalForceError(32);
  const PetscReal fine = oneDimensionalForceError(64);
  const PetscReal order = std::log(coarse / fine) / std::log(2.0);
  std::cout << std::setprecision(8)
            << "surface tension 1D periodic fx L2: n32=" << coarse
            << " n64=" << fine << " order=" << order << '\n';
  expect(order > 1.80 && order < 2.20,
         "surface tension 1D periodic force is not approximately second order");
}

void testPeriodicFiniteSmoke() {
  ding2007::Grid grid = makeGrid(24, 20);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  fillSmoothPeriodic2D(grid, C);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, 0.03, mu);
  ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);

  const PetscReal max_force = maxAbsForce(grid, force);
  std::cout << std::setprecision(8)
            << "surface tension smooth periodic max_force=" << max_force << '\n';
  expect(std::isfinite(max_force), "smooth periodic surface force was not finite");
  expect(max_force > 0.0, "smooth periodic surface force unexpectedly vanished");

  VecDestroy(&force);
  VecDestroy(&mu);
  VecDestroy(&C);
}

void testTanhDropletSanity() {
  ding2007::Grid grid = makeGrid(64, 64);
  const auto boundary = periodicBoundary();
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  const PetscReal Cn = 1.5 * grid.config().dx;
  const PetscReal radius = 0.18;
  const PetscReal cx = 0.5;
  const PetscReal cy = 0.5;
  ding2007::initializeTanhCircle(grid, C, cx, cy, radius, Cn, true);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, Cn, mu);
  ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);

  PetscReal max_force = 0.0;
  PetscReal bulk_force = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * grid.config().dx;
      const PetscReal r = std::hypot(x - cx, y - cy);
      const PetscReal value =
          std::abs(PetscRealPart(readU(grid.velocityDM(), force, face_i, j)));
      max_force = std::max(max_force, value);
      if (std::abs(r - radius) > 6.0 * Cn) {
        bulk_force = std::max(bulk_force, value);
      }
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      const PetscReal r = std::hypot(x - cx, y - cy);
      const PetscReal value =
          std::abs(PetscRealPart(readV(grid.velocityDM(), force, i, face_j)));
      max_force = std::max(max_force, value);
      if (std::abs(r - radius) > 6.0 * Cn) {
        bulk_force = std::max(bulk_force, value);
      }
    }
  }

  std::cout << std::setprecision(8)
            << "surface tension tanh droplet max_force=" << max_force
            << " bulk_max_force=" << bulk_force
            << " bulk_ratio=" << bulk_force / max_force << '\n';
  expect(std::isfinite(max_force) && max_force > 0.0,
         "tanh droplet max force was invalid");
  expect(std::isfinite(bulk_force), "tanh droplet bulk force was invalid");
  expect(bulk_force < 0.15 * max_force,
         "tanh droplet force was not localized near the interface");

  VecDestroy(&force);
  VecDestroy(&mu);
  VecDestroy(&C);
}

void testStaggeredForceUsesTimeAveragedPhaseForce() {
  ding2007::Grid grid = makeGrid(18, 16);
  const auto boundary = periodicBoundary();
  Vec Cn = grid.createScalarLocal();
  Vec Cnp1 = grid.createScalarLocal();
  Vec Cmid = grid.createScalarLocal();
  Vec mu_mid = grid.createScalarLocal();
  Vec force_mid = grid.createVelocityLocal();
  Vec mu_n = grid.createScalarLocal();
  Vec mu_np1 = grid.createScalarLocal();
  Vec force_n = grid.createVelocityLocal();
  Vec force_np1 = grid.createVelocityLocal();

  fillPhasePair(grid, Cn, Cnp1);
  ding2007::computeMidSurfaceTensionForce(grid, boundary, Cn, Cnp1, 0.04, Cmid,
                                          mu_mid, force_mid);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, Cn, 0.04,
                                                      mu_n);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, Cnp1, 0.04,
                                                      mu_np1);
  ding2007::computeSurfaceTensionForce(grid, boundary, Cn, mu_n, force_n);
  ding2007::computeSurfaceTensionForce(grid, boundary, Cnp1, mu_np1,
                                       force_np1);

  PetscReal max_cmid_error = 0.0;
  PetscReal max_mu_mid_error = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal expected_c =
          0.5 * PetscRealPart(readCell(grid.scalarDM(), Cn, i, j) +
                              readCell(grid.scalarDM(), Cnp1, i, j));
      max_cmid_error =
          std::max(max_cmid_error,
                   std::abs(PetscRealPart(readCell(grid.scalarDM(), Cmid, i, j)) -
                            expected_c));
      const PetscReal expected_mu =
          0.5 * PetscRealPart(readCell(grid.scalarDM(), mu_n, i, j) +
                              readCell(grid.scalarDM(), mu_np1, i, j));
      max_mu_mid_error = std::max(
          max_mu_mid_error,
          std::abs(PetscRealPart(readCell(grid.scalarDM(), mu_mid, i, j)) -
                   expected_mu));
    }
  }

  PetscReal max_force_error = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscReal expected_force =
          0.5 * PetscRealPart(readU(grid.velocityDM(), force_n, face_i, j) +
                              readU(grid.velocityDM(), force_np1, face_i, j));
      max_force_error = std::max(
          max_force_error,
          std::abs(PetscRealPart(readU(grid.velocityDM(), force_mid, face_i, j)) -
                   expected_force));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal expected_force =
          0.5 * PetscRealPart(readV(grid.velocityDM(), force_n, i, face_j) +
                              readV(grid.velocityDM(), force_np1, i, face_j));
      max_force_error = std::max(
          max_force_error,
          std::abs(PetscRealPart(readV(grid.velocityDM(), force_mid, i, face_j)) -
                   expected_force));
    }
  }

  std::cout << std::setprecision(8)
            << "surface tension staggered max_cmid_error=" << max_cmid_error
            << " max_mu_mid_error=" << max_mu_mid_error
            << " max_force_error=" << max_force_error << '\n';
  expect(max_cmid_error < 1.0e-14,
         "C_mid did not use the time average of C_n and C_np1");
  expect(max_mu_mid_error < 1.0e-13,
         "mu_mid did not use the time average of endpoint chemical potentials");
  expect(max_force_error < 1.0e-13,
         "staggered surface force did not match endpoint force average");

  VecDestroy(&force_np1);
  VecDestroy(&force_n);
  VecDestroy(&mu_np1);
  VecDestroy(&mu_n);
  VecDestroy(&force_mid);
  VecDestroy(&mu_mid);
  VecDestroy(&Cmid);
  VecDestroy(&Cnp1);
  VecDestroy(&Cn);
}

void testMidpointPhaseSurfaceForce() {
  ding2007::Grid grid = makeGrid(18, 16);
  const auto boundary = periodicBoundary();
  Vec Cn = grid.createScalarLocal();
  Vec Cnp1 = grid.createScalarLocal();
  Vec Cmid = grid.createScalarLocal();
  Vec mu_mid = grid.createScalarLocal();
  Vec force_mid = grid.createVelocityLocal();
  Vec mu_expected = grid.createScalarLocal();
  Vec force_expected = grid.createVelocityLocal();
  Vec Cmid_endpoint = grid.createScalarLocal();
  Vec mu_endpoint = grid.createScalarLocal();
  Vec force_endpoint = grid.createVelocityLocal();

  fillPhasePair(grid, Cn, Cnp1);
  ding2007::computeMidpointPhaseSurfaceTensionForce(
      grid, boundary, Cn, Cnp1, 0.04, Cmid, mu_mid, force_mid);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, Cmid,
                                                      0.04, mu_expected);
  ding2007::computeSurfaceTensionForce(grid, boundary, Cmid, mu_expected,
                                       force_expected);
  ding2007::computeMidSurfaceTensionForce(grid, boundary, Cn, Cnp1, 0.04,
                                          Cmid_endpoint, mu_endpoint,
                                          force_endpoint);

  PetscReal max_cmid_error = 0.0;
  PetscReal max_mu_error = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal expected_c =
          0.5 * PetscRealPart(readCell(grid.scalarDM(), Cn, i, j) +
                              readCell(grid.scalarDM(), Cnp1, i, j));
      max_cmid_error =
          std::max(max_cmid_error,
                   std::abs(PetscRealPart(readCell(grid.scalarDM(), Cmid, i, j)) -
                            expected_c));
      max_mu_error = std::max(
          max_mu_error,
          std::abs(PetscRealPart(readCell(grid.scalarDM(), mu_mid, i, j) -
                                 readCell(grid.scalarDM(), mu_expected, i, j))));
    }
  }
  const PetscReal force_error =
      maxForceDifference(grid, force_mid, force_expected);
  const PetscReal endpoint_delta =
      maxForceDifference(grid, force_mid, force_endpoint);
  std::cout << std::setprecision(8)
            << "surface tension midpoint max_cmid_error=" << max_cmid_error
            << " max_mu_error=" << max_mu_error
            << " max_force_error=" << force_error
            << " endpoint_delta=" << endpoint_delta << '\n';
  expect(max_cmid_error < 1.0e-14,
         "midpoint phase C_mid did not average C_n and C_np1");
  expect(max_mu_error < 1.0e-13,
         "midpoint phase mu did not equal mu(C_mid)");
  expect(force_error < 1.0e-13,
         "midpoint phase force did not equal mu(C_mid) grad(C_mid)");
  expect(endpoint_delta > 1.0e-10,
         "midpoint phase force unexpectedly matched endpoint-average force");

  VecDestroy(&force_endpoint);
  VecDestroy(&mu_endpoint);
  VecDestroy(&Cmid_endpoint);
  VecDestroy(&force_expected);
  VecDestroy(&mu_expected);
  VecDestroy(&force_mid);
  VecDestroy(&mu_mid);
  VecDestroy(&Cmid);
  VecDestroy(&Cnp1);
  VecDestroy(&Cn);
}

void testNeumannConstantNoFlux() {
  ding2007::Grid grid = makeGrid(18, 18, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = neumannBoundary();
  Vec C = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  fillConstant(grid, C, 0.42);
  ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, 0.04, mu);
  ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);
  expect(maxAbsForce(grid, force) < 1.0e-13,
         "Neumann constant C produced nonzero surface force");
  VecDestroy(&force);
  VecDestroy(&mu);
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
      std::cerr << "test_surface_tension failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_surface_tension must be run with exactly one MPI rank\n";
      return 1;
    }

    testConstantC();
    testOneDimensionalPeriodicConvergence();
    testPeriodicFiniteSmoke();
    testTanhDropletSanity();
    testStaggeredForceUsesTimeAveragedPhaseForce();
    testMidpointPhaseSurfaceForce();
    testNeumannConstantNoFlux();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_surface_tension failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
