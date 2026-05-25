#include "Boundary.hpp"
#include "MomentumPredictor.hpp"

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

ding2007::Grid makeXPeriodicYWallGrid(PetscInt n) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::NoSlipWall;
  return ding2007::Grid(config);
}

ding2007::BoundaryConfig xPeriodicYNoSlipBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  boundary.velocityBottom = ding2007::VelocityBCType::NoSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::NoSlipNoPenetration;
  return boundary;
}

void fillConstantCell(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid, vec, i, j, value);
    }
  }
}

void fillPressureField(const ding2007::Grid &grid, Vec pressure) {
  const PetscReal k = 2.0 * pi;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * grid.config().dy;
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * grid.config().dx;
      writeCell(grid, pressure, i, j, std::sin(k * x) + 0.5 * std::cos(k * y));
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

void fillSmoothVelocity(const ding2007::Grid &grid, Vec velocity) {
  zeroVelocity(grid, velocity);
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      writeU(grid, velocity, face_i, j,
             0.6 * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y) +
                 0.25 * std::cos(4.0 * pi * y));
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeV(grid, velocity, i, face_j,
             0.4 * std::cos(2.0 * pi * x) * std::sin(2.0 * pi * y) +
                 0.15 * std::sin(4.0 * pi * x));
    }
  }
}

void fillCouetteVelocity(const ding2007::Grid &grid, Vec velocity,
                         PetscScalar wall_u) {
  zeroVelocity(grid, velocity);
  const auto &config = grid.config();
  const PetscScalar gamma = 2.0 * wall_u / config.Ly;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscScalar y = (static_cast<PetscScalar>(j) + 0.5) * config.dy;
    const PetscScalar u = gamma * (y - 0.5 * config.Ly);
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      writeU(grid, velocity, face_i, j, u);
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      writeV(grid, velocity, i, face_j, 0.0);
    }
  }
}

PetscReal streamFunction(PetscInt i, PetscInt j, PetscInt nx, PetscInt ny) {
  return std::sin(2.0 * pi * static_cast<PetscReal>(i) /
                  static_cast<PetscReal>(nx)) *
         std::sin(2.0 * pi * static_cast<PetscReal>(j) /
                  static_cast<PetscReal>(ny));
}

void fillDiscreteDivergenceFreeVelocity(const ding2007::Grid &grid,
                                        Vec velocity) {
  zeroVelocity(grid, velocity);
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      writeU(grid, velocity, face_i, j,
             (streamFunction(face_i, j + 1, config.nx, config.ny) -
              streamFunction(face_i, j, config.nx, config.ny)) /
                 config.dy);
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      writeV(grid, velocity, i, face_j,
             -(streamFunction(i + 1, face_j, config.nx, config.ny) -
               streamFunction(i, face_j, config.nx, config.ny)) /
                 config.dx);
    }
  }
}

void fillVariableCellFields(const ding2007::Grid &grid, Vec rho, Vec eta) {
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

PetscInt uRow(const ding2007::Grid &grid, PetscInt face_i, PetscInt j) {
  return j * (grid.config().nx + 1) + face_i;
}

PetscInt vRow(const ding2007::Grid &grid, PetscInt i, PetscInt face_j) {
  return (grid.config().nx + 1) * grid.config().ny + face_j * grid.config().nx + i;
}

Vec createSeqVelocityVec(const ding2007::Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF,
                          ding2007::stokesVelocityDofCount(grid), &vec),
             "VecCreateSeq");
  return vec;
}

void localToSeq(const ding2007::Grid &grid, Vec local, Vec seq) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(seq, &values), "VecGetArray(seq)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      values[uRow(grid, face_i, j)] = readU(grid, local, face_i, j);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      values[vRow(grid, i, face_j)] = readV(grid, local, i, face_j);
    }
  }
  checkPetsc(VecRestoreArray(seq, &values), "VecRestoreArray(seq)");
}

void seqToLocal(const ding2007::Grid &grid, Vec seq, Vec local) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &values), "VecGetArrayRead(seq)");
  zeroVelocity(grid, local);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, local, face_i, j, values[uRow(grid, face_i, j)]);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, local, i, face_j, values[vRow(grid, i, face_j)]);
    }
  }
  checkPetsc(VecRestoreArrayRead(seq, &values), "VecRestoreArrayRead(seq)");
}

PetscReal maxVelocityDifference(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(result, std::abs(PetscRealPart(readU(grid, a, face_i, j) -
                                                       readU(grid, b, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(result, std::abs(PetscRealPart(readV(grid, a, i, face_j) -
                                                       readV(grid, b, i, face_j))));
    }
  }
  return result;
}

PetscReal maxVelocityAbs(const ding2007::Grid &grid, Vec vec) {
  Vec zero = grid.createVelocityLocal();
  zeroVelocity(grid, zero);
  const PetscReal result = maxVelocityDifference(grid, vec, zero);
  VecDestroy(&zero);
  return result;
}

void applyComponentLaplacian(const ding2007::Grid &grid,
                             const ding2007::BoundaryConfig &boundary,
                             Vec velocity, Vec lap) {
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  zeroVelocity(grid, lap);
  const auto &config = grid.config();
  const PetscReal idx2 = 1.0 / (config.dx * config.dx);
  const PetscReal idy2 = 1.0 / (config.dy * config.dy);
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscScalar center = readU(grid, velocity, face_i, j);
      writeU(grid, lap, face_i, j,
             (readU(grid, velocity, face_i + 1, j) - 2.0 * center +
              readU(grid, velocity, face_i - 1, j)) *
                     idx2 +
                 (readU(grid, velocity, face_i, j + 1) - 2.0 * center +
                  readU(grid, velocity, face_i, j - 1)) *
                     idy2);
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscScalar center = readV(grid, velocity, i, face_j);
      writeV(grid, lap, i, face_j,
             (readV(grid, velocity, i + 1, face_j) - 2.0 * center +
              readV(grid, velocity, i - 1, face_j)) *
                     idx2 +
                 (readV(grid, velocity, i, face_j + 1) - 2.0 * center +
                  readV(grid, velocity, i, face_j - 1)) *
                     idy2);
    }
  }
}

PetscReal kineticEnergy(const ding2007::Grid &grid, Vec velocity) {
  PetscReal energy = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i < grid.config().nx; ++face_i) {
      const PetscReal u = PetscRealPart(readU(grid, velocity, face_i, j));
      energy += 0.5 * u * u * grid.config().dx * grid.config().dy;
    }
  }
  for (PetscInt face_j = 0; face_j < grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal v = PetscRealPart(readV(grid, velocity, i, face_j));
      energy += 0.5 * v * v * grid.config().dx * grid.config().dy;
    }
  }
  return energy;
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

void testConstantVelocityPeriodic() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec L = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillConstantVelocity(grid, un, 0.7, -0.2);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);

  ding2007::applyFullVariableViscosityOperator(grid, boundary, eta, un, L);
  expect(maxVelocityAbs(grid, L) < 1.0e-12,
         "constant periodic velocity produced nonzero viscous operator");
  const auto info =
      ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                     0.01, 10.0, ustar);
  const PetscReal max_change = maxVelocityDifference(grid, un, ustar);
  std::cout << "momentum constant velocity ksp_it=" << info.iterations
            << " max_change=" << max_change
            << " ksp_res=" << info.residualNorm << '\n';
  expect(max_change < 1.0e-9,
         "constant periodic Stokes predictor changed velocity");

  VecDestroy(&ustar);
  VecDestroy(&L);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testMatrixApplyConsistency() {
  ding2007::Grid grid = makeGrid(7);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec L = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  Vec velocity_seq = createSeqVelocityVec(grid);
  Vec mat_seq = createSeqVelocityVec(grid);
  Vec mat_local = grid.createVelocityLocal();
  const double dt = 0.025;
  const double Re = 3.0;
  fillVariableCellFields(grid, rho, eta);
  fillSmoothVelocity(grid, velocity);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  ding2007::applyFullVariableViscosityOperator(grid, boundary, eta, velocity, L);

  Mat A = nullptr;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF,
                             ding2007::stokesVelocityDofCount(grid),
                             ding2007::stokesVelocityDofCount(grid), 25, nullptr,
                             &A),
             "MatCreateSeqAIJ");
  ding2007::assembleStokesPredictorMatrix(grid, boundary, rho, eta, dt, Re, A);
  localToSeq(grid, velocity, velocity_seq);
  checkPetsc(MatMult(A, velocity_seq, mat_seq), "MatMult(Stokes)");
  seqToLocal(grid, mat_seq, mat_local);

  Vec rhs_zero = grid.createVelocityLocal();
  zeroVelocity(grid, rhs_zero);
  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, velocity,
                                       rhs_zero, rhs_zero, dt, Re, expected);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, expected, face_i, j,
             readU(grid, expected, face_i, j) -
                 (1.0 / Re) * readU(grid, L, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, expected, i, face_j,
             readV(grid, expected, i, face_j) -
                 (1.0 / Re) * readV(grid, L, i, face_j));
    }
  }
  const PetscReal diff = maxVelocityDifference(grid, expected, mat_local);
  std::cout << std::setprecision(8)
            << "momentum matrix/apply max_diff=" << diff << '\n';
  expect(diff < 1.0e-9, "Stokes matrix did not match apply formula");

  VecDestroy(&rhs_zero);
  MatDestroy(&A);
  VecDestroy(&mat_local);
  VecDestroy(&mat_seq);
  VecDestroy(&velocity_seq);
  VecDestroy(&expected);
  VecDestroy(&L);
  VecDestroy(&velocity);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testPressureGradientSubtractsFromRHS() {
  ding2007::Grid grid = makeGrid(10);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec rhs_base = grid.createVelocityLocal();
  Vec rhs_pressure = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, velocity);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  fillPressureField(grid, pressure);

  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, velocity,
                                       force, body, 0.01, 2.0, rhs_base);
  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, velocity,
                                       force, body, 0.01, 2.0, rhs_pressure,
                                       pressure);

  PetscReal max_error = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      const PetscInt right = face_i % grid.config().nx;
      const PetscInt left = (face_i - 1 + grid.config().nx) % grid.config().nx;
      const PetscScalar gradp =
          (readCell(grid, pressure, right, j) - readCell(grid, pressure, left, j)) /
          grid.config().dx;
      const PetscScalar diff =
          readU(grid, rhs_pressure, face_i, j) - readU(grid, rhs_base, face_i, j);
      max_error = std::max(max_error,
                           std::abs(PetscRealPart(diff + gradp)));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscInt top = face_j % grid.config().ny;
      const PetscInt bottom = (face_j - 1 + grid.config().ny) % grid.config().ny;
      const PetscScalar gradp =
          (readCell(grid, pressure, i, top) -
           readCell(grid, pressure, i, bottom)) /
          grid.config().dy;
      const PetscScalar diff =
          readV(grid, rhs_pressure, i, face_j) - readV(grid, rhs_base, i, face_j);
      max_error = std::max(max_error,
                           std::abs(PetscRealPart(diff + gradp)));
    }
  }
  std::cout << std::setprecision(8)
            << "momentum RHS pressure-gradient max_error=" << max_error << '\n';
  expect(max_error < 1.0e-12,
         "old pressure gradient was not subtracted from momentum RHS");

  VecDestroy(&rhs_pressure);
  VecDestroy(&rhs_base);
  VecDestroy(&pressure);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&velocity);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testXPeriodicYWallMatrixApplyConsistency() {
  ding2007::Grid grid = makeXPeriodicYWallGrid(7);
  const auto boundary = xPeriodicYNoSlipBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec L = grid.createVelocityLocal();
  Vec expected = grid.createVelocityLocal();
  Vec velocity_seq = createSeqVelocityVec(grid);
  Vec mat_seq = createSeqVelocityVec(grid);
  Vec mat_local = grid.createVelocityLocal();
  const double dt = 0.025;
  const double Re = 3.0;
  fillVariableCellFields(grid, rho, eta);
  fillSmoothVelocity(grid, velocity);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  ding2007::applyFullVariableViscosityOperator(grid, boundary, eta, velocity, L);

  Mat A = nullptr;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF,
                             ding2007::stokesVelocityDofCount(grid),
                             ding2007::stokesVelocityDofCount(grid), 25, nullptr,
                             &A),
             "MatCreateSeqAIJ");
  ding2007::assembleStokesPredictorMatrix(grid, boundary, rho, eta, dt, Re, A);
  localToSeq(grid, velocity, velocity_seq);
  checkPetsc(MatMult(A, velocity_seq, mat_seq), "MatMult(x-periodic y-wall Stokes)");
  seqToLocal(grid, mat_seq, mat_local);

  Vec rhs_zero = grid.createVelocityLocal();
  zeroVelocity(grid, rhs_zero);
  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, velocity,
                                       rhs_zero, rhs_zero, dt, Re, expected);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(grid, expected, face_i, j,
             readU(grid, expected, face_i, j) -
                 (1.0 / Re) * readU(grid, L, face_i, j));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(grid, expected, i, face_j,
             readV(grid, expected, i, face_j) -
                 (1.0 / Re) * readV(grid, L, i, face_j));
    }
  }
  const PetscReal diff = maxVelocityDifference(grid, expected, mat_local);
  std::cout << std::setprecision(8)
            << "momentum x-periodic y-wall matrix/apply max_diff=" << diff
            << '\n';
  expect(diff < 1.0e-9,
         "x-periodic y-wall Stokes matrix did not match apply formula");

  VecDestroy(&rhs_zero);
  MatDestroy(&A);
  VecDestroy(&mat_local);
  VecDestroy(&mat_seq);
  VecDestroy(&velocity_seq);
  VecDestroy(&expected);
  VecDestroy(&L);
  VecDestroy(&velocity);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testMovingWallCouettePreserved() {
  ding2007::Grid grid = makeXPeriodicYWallGrid(12);
  auto boundary = xPeriodicYNoSlipBoundary();
  boundary.wallVelocityUBottom = -1.0;
  boundary.wallVelocityUTop = 1.0;
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillCouetteVelocity(grid, un, 1.0);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);

  const auto info =
      ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                     0.01, 0.1, ustar);
  const PetscReal max_change = maxVelocityDifference(grid, un, ustar);
  std::cout << std::setprecision(8)
            << "momentum moving-wall Couette max_change=" << max_change
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';
  expect(max_change < 1.0e-9,
         "moving-wall Couette flow was not preserved by Stokes predictor");

  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testMovingWallRHSBoundaryContribution() {
  ding2007::Grid grid = makeXPeriodicYWallGrid(10);
  auto boundary = xPeriodicYNoSlipBoundary();
  boundary.wallVelocityUBottom = -0.75;
  boundary.wallVelocityUTop = 0.5;
  const PetscReal Re = 4.0;
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec rhs = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);

  ding2007::assembleStokesPredictorRHS(grid, boundary, rho, eta, un, force,
                                       body, 0.01, Re, rhs);

  PetscReal max_error = 0.0;
  const PetscReal inv_re_dy2 =
      1.0 / (Re * grid.config().dy * grid.config().dy);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    PetscReal expected = 0.0;
    if (j == 0) {
      expected += 2.0 * boundary.wallVelocityUBottom * inv_re_dy2;
    }
    if (j == grid.config().ny - 1) {
      expected += 2.0 * boundary.wallVelocityUTop * inv_re_dy2;
    }
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      max_error = std::max(
          max_error,
          std::abs(PetscRealPart(readU(grid, rhs, face_i, j) - expected)));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      max_error = std::max(
          max_error, std::abs(PetscRealPart(readV(grid, rhs, i, face_j))));
    }
  }
  std::cout << std::setprecision(8)
            << "momentum moving-wall RHS boundary max_error=" << max_error
            << '\n';
  expect(max_error < 1.0e-10,
         "moving-wall RHS boundary contribution has wrong sign or scale");

  VecDestroy(&rhs);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testCrossTermNonzero() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec eta = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec full = grid.createVelocityLocal();
  Vec scalar_lap = grid.createVelocityLocal();
  fillConstantCell(grid, eta, 1.0);
  fillSmoothVelocity(grid, velocity);
  ding2007::applyFullVariableViscosityOperator(grid, boundary, eta, velocity,
                                               full);
  applyComponentLaplacian(grid, boundary, velocity, scalar_lap);
  const PetscReal diff = maxVelocityDifference(grid, full, scalar_lap);
  std::cout << std::setprecision(8)
            << "momentum cross-term full-minus-scalar-lap max_diff=" << diff
            << '\n';
  expect(diff > 1.0, "full viscous operator collapsed to scalar Laplacian");
  VecDestroy(&scalar_lap);
  VecDestroy(&full);
  VecDestroy(&velocity);
  VecDestroy(&eta);
}

void testDivergenceFreeConstantViscosityReduction() {
  ding2007::Grid grid = makeGrid(12);
  const auto boundary = periodicBoundary();
  Vec eta = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec full = grid.createVelocityLocal();
  Vec scalar_lap = grid.createVelocityLocal();
  fillConstantCell(grid, eta, 1.0);
  fillDiscreteDivergenceFreeVelocity(grid, velocity);
  ding2007::applyFullVariableViscosityOperator(grid, boundary, eta, velocity,
                                               full);
  applyComponentLaplacian(grid, boundary, velocity, scalar_lap);
  const PetscReal diff = maxVelocityDifference(grid, full, scalar_lap);
  std::cout << std::setprecision(8)
            << "momentum divergence-free full-minus-lap max_diff=" << diff
            << '\n';
  expect(diff < 1.0e-9,
         "constant-viscosity full operator did not reduce to vector Laplacian");
  VecDestroy(&scalar_lap);
  VecDestroy(&full);
  VecDestroy(&velocity);
  VecDestroy(&eta);
}

void testViscousDamping() {
  ding2007::Grid grid = makeGrid(10);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  fillDiscreteDivergenceFreeVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  const PetscReal before = kineticEnergy(grid, un);
  const auto info =
      ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                     0.02, 5.0, ustar);
  const PetscReal after = kineticEnergy(grid, ustar);
  std::cout << std::setprecision(8)
            << "momentum damping energy_before=" << before
            << " energy_after=" << after << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';
  expect(after < before, "Stokes predictor did not damp kinetic energy");
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testVariableViscosityPredictorFinite() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillVariableCellFields(grid, rho, eta);
  fillSmoothVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  const auto info =
      ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                     0.01, 4.0, ustar);
  const PetscReal max_value = maxVelocityAbs(grid, ustar);
  std::cout << std::setprecision(8)
            << "momentum variable viscosity max_ustar=" << max_value
            << " ksp_reason=" << static_cast<int>(info.reason)
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';
  expect(std::isfinite(max_value), "variable-viscosity predictor produced NaN");
  expect(info.reason > 0, "variable-viscosity predictor did not converge");
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testForceResponse() {
  ding2007::Grid grid = makeGrid(8);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  zeroVelocity(grid, force);
  fillConstantVelocity(grid, body, 0.25, 0.0);
  ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                 0.02, 10.0, ustar);
  PetscReal avg_u = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i < grid.config().nx; ++face_i) {
      avg_u += PetscRealPart(readU(grid, ustar, face_i, j));
    }
  }
  avg_u /= static_cast<PetscReal>(grid.config().nx * grid.config().ny);
  std::cout << std::setprecision(8)
            << "momentum force response avg_u=" << avg_u << '\n';
  expect(avg_u > 0.0, "Stokes predictor did not respond in force direction");
  VecDestroy(&ustar);
  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&un);
  VecDestroy(&eta);
  VecDestroy(&rho);
}

void testWallNoPenetrationZero() {
  ding2007::Grid grid = makeGrid(8, ding2007::BoundaryType::FreeSlipWall);
  const auto boundary = wallBoundary();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec un = grid.createVelocityLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();
  Vec ustar = grid.createVelocityLocal();
  fillConstantCell(grid, rho, 1.0);
  fillConstantCell(grid, eta, 1.0);
  zeroVelocity(grid, un);
  zeroVelocity(grid, force);
  zeroVelocity(grid, body);
  ding2007::solveStokesPredictor(grid, boundary, rho, eta, un, force, body,
                                 0.01, 5.0, ustar);
  expect(maxVelocityAbs(grid, ustar) < 1.0e-12,
         "zero wall Stokes predictor produced nonzero velocity");
  expect(maxWallNormalVelocity(grid, ustar) < 1.0e-14,
         "wall normal velocity was not zero");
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
      std::cerr << "test_momentum_predictor failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_momentum_predictor must be run with exactly one MPI rank\n";
      return 1;
    }

    testConstantVelocityPeriodic();
    testMatrixApplyConsistency();
    testPressureGradientSubtractsFromRHS();
    testXPeriodicYWallMatrixApplyConsistency();
    testMovingWallCouettePreserved();
    testMovingWallRHSBoundaryContribution();
    testCrossTermNonzero();
    testDivergenceFreeConstantViscosityReduction();
    testViscousDamping();
    testVariableViscosityPredictorFinite();
    testForceResponse();
    testWallNoPenetrationZero();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_momentum_predictor failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
