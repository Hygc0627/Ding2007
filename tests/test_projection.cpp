#include "Boundary.hpp"
#include "Operators.hpp"
#include "Projection.hpp"
#include "VariablePoisson.hpp"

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

ding2007::Grid makeGrid(PetscInt n, ding2007::BoundaryType boundary_type) {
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
      writeCell(grid.scalarDM(), vec, i, j, value);
    }
  }
}

void fillVariableDensity(const ding2007::Grid &grid, Vec rho) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), rho, i, j,
                1.0 + 0.25 * std::cos(2.0 * pi * x / config.Lx) *
                          std::cos(2.0 * pi * y / config.Ly));
    }
  }
}

void fillPressureField(const ding2007::Grid &grid, Vec pressure) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), pressure, i, j,
                std::sin(2.0 * pi * x / config.Lx) *
                    std::cos(2.0 * pi * y / config.Ly) +
                0.25 * std::cos(4.0 * pi * x / config.Lx - 0.2) *
                    std::sin(2.0 * pi * y / config.Ly));
    }
  }
}

void fillNonDivergenceFreeVelocity(const ding2007::Grid &grid, Vec velocity) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
      const PetscScalar u =
          0.9 * std::sin(2.0 * pi * x / config.Lx) *
              std::cos(2.0 * pi * y / config.Ly) +
          0.35 * std::cos(4.0 * pi * x / config.Lx + 0.3) *
              std::sin(2.0 * pi * y / config.Ly);
      writeU(grid.velocityDM(), velocity, face_i, j, u);
    }
  }

  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscScalar v =
          0.4 * std::cos(2.0 * pi * x / config.Lx) *
              std::sin(2.0 * pi * y / config.Ly) +
          0.2 * std::sin(2.0 * pi * x / config.Lx - 0.1) *
              std::cos(4.0 * pi * y / config.Ly);
      writeV(grid.velocityDM(), velocity, i, face_j, v);
    }
  }
}

void fillDiscreteDivergenceFreeVelocity(const ding2007::Grid &grid,
                                        Vec velocity) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j,
             0.8 * std::sin(2.0 * pi * y / config.Ly));
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeV(grid.velocityDM(), velocity, i, face_j,
             0.6 * std::cos(2.0 * pi * x / config.Lx));
    }
  }
}

PetscReal maxAbsCell(const ding2007::Grid &grid, Vec vec) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readCell(grid.scalarDM(), vec, i, j))));
    }
  }
  return result;
}

PetscReal maxDivergence(const ding2007::Grid &grid,
                        const ding2007::BoundaryConfig &boundary,
                        Vec velocity) {
  Vec div = grid.createScalarLocal();
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  ding2007::divergenceFaceToCell(grid, velocity, div);
  const PetscReal result = maxAbsCell(grid, div);
  VecDestroy(&div);
  return result;
}

PetscReal pressureMean(const ding2007::Grid &grid, Vec pressure) {
  PetscReal sum = 0.0;
  PetscReal volume = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      sum += PetscRealPart(readCell(grid.scalarDM(), pressure, i, j)) *
             grid.config().dx * grid.config().dy;
      volume += grid.config().dx * grid.config().dy;
    }
  }
  return sum / volume;
}

PetscReal referencePressure(const ding2007::Grid &grid, Vec pressure) {
  return PetscRealPart(readCell(grid.scalarDM(), pressure, 0, 0));
}

void removeReferencePressure(const ding2007::Grid &grid, Vec pressure) {
  const PetscScalar reference = readCell(grid.scalarDM(), pressure, 0, 0);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), pressure, i, j,
                readCell(grid.scalarDM(), pressure, i, j) - reference);
    }
  }
}

PetscReal maxVelocityDifference(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      result = std::max(
          result, std::abs(PetscRealPart(readU(grid.velocityDM(), a, face_i, j) -
                                         readU(grid.velocityDM(), b, face_i, j))));
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readV(grid.velocityDM(), a, i, face_j) -
                                         readV(grid.velocityDM(), b, i, face_j))));
    }
  }
  return result;
}

PetscInt rowId(const ding2007::Grid &grid, PetscInt i, PetscInt j) {
  return j * grid.config().nx + i;
}

Vec createSeqCellVec(const ding2007::Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, grid.config().nx * grid.config().ny,
                          &vec),
             "VecCreateSeq");
  return vec;
}

Mat createSeqCellMatrix(const ding2007::Grid &grid) {
  Mat A = nullptr;
  const PetscInt n = grid.config().nx * grid.config().ny;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 5, nullptr, &A),
             "MatCreateSeqAIJ");
  return A;
}

void localToSeq(const ding2007::Grid &grid, Vec local, Vec seq) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(seq, &values), "VecGetArray(seq)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      values[rowId(grid, i, j)] = readCell(grid.scalarDM(), local, i, j);
    }
  }
  checkPetsc(VecRestoreArray(seq, &values), "VecRestoreArray(seq)");
}

void seqToLocal(const ding2007::Grid &grid, Vec seq, Vec local) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &values), "VecGetArrayRead(seq)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), local, i, j, values[rowId(grid, i, j)]);
    }
  }
  checkPetsc(VecRestoreArrayRead(seq, &values), "VecRestoreArrayRead(seq)");
}

PetscReal maxCellDifference(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result = std::max(
          result, std::abs(PetscRealPart(readCell(grid.scalarDM(), a, i, j) -
                                         readCell(grid.scalarDM(), b, i, j))));
    }
  }
  return result;
}

PetscReal maxWallNormalVelocity(const ding2007::Grid &grid, Vec velocity) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    result = std::max(result, std::abs(PetscRealPart(
                                  readU(grid.velocityDM(), velocity, 0, j))));
    result = std::max(result, std::abs(PetscRealPart(readU(
                                  grid.velocityDM(), velocity, grid.config().nx, j))));
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    result = std::max(result, std::abs(PetscRealPart(
                                  readV(grid.velocityDM(), velocity, i, 0))));
    result = std::max(result, std::abs(PetscRealPart(readV(
                                  grid.velocityDM(), velocity, i, grid.config().ny))));
  }
  return result;
}

void testDensityPoissonMatMultConsistency() {
  ding2007::Grid grid = makeGrid(14, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();
  Vec apply_out = grid.createScalarLocal();
  Vec mat_out_local = grid.createScalarLocal();
  Vec pressure_seq = createSeqCellVec(grid);
  Vec mat_out_seq = createSeqCellVec(grid);
  Mat A = createSeqCellMatrix(grid);

  fillVariableDensity(grid, rho);
  fillPressureField(grid, pressure);
  ding2007::applyVariablePoissonCellDensity(grid, boundary, rho, pressure,
                                            apply_out);
  ding2007::assembleVariablePoissonCellDensityMatrix(grid, boundary, rho, A);
  localToSeq(grid, pressure, pressure_seq);
  checkPetsc(MatMult(A, pressure_seq, mat_out_seq), "MatMult(density Poisson)");
  seqToLocal(grid, mat_out_seq, mat_out_local);

  const PetscReal max_diff = maxCellDifference(grid, apply_out, mat_out_local);
  std::cout << std::setprecision(8)
            << "projection density Poisson MatMult/apply max_diff="
            << max_diff << '\n';
  expect(max_diff < 1.0e-11,
         "density-based VariablePoisson MatMult did not match apply");

  MatDestroy(&A);
  VecDestroy(&mat_out_seq);
  VecDestroy(&pressure_seq);
  VecDestroy(&mat_out_local);
  VecDestroy(&apply_out);
  VecDestroy(&pressure);
  VecDestroy(&rho);
}

void runProjectionCase(const char *name, const ding2007::Grid &grid,
                       const ding2007::BoundaryConfig &boundary,
                       Vec velocity, Vec rho, double dt,
                       PetscReal max_div_tolerance,
                       PetscReal reduction_tolerance) {
  Vec pressure = grid.createScalarLocal();
  Vec projected = grid.createVelocityLocal();
  checkPetsc(VecSet(pressure, 0.0), "VecSet(projection pressure)");
  const PetscReal before = maxDivergence(grid, boundary, velocity);
  const ding2007::ProjectionSolveInfo info =
      ding2007::projectVelocity(grid, boundary, velocity, rho, dt, pressure,
                                projected);
  const PetscReal after = maxDivergence(grid, boundary, projected);
  const PetscReal p_ref = referencePressure(grid, pressure);
  std::cout << std::setprecision(8) << name << ": div_before=" << before
            << " div_after=" << after << " pressure_ref=" << p_ref
            << " ksp_reason=" << static_cast<int>(info.reason)
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';

  expect(before > 1.0e-4, "projection test velocity was not meaningfully divergent");
  expect(info.residualNorm <= 1.1e-8,
         "projection KSP did not reach the absolute residual target");
  expect(after < max_div_tolerance, "projected velocity divergence is too large");
  expect(after < reduction_tolerance * before,
         "projection did not strongly reduce divergence");
  expect(std::abs(p_ref) < 1.0e-9,
         "projection pressure reference point was not fixed");

  VecDestroy(&projected);
  VecDestroy(&pressure);
}

void testPeriodicConstantDensityProjection() {
  ding2007::Grid grid = makeGrid(24, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec velocity = grid.createVelocityLocal();
  Vec rho = grid.createScalarLocal();
  fillNonDivergenceFreeVelocity(grid, velocity);
  fillConstantCell(grid, rho, 1.0);
  runProjectionCase("projection periodic constant rho", grid, boundary, velocity,
                    rho, 0.01, 5.0e-8, 1.0e-8);
  VecDestroy(&rho);
  VecDestroy(&velocity);
}

void testPeriodicVariableDensityProjection() {
  ding2007::Grid grid = makeGrid(24, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec velocity = grid.createVelocityLocal();
  Vec rho = grid.createScalarLocal();
  fillNonDivergenceFreeVelocity(grid, velocity);
  fillVariableDensity(grid, rho);
  runProjectionCase("projection periodic variable rho", grid, boundary, velocity,
                    rho, 0.01, 5.0e-8, 1.0e-8);
  VecDestroy(&rho);
  VecDestroy(&velocity);
}

void testWallProjection() {
  ding2007::Grid grid = makeGrid(20, ding2007::BoundaryType::FreeSlipWall);
  const auto boundary = wallBoundary();
  Vec velocity = grid.createVelocityLocal();
  Vec rho = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();
  Vec projected = grid.createVelocityLocal();
  checkPetsc(VecSet(pressure, 0.0), "VecSet(wall pressure)");
  fillNonDivergenceFreeVelocity(grid, velocity);
  fillConstantCell(grid, rho, 1.4);

  const PetscReal before = maxDivergence(grid, boundary, velocity);
  const ding2007::ProjectionSolveInfo info =
      ding2007::projectVelocity(grid, boundary, velocity, rho, 0.01, pressure,
                                projected);
  const PetscReal after = maxDivergence(grid, boundary, projected);
  const PetscReal wall_normal = maxWallNormalVelocity(grid, projected);
  std::cout << std::setprecision(8)
            << "projection wall constant rho: div_before=" << before
            << " div_after=" << after
            << " wall_normal_max=" << wall_normal
            << " pressure_ref=" << referencePressure(grid, pressure)
            << " ksp_reason=" << static_cast<int>(info.reason)
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';

  expect(info.residualNorm <= 1.1e-8,
         "wall projection KSP did not reach the absolute residual target");
  expect(after < 5.0e-8, "wall projection divergence is too large");
  expect(after < 1.0e-8 * before,
         "wall projection did not strongly reduce divergence");
  expect(wall_normal < 1.0e-14,
         "wall projection did not preserve zero normal velocity");
  expect(std::abs(referencePressure(grid, pressure)) < 1.0e-9,
         "wall projection pressure reference point was not fixed");

  VecDestroy(&projected);
  VecDestroy(&pressure);
  VecDestroy(&rho);
  VecDestroy(&velocity);
}

void testDivergenceFreeVelocityInvariant() {
  ding2007::Grid grid = makeGrid(18, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec velocity = grid.createVelocityLocal();
  Vec reference = grid.createVelocityLocal();
  Vec rho = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();
  Vec projected = grid.createVelocityLocal();
  checkPetsc(VecSet(pressure, 0.0), "VecSet(divergence-free pressure)");

  fillDiscreteDivergenceFreeVelocity(grid, velocity);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  checkPetsc(VecCopy(velocity, reference), "VecCopy(reference)");
  fillConstantCell(grid, rho, 1.0);
  const PetscReal before = maxDivergence(grid, boundary, velocity);
  const ding2007::ProjectionSolveInfo info =
      ding2007::projectVelocity(grid, boundary, velocity, rho, 0.02, pressure,
                                projected);
  const PetscReal after = maxDivergence(grid, boundary, projected);
  const PetscReal change = maxVelocityDifference(grid, reference, projected);
  std::cout << std::setprecision(8)
            << "projection divergence-free invariance: div_before=" << before
            << " div_after=" << after << " velocity_change=" << change
            << " pressure_ref=" << referencePressure(grid, pressure)
            << " ksp_reason=" << static_cast<int>(info.reason)
            << " ksp_it=" << info.iterations
            << " ksp_res=" << info.residualNorm << '\n';

  expect(before < 1.0e-12, "reference velocity was not discretely divergence-free");
  expect(after < 1.0e-12, "projection made a divergence-free velocity divergent");
  expect(change < 1.0e-11, "projection changed a divergence-free velocity");

  VecDestroy(&projected);
  VecDestroy(&pressure);
  VecDestroy(&rho);
  VecDestroy(&reference);
  VecDestroy(&velocity);
}

void testProjectionUsesProvidedPressureInitialGuess() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec rho = grid.createScalarLocal();
  Vec exact_pressure = grid.createScalarLocal();
  Vec rhs = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();

  fillConstantCell(grid, rho, 1.0);
  fillPressureField(grid, exact_pressure);
  removeReferencePressure(grid, exact_pressure);
  ding2007::applyVariablePoissonCellDensity(grid, boundary, rho, exact_pressure,
                                            rhs);
  checkPetsc(VecCopy(exact_pressure, pressure), "VecCopy(pressure guess)");

  const ding2007::ProjectionSolveInfo info =
      ding2007::solveProjectionPressure(grid, boundary, rho, rhs, pressure);
  const PetscReal pressure_error =
      maxCellDifference(grid, pressure, exact_pressure);
  std::cout << std::setprecision(8)
            << "projection reused pressure guess: iterations="
            << info.iterations << " error=" << pressure_error << '\n';

  expect(info.iterations == 0,
         "projection pressure solve did not accept the provided initial guess");
  expect(pressure_error < 1.0e-10,
         "projection pressure initial guess solve changed the exact pressure");

  VecDestroy(&pressure);
  VecDestroy(&rhs);
  VecDestroy(&exact_pressure);
  VecDestroy(&rho);
}

void testProjectVelocityAccumulatesPressureIncrement() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = periodicBoundary();
  Vec velocity = grid.createVelocityLocal();
  Vec projected = grid.createVelocityLocal();
  Vec projected_reference = grid.createVelocityLocal();
  Vec rho = grid.createScalarLocal();
  Vec rhs = grid.createScalarLocal();
  Vec phi = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();
  Vec expected_pressure = grid.createScalarLocal();

  fillNonDivergenceFreeVelocity(grid, velocity);
  fillConstantCell(grid, rho, 1.0);
  fillPressureField(grid, pressure);
  checkPetsc(VecCopy(pressure, expected_pressure), "VecCopy(expected pressure)");
  ding2007::assembleProjectionRHS(grid, boundary, velocity, 0.01, rhs);
  checkPetsc(VecSet(phi, 0.0), "VecSet(phi)");
  ding2007::solveProjectionPressure(grid, boundary, rho, rhs, phi);
  checkPetsc(VecAXPY(expected_pressure, 1.0, phi),
             "VecAXPY(expected pressure increment)");

  ding2007::projectVelocity(grid, boundary, velocity, rho, 0.01, pressure,
                            projected);
  ding2007::correctVelocity(grid, boundary, velocity, rho, phi, 0.01,
                            projected_reference);

  const PetscReal pressure_error =
      maxCellDifference(grid, pressure, expected_pressure);
  const PetscReal velocity_error =
      maxVelocityDifference(grid, projected, projected_reference);
  std::cout << std::setprecision(8)
            << "projection incremental update: pressure_error="
            << pressure_error << " velocity_error=" << velocity_error << '\n';
  expect(pressure_error < 1.0e-10,
         "projectVelocity did not accumulate the pressure increment");
  expect(velocity_error < 1.0e-12,
         "projectVelocity did not correct with the pressure increment");

  VecDestroy(&expected_pressure);
  VecDestroy(&pressure);
  VecDestroy(&phi);
  VecDestroy(&rhs);
  VecDestroy(&rho);
  VecDestroy(&projected_reference);
  VecDestroy(&projected);
  VecDestroy(&velocity);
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
      std::cerr << "test_projection failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_projection must be run with exactly one MPI rank\n";
      return 1;
    }

    testPeriodicConstantDensityProjection();
    testPeriodicVariableDensityProjection();
    testWallProjection();
    testDivergenceFreeVelocityInvariant();
    testDensityPoissonMatMultConsistency();
    testProjectionUsesProvidedPressureInitialGuess();
    testProjectVelocityAccumulatesPressureIncrement();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_projection failure: " << ex.what() << '\n';
    return 1;
  }

  PetscFinalize();
  return 0;
}
