#include "Boundary.hpp"
#include "Operators.hpp"
#include "VariablePoisson.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

PetscInt rowId(const ding2007::Grid &grid, PetscInt i, PetscInt j) {
  return j * grid.config().nx + i;
}

ding2007::Grid makeGrid(PetscInt n,
                        ding2007::BoundaryType type =
                            ding2007::BoundaryType::Periodic) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.25;
  config.Ly = 0.75;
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

Mat createPoissonMatrix(const ding2007::Grid &grid) {
  const PetscInt n = grid.config().nx * grid.config().ny;
  Mat A = nullptr;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 5, nullptr, &A),
             "MatCreateSeqAIJ");
  return A;
}

Vec createSeqCellVec(const ding2007::Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, grid.config().nx * grid.config().ny,
                          &vec),
             "VecCreateSeq");
  return vec;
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

void fillConstant(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), vec, i, j, value);
    }
  }
}

void fillPeriodicManufactured(const ding2007::Grid &grid, Vec p) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), p, i, j,
                std::sin(2.0 * pi * x / config.Lx) *
                    std::sin(2.0 * pi * y / config.Ly));
    }
  }
}

void fillNeumannManufactured(const ding2007::Grid &grid, Vec p) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), p, i, j,
                std::cos(pi * x / config.Lx) * std::cos(pi * y / config.Ly));
    }
  }
}

void fillPeriodicNonconstantBeta(const ding2007::Grid &grid, Vec beta) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), beta, i, j,
                1.0 + 0.25 * std::cos(2.0 * pi * x / config.Lx) *
                          std::cos(2.0 * pi * y / config.Ly));
    }
  }
}

void fillNeumannNonconstantBeta(const ding2007::Grid &grid, Vec beta) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), beta, i, j,
                1.0 + 0.25 * std::cos(pi * x / config.Lx) *
                          std::cos(pi * y / config.Ly));
    }
  }
}

void fillDeterministicField(const ding2007::Grid &grid, Vec p,
                            PetscReal phase) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      const PetscReal ii = static_cast<PetscReal>(i);
      const PetscReal jj = static_cast<PetscReal>(j);
      writeCell(grid.scalarDM(), p, i, j,
                0.7 * std::sin(0.37 * (ii + 2.0 * jj + 1.0) + phase) +
                    0.3 * std::cos(0.29 * (2.0 * ii - jj + 3.0) -
                                   0.5 * phase));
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

PetscReal maxDifferenceCell(const ding2007::Grid &grid, Vec a, Vec b) {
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

PetscReal weightedDotCells(const ding2007::Grid &grid, Vec a, Vec b) {
  PetscReal result = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      result += PetscRealPart(readCell(grid.scalarDM(), a, i, j) *
                              readCell(grid.scalarDM(), b, i, j)) *
                grid.config().dx * grid.config().dy;
    }
  }
  return result;
}

PetscReal weightedMeanCells(const ding2007::Grid &grid, Vec a) {
  PetscReal sum = 0.0;
  PetscReal volume = 0.0;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      sum += PetscRealPart(readCell(grid.scalarDM(), a, i, j)) *
             grid.config().dx * grid.config().dy;
      volume += grid.config().dx * grid.config().dy;
    }
  }
  return sum / volume;
}

PetscReal manufacturedPeriodicError(PetscInt n) {
  ding2007::Grid grid = makeGrid(n);
  const ding2007::BoundaryConfig boundary =
      scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec beta = grid.createScalarLocal();
  Vec p = grid.createScalarLocal();
  Vec Ap = grid.createScalarLocal();
  fillConstant(grid, beta, 1.0);
  fillPeriodicManufactured(grid, p);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);

  const auto &config = grid.config();
  const PetscReal k2 =
      std::pow(2.0 * pi / config.Lx, 2) + std::pow(2.0 * pi / config.Ly, 2);
  PetscReal sum = 0.0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal exact =
          -k2 * std::sin(2.0 * pi * x / config.Lx) *
          std::sin(2.0 * pi * y / config.Ly);
      const PetscReal error =
          PetscRealPart(readCell(grid.scalarDM(), Ap, i, j)) - exact;
      sum += error * error;
    }
  }

  VecDestroy(&Ap);
  VecDestroy(&p);
  VecDestroy(&beta);
  return std::sqrt(sum / static_cast<PetscReal>(config.nx * config.ny));
}

PetscReal nonconstantBetaManufacturedError(PetscInt n,
                                           ding2007::ScalarBCType type) {
  ding2007::Grid grid =
      makeGrid(n, type == ding2007::ScalarBCType::Periodic
                      ? ding2007::BoundaryType::Periodic
                      : ding2007::BoundaryType::ZeroNormalGradient);
  const ding2007::BoundaryConfig boundary = scalarBoundary(type);
  Vec beta = grid.createScalarLocal();
  Vec p = grid.createScalarLocal();
  Vec Ap = grid.createScalarLocal();

  const bool periodic = type == ding2007::ScalarBCType::Periodic;
  const PetscReal mode = periodic ? 2.0 : 1.0;
  const PetscReal kx = mode * pi / grid.config().Lx;
  const PetscReal ky = mode * pi / grid.config().Ly;
  const PetscReal amplitude = 0.25;

  if (periodic) {
    fillPeriodicNonconstantBeta(grid, beta);
    fillPeriodicManufactured(grid, p);
  } else {
    fillNeumannNonconstantBeta(grid, beta);
    fillNeumannManufactured(grid, p);
  }
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);

  const auto &config = grid.config();
  PetscReal sum = 0.0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    const PetscReal cy = std::cos(ky * y);
    const PetscReal sy = std::sin(ky * y);
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal cx = std::cos(kx * x);
      const PetscReal sx = std::sin(kx * x);

      PetscReal phi = 0.0;
      PetscReal phix = 0.0;
      PetscReal phiy = 0.0;
      PetscReal lap_phi = 0.0;
      if (periodic) {
        phi = sx * sy;
        phix = kx * cx * sy;
        phiy = ky * sx * cy;
      } else {
        phi = cx * cy;
        phix = -kx * sx * cy;
        phiy = -ky * cx * sy;
      }
      lap_phi = -(kx * kx + ky * ky) * phi;

      const PetscReal beta = 1.0 + amplitude * cx * cy;
      const PetscReal beta_x = -amplitude * kx * sx * cy;
      const PetscReal beta_y = -amplitude * ky * cx * sy;
      const PetscReal exact = beta * lap_phi + beta_x * phix + beta_y * phiy;
      const PetscReal error =
          PetscRealPart(readCell(grid.scalarDM(), Ap, i, j)) - exact;
      sum += error * error;
    }
  }

  VecDestroy(&Ap);
  VecDestroy(&p);
  VecDestroy(&beta);
  return std::sqrt(sum / static_cast<PetscReal>(config.nx * config.ny));
}

void expectMatMultMatchesApply(const ding2007::Grid &grid,
                               const ding2007::BoundaryConfig &boundary,
                               Vec beta, Vec p, PetscReal tolerance) {
  Vec Ap = grid.createScalarLocal();
  Vec pSeq = createSeqCellVec(grid);
  Vec ApSeq = createSeqCellVec(grid);
  Vec ApMatLocal = grid.createScalarLocal();
  Mat A = createPoissonMatrix(grid);

  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);
  ding2007::assembleVariablePoissonCellBetaMatrix(grid, boundary, beta, A);
  localToSeq(grid, p, pSeq);
  checkPetsc(MatMult(A, pSeq, ApSeq), "MatMult");
  seqToLocal(grid, ApSeq, ApMatLocal);

  expect(maxDifferenceCell(grid, Ap, ApMatLocal) < tolerance,
         "MatMult(A,p) did not match applyVariablePoissonCellBeta");

  MatDestroy(&A);
  VecDestroy(&ApMatLocal);
  VecDestroy(&ApSeq);
  VecDestroy(&pSeq);
  VecDestroy(&Ap);
}

void expectConstantNullAction(const ding2007::Grid &grid,
                              const ding2007::BoundaryConfig &boundary,
                              Vec beta, PetscReal tolerance) {
  Vec p = grid.createScalarLocal();
  Vec Ap = grid.createScalarLocal();
  Vec seqConst = createSeqCellVec(grid);
  Vec seqOut = createSeqCellVec(grid);
  Mat A = createPoissonMatrix(grid);

  fillConstant(grid, p, -1.75);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);
  expect(maxAbsCell(grid, Ap) < tolerance,
         "applyVariablePoissonCellBeta did not annihilate a constant");

  ding2007::assembleVariablePoissonCellBetaMatrix(grid, boundary, beta, A);
  checkPetsc(VecSet(seqConst, 1.0), "VecSet(seqConst)");
  checkPetsc(MatMult(A, seqConst, seqOut), "MatMult(A,const)");
  PetscReal norm = 0.0;
  checkPetsc(VecNorm(seqOut, NORM_INFINITY, &norm), "VecNorm(A,const)");
  expect(norm < tolerance, "assembled variable Poisson matrix did not annihilate a constant");

  MatDestroy(&A);
  VecDestroy(&seqOut);
  VecDestroy(&seqConst);
  VecDestroy(&Ap);
  VecDestroy(&p);
}

void expectAttachedNullspace(const ding2007::Grid &grid,
                             const ding2007::BoundaryConfig &boundary,
                             Vec beta, PetscReal tolerance) {
  Vec seqConst = createSeqCellVec(grid);
  Vec seqOut = createSeqCellVec(grid);
  Mat A = createPoissonMatrix(grid);
  ding2007::assembleVariablePoissonCellBetaMatrix(grid, boundary, beta, A);
  ding2007::attachConstantNullspaceIfNeeded(A, boundary);

  MatNullSpace nullspace = nullptr;
  checkPetsc(MatGetNullSpace(A, &nullspace), "MatGetNullSpace");
  expect(nullspace != nullptr, "Constant nullspace was not attached");

  PetscBool is_null = PETSC_FALSE;
  checkPetsc(MatNullSpaceTest(nullspace, A, &is_null), "MatNullSpaceTest");
  if (is_null != PETSC_TRUE) {
    checkPetsc(VecSet(seqConst, 1.0), "VecSet(seqConst)");
    checkPetsc(MatMult(A, seqConst, seqOut), "MatMult(A,const)");
    PetscReal norm = 0.0;
    checkPetsc(VecNorm(seqOut, NORM_INFINITY, &norm), "VecNorm(A,const)");
    expect(norm < tolerance, "constant vector is not in the attached nullspace");
  }

  MatDestroy(&A);
  VecDestroy(&seqOut);
  VecDestroy(&seqConst);
}

void expectSymmetric(const ding2007::Grid &grid,
                     const ding2007::BoundaryConfig &boundary, Vec beta,
                     PetscReal tolerance) {
  Vec x = grid.createScalarLocal();
  Vec y = grid.createScalarLocal();
  Vec Ax = grid.createScalarLocal();
  Vec Ay = grid.createScalarLocal();

  fillDeterministicField(grid, x, 0.15);
  fillDeterministicField(grid, y, 1.10);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, x, Ax);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, y, Ay);
  const PetscReal left = weightedDotCells(grid, x, Ay);
  const PetscReal right = weightedDotCells(grid, Ax, y);
  expect(std::abs(left - right) < tolerance,
         "Variable Poisson operator is not symmetric");

  VecDestroy(&Ay);
  VecDestroy(&Ax);
  VecDestroy(&y);
  VecDestroy(&x);
}

void testBetaOneEqualsLaplacian() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(24, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    Vec beta = grid.createScalarLocal();
    Vec p = grid.createScalarLocal();
    Vec Ap = grid.createScalarLocal();
    Vec lap = grid.createScalarLocal();
    fillConstant(grid, beta, 1.0);
    if (type == ding2007::ScalarBCType::Periodic) {
      fillPeriodicManufactured(grid, p);
    } else {
      fillNeumannManufactured(grid, p);
    }
    ding2007::fillScalarGhosts(grid, boundary, p);
    ding2007::laplacianCell(grid, p, lap);
    ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);
    expect(maxDifferenceCell(grid, Ap, lap) < 1.0e-11,
           "Variable Poisson beta=1 does not match laplacianCell");
    VecDestroy(&lap);
    VecDestroy(&Ap);
    VecDestroy(&p);
    VecDestroy(&beta);
  }
}

void testConstantPressureNullAction() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(12, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    Vec beta = grid.createScalarLocal();
    if (type == ding2007::ScalarBCType::Periodic) {
      fillPeriodicNonconstantBeta(grid, beta);
    } else {
      fillNeumannNonconstantBeta(grid, beta);
    }
    expectConstantNullAction(grid, boundary, beta, 1.0e-12);
    VecDestroy(&beta);
  }
}

void testMatMultConsistency() {
  struct Case {
    ding2007::ScalarBCType type;
    bool variable_beta;
  };
  const std::vector<Case> cases = {
      {ding2007::ScalarBCType::Periodic, false},
      {ding2007::ScalarBCType::NeumannZero, false},
      {ding2007::ScalarBCType::Periodic, true},
      {ding2007::ScalarBCType::NeumannZero, true}};

  for (const Case test_case : cases) {
    ding2007::Grid grid =
        makeGrid(16, test_case.type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(test_case.type);
    Vec beta = grid.createScalarLocal();
    Vec p = grid.createScalarLocal();
    if (test_case.variable_beta) {
      if (test_case.type == ding2007::ScalarBCType::Periodic) {
        fillPeriodicNonconstantBeta(grid, beta);
      } else {
        fillNeumannNonconstantBeta(grid, beta);
      }
    } else {
      fillConstant(grid, beta, 1.0);
    }
    if (test_case.type == ding2007::ScalarBCType::Periodic) {
      fillPeriodicManufactured(grid, p);
    } else {
      fillNeumannManufactured(grid, p);
    }
    expectMatMultMatchesApply(grid, boundary, beta, p, 1.0e-11);
    fillDeterministicField(grid, p, test_case.variable_beta ? 0.75 : 0.20);
    expectMatMultMatchesApply(grid, boundary, beta, p, 1.0e-11);
    VecDestroy(&p);
    VecDestroy(&beta);
  }
}

void testSymmetry() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(14, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    Vec beta = grid.createScalarLocal();
    if (type == ding2007::ScalarBCType::Periodic) {
      fillPeriodicNonconstantBeta(grid, beta);
    } else {
      fillNeumannNonconstantBeta(grid, beta);
    }
    expectSymmetric(grid, boundary, beta, 1.0e-10);
    VecDestroy(&beta);
  }
}

void testManufacturedConvergence() {
  const PetscReal coarse = manufacturedPeriodicError(32);
  const PetscReal fine = manufacturedPeriodicError(64);
  const PetscReal order = std::log(coarse / fine) / std::log(2.0);
  std::cout << std::setprecision(8)
            << "Variable Poisson beta=1 periodic L2: n32=" << coarse
            << " n64=" << fine << " order=" << order << '\n';
  expect(order > 1.85 && order < 2.15,
         "Variable Poisson manufactured solution is not second order");
}

void testNonconstantBetaManufacturedConvergence() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    const PetscReal coarse = nonconstantBetaManufacturedError(32, type);
    const PetscReal fine = nonconstantBetaManufacturedError(64, type);
    const PetscReal order = std::log(coarse / fine) / std::log(2.0);
    std::cout << std::setprecision(8)
              << "Variable Poisson nonconstant beta "
              << (type == ding2007::ScalarBCType::Periodic ? "periodic"
                                                            : "NeumannZero")
              << " L2: n32=" << coarse << " n64=" << fine
              << " order=" << order << '\n';
    expect(order > 1.80 && order < 2.20,
           "Variable Poisson nonconstant beta manufactured solution is not second order");
  }
}

void testNonconstantBetaSmoke() {
  ding2007::Grid grid = makeGrid(18);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec beta = grid.createScalarLocal();
  Vec p = grid.createScalarLocal();
  Vec Ap = grid.createScalarLocal();
  fillPeriodicNonconstantBeta(grid, beta);
  fillPeriodicManufactured(grid, p);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      expect(std::isfinite(PetscRealPart(readCell(grid.scalarDM(), Ap, i, j))),
             "Nonconstant beta produced non-finite output");
    }
  }
  expectMatMultMatchesApply(grid, boundary, beta, p, 1.0e-11);
  VecDestroy(&Ap);
  VecDestroy(&p);
  VecDestroy(&beta);
}

void testNullspaceAndMeanRemoval() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(10, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    Vec beta = grid.createScalarLocal();
    Vec p = grid.createScalarLocal();
    fillConstant(grid, beta, 1.0);
    expectAttachedNullspace(grid, boundary, beta, 1.0e-12);

    fillConstant(grid, p, 3.0);
    writeCell(grid.scalarDM(), p, 2, 3, 5.0);
    writeCell(grid.scalarDM(), p, 6, 7, -2.0);
    ding2007::removeMean(grid, p);
    expect(std::abs(weightedMeanCells(grid, p)) < 1.0e-12,
           "removeMean did not remove the cell-volume weighted mean");

    VecDestroy(&p);
    VecDestroy(&beta);
  }
}

void testDirichletRejected() {
  ding2007::Grid grid = makeGrid(8, ding2007::BoundaryType::ZeroNormalGradient);
  auto boundary = scalarBoundary(ding2007::ScalarBCType::NeumannZero);
  boundary.scalarLeft = ding2007::ScalarBCType::Dirichlet;
  Vec beta = grid.createScalarLocal();
  Vec p = grid.createScalarLocal();
  Vec Ap = grid.createScalarLocal();
  fillConstant(grid, beta, 1.0);
  fillConstant(grid, p, 0.0);
  bool threw = false;
  try {
    ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, Ap);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  expect(threw, "Variable Poisson accepted unsupported Dirichlet pressure boundary");
  VecDestroy(&Ap);
  VecDestroy(&p);
  VecDestroy(&beta);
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
      std::cerr << "test_variable_poisson failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_variable_poisson must be run with exactly one MPI rank\n";
      return 1;
    }

    testBetaOneEqualsLaplacian();
    testConstantPressureNullAction();
    testMatMultConsistency();
    testSymmetry();
    testManufacturedConvergence();
    testNonconstantBetaManufacturedConvergence();
    testNonconstantBetaSmoke();
    testNullspaceAndMeanRemoval();
    testDirichletRejected();
  } catch (const std::exception &ex) {
    std::cerr << "test_variable_poisson exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
