#include "Boundary.hpp"
#include "CHResidual.hpp"
#include "CHSolver.hpp"
#include "Operators.hpp"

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

void writeU(DM dm, Vec vec, PetscInt face_i, PetscInt j, PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, vec, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, vec, face_i - 1, j, DMSTAG_RIGHT, value);
}

void writeV(DM dm, Vec vec, PetscInt i, PetscInt face_j, PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, vec, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, vec, i, face_j - 1, DMSTAG_UP, value);
}

PetscInt rowId(const ding2007::Grid &grid, PetscInt i, PetscInt j) {
  return j * grid.config().nx + i;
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

ding2007::Grid makeXPeriodicYWallGrid(PetscInt nx, PetscInt ny) {
  ding2007::GridConfig config;
  config.nx = nx;
  config.ny = ny;
  config.Lx = 1.25;
  config.Ly = 0.75;
  config.dx = config.Lx / static_cast<PetscReal>(config.nx);
  config.dy = config.Ly / static_cast<PetscReal>(config.ny);
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::ZeroNormalGradient;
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

ding2007::BoundaryConfig xPeriodicYWallBoundary() {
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

Mat createCHMatrix(const ding2007::Grid &grid) {
  const PetscInt n = grid.config().nx * grid.config().ny;
  Mat A = nullptr;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 13, nullptr, &A),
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

void fillConstantCell(const ding2007::Grid &grid, Vec vec, PetscScalar value) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), vec, i, j, value);
    }
  }
}

void copyCell(const ding2007::Grid &grid, Vec src, Vec dst) {
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), dst, i, j, readCell(grid.scalarDM(), src, i, j));
    }
  }
}

void fillSmoothPeriodicC(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.12 * std::sin(2.0 * pi * x / config.Lx) *
                          std::cos(2.0 * pi * y / config.Ly));
    }
  }
}

void fillSmoothNeumannC(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.12 * std::cos(pi * x / config.Lx) *
                          std::cos(pi * y / config.Ly));
    }
  }
}

void fillSmoothXPeriodicYNeumannC(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeCell(grid.scalarDM(), C, i, j,
                0.5 + 0.12 * std::sin(2.0 * pi * x / config.Lx) *
                          std::cos(pi * y / config.Ly));
    }
  }
}

void fillDroplet(const ding2007::Grid &grid, Vec C) {
  const auto &config = grid.config();
  const PetscReal radius = 0.18;
  const PetscReal width = 0.04;
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      const PetscReal r =
          std::sqrt((x - 0.5 * config.Lx) * (x - 0.5 * config.Lx) +
                    (y - 0.5 * config.Ly) * (y - 0.5 * config.Ly));
      writeCell(grid.scalarDM(), C, i, j,
                0.5 * (1.0 - std::tanh((r - radius) / width)));
    }
  }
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

void fillPeriodicDivergenceFreeVelocity(const ding2007::Grid &grid,
                                        Vec velocity) {
  const auto &config = grid.config();
  for (PetscInt j = 0; j < config.ny; ++j) {
    const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
    for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
      writeU(grid.velocityDM(), velocity, face_i, j,
             0.2 * std::sin(2.0 * pi * y / config.Ly));
    }
  }
  for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
      writeV(grid.velocityDM(), velocity, i, face_j,
             0.15 * std::cos(2.0 * pi * x / config.Lx));
    }
  }
}

PetscReal maxAbsDifference(const ding2007::Grid &grid, Vec a, Vec b) {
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

PetscReal minCell(const ding2007::Grid &grid, Vec C) {
  PetscReal value = PetscRealPart(readCell(grid.scalarDM(), C, 0, 0));
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      value = std::min(value, PetscRealPart(readCell(grid.scalarDM(), C, i, j)));
    }
  }
  return value;
}

PetscReal maxCell(const ding2007::Grid &grid, Vec C) {
  PetscReal value = PetscRealPart(readCell(grid.scalarDM(), C, 0, 0));
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      value = std::max(value, PetscRealPart(readCell(grid.scalarDM(), C, i, j)));
    }
  }
  return value;
}

void applyCHFormula(const ding2007::Grid &grid,
                    const ding2007::BoundaryConfig &boundary, Vec C,
                    double mass_coeff, double Pe, double Cn, Vec out) {
  ding2007::fillScalarGhosts(grid, boundary, C);
  Vec lap = grid.createScalarLocal();
  Vec bih = grid.createScalarLocal();
  ding2007::laplacianCell(grid, C, lap);
  ding2007::biharmonicCell(grid, C, bih);
  const double lap_coeff = -ding2007::defaultCHSplitA1 / Pe;
  const double bih_coeff = (Cn * Cn / 8.0) / Pe;
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(grid.scalarDM(), out, i, j,
                mass_coeff * readCell(grid.scalarDM(), C, i, j) +
                    lap_coeff * readCell(grid.scalarDM(), lap, i, j) +
                    bih_coeff * readCell(grid.scalarDM(), bih, i, j));
    }
  }
  VecDestroy(&bih);
  VecDestroy(&lap);
}

void testStartupConstantFieldStep() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C0 = grid.createScalarLocal();
  Vec C1 = grid.createScalarLocal();
  Vec u0 = grid.createVelocityLocal();
  fillConstantCell(grid, C0, 0.37);
  fillZeroVelocity(grid, u0);
  const ding2007::CHSolveInfo info =
      ding2007::solveCHStartupStep(grid, boundary, C0, u0, 1.0e-4, 10.0,
                                   0.02, C1);
  expect(maxAbsDifference(grid, C1, C0) < 1.0e-10,
         "startup step did not preserve constant C");
  expect(info.reason > 0, "startup CH solve did not converge");
  VecDestroy(&u0);
  VecDestroy(&C1);
  VecDestroy(&C0);
}

void testConstantFieldStep() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C_n = grid.createScalarLocal();
  Vec C_nm1 = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  fillConstantCell(grid, C_n, 0.37);
  ding2007::initializeFirstStepHistory(grid, C_n, C_nm1);
  fillZeroVelocity(grid, u_n);
  fillZeroVelocity(grid, u_nm1);
  const ding2007::CHSolveInfo info =
      ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1, 1.0e-4,
                            10.0, 0.02, C_np1);
  expect(maxAbsDifference(grid, C_np1, C_n) < 1.0e-10,
         "constant C was not preserved by one CH step");
  expect(info.reason > 0, "constant-field CH solve did not converge");
  VecDestroy(&u_nm1);
  VecDestroy(&u_n);
  VecDestroy(&C_np1);
  VecDestroy(&C_nm1);
  VecDestroy(&C_n);
}

void testMassConservationPeriodic() {
  ding2007::Grid grid = makeGrid(12, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  Vec C_n = grid.createScalarLocal();
  Vec C_nm1 = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  fillSmoothPeriodicC(grid, C_n);
  ding2007::initializeFirstStepHistory(grid, C_n, C_nm1);
  fillPeriodicDivergenceFreeVelocity(grid, u_n);
  fillPeriodicDivergenceFreeVelocity(grid, u_nm1);
  const double mass0 = ding2007::computeMass(grid, C_n);
  ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1, 5.0e-5, 10.0,
                        0.02, C_np1);
  const double mass1 = ding2007::computeMass(grid, C_np1);
  expect(std::abs(mass1 - mass0) < 1.0e-10,
         "periodic CH step did not conserve mass");
  VecDestroy(&u_nm1);
  VecDestroy(&u_n);
  VecDestroy(&C_np1);
  VecDestroy(&C_nm1);
  VecDestroy(&C_n);
}

void testMassConservationNeumann() {
  ding2007::Grid grid =
      makeGrid(12, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::NeumannZero);
  Vec C_n = grid.createScalarLocal();
  Vec C_nm1 = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  fillSmoothNeumannC(grid, C_n);
  ding2007::initializeFirstStepHistory(grid, C_n, C_nm1);
  fillZeroVelocity(grid, u_n);
  fillZeroVelocity(grid, u_nm1);
  const double mass0 = ding2007::computeMass(grid, C_n);
  ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1, 5.0e-5, 10.0,
                        0.02, C_np1);
  const double mass1 = ding2007::computeMass(grid, C_np1);
  expect(std::abs(mass1 - mass0) < 1.0e-10,
         "Neumann no-flux CH step did not conserve mass");
  VecDestroy(&u_nm1);
  VecDestroy(&u_n);
  VecDestroy(&C_np1);
  VecDestroy(&C_nm1);
  VecDestroy(&C_n);
}

void testMatrixConsistency() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(10, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    const double dt = 1.0e-4;
    const double Pe = 10.0;
    const double Cn = 0.02;
    Vec C = grid.createScalarLocal();
    Vec formula = grid.createScalarLocal();
    Vec seqC = createSeqCellVec(grid);
    Vec seqOut = createSeqCellVec(grid);
    Vec matLocal = grid.createScalarLocal();
    Mat A = createCHMatrix(grid);
    if (type == ding2007::ScalarBCType::Periodic) {
      fillSmoothPeriodicC(grid, C);
    } else {
      fillSmoothNeumannC(grid, C);
    }
    ding2007::assembleCHMatrix(grid, boundary, dt, Pe, Cn, A);
    localToSeq(grid, C, seqC);
    checkPetsc(MatMult(A, seqC, seqOut), "MatMult(CH)");
    seqToLocal(grid, seqOut, matLocal);
    applyCHFormula(grid, boundary, C, 3.0 / (2.0 * dt), Pe, Cn, formula);
    expect(maxAbsDifference(grid, formula, matLocal) < 1.0e-10,
           "CH matrix MatMult did not match explicit linear formula");
    MatDestroy(&A);
    VecDestroy(&matLocal);
    VecDestroy(&seqOut);
    VecDestroy(&seqC);
    VecDestroy(&formula);
    VecDestroy(&C);
  }
}

void testStartupMatrixConsistency() {
  ding2007::Grid grid = makeGrid(10, ding2007::BoundaryType::Periodic);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::Periodic);
  const double dt = 1.0e-4;
  const double Pe = 10.0;
  const double Cn = 0.02;
  Vec C = grid.createScalarLocal();
  Vec formula = grid.createScalarLocal();
  Vec seqC = createSeqCellVec(grid);
  Vec seqOut = createSeqCellVec(grid);
  Vec matLocal = grid.createScalarLocal();
  Mat A = createCHMatrix(grid);
  fillSmoothPeriodicC(grid, C);
  ding2007::assembleCHStartupMatrix(grid, boundary, dt, Pe, Cn, A);
  localToSeq(grid, C, seqC);
  checkPetsc(MatMult(A, seqC, seqOut), "MatMult(CH startup)");
  seqToLocal(grid, seqOut, matLocal);
  applyCHFormula(grid, boundary, C, 1.0 / dt, Pe, Cn, formula);
  expect(maxAbsDifference(grid, formula, matLocal) < 1.0e-10,
         "CH startup matrix MatMult did not match explicit linear formula");
  MatDestroy(&A);
  VecDestroy(&matLocal);
  VecDestroy(&seqOut);
  VecDestroy(&seqC);
  VecDestroy(&formula);
  VecDestroy(&C);
}

void testFFTStepSatisfiesAssembledLinearSystem() {
  for (ding2007::ScalarBCType type :
       {ding2007::ScalarBCType::Periodic, ding2007::ScalarBCType::NeumannZero}) {
    ding2007::Grid grid =
        makeGrid(12, type == ding2007::ScalarBCType::Periodic
                         ? ding2007::BoundaryType::Periodic
                         : ding2007::BoundaryType::ZeroNormalGradient);
    const auto boundary = scalarBoundary(type);
    const double dt = 5.0e-5;
    const double Pe = 10.0;
    const double Cn = 0.02;
    Vec C_n = grid.createScalarLocal();
    Vec C_nm1 = grid.createScalarLocal();
    Vec C_np1 = grid.createScalarLocal();
    Vec u_n = grid.createVelocityLocal();
    Vec u_nm1 = grid.createVelocityLocal();
    Vec rhs = grid.createScalarLocal();
    Vec seqC = createSeqCellVec(grid);
    Vec seqOut = createSeqCellVec(grid);
    Vec matLocal = grid.createScalarLocal();
    Mat A = createCHMatrix(grid);

    if (type == ding2007::ScalarBCType::Periodic) {
      fillSmoothPeriodicC(grid, C_n);
      fillPeriodicDivergenceFreeVelocity(grid, u_n);
      fillPeriodicDivergenceFreeVelocity(grid, u_nm1);
    } else {
      fillSmoothNeumannC(grid, C_n);
      fillZeroVelocity(grid, u_n);
      fillZeroVelocity(grid, u_nm1);
    }
    ding2007::initializeFirstStepHistory(grid, C_n, C_nm1);

    ding2007::computeCHRHS(grid, boundary, C_n, C_nm1, u_n, u_nm1, dt, Pe, Cn,
                           rhs);
    const ding2007::CHSolveInfo info =
        ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1, dt, Pe,
                              Cn, C_np1);
    ding2007::assembleCHMatrix(grid, boundary, dt, Pe, Cn, A);
    localToSeq(grid, C_np1, seqC);
    checkPetsc(MatMult(A, seqC, seqOut), "MatMult(CH FFT solution)");
    seqToLocal(grid, seqOut, matLocal);

    expect(info.reason > 0, "FFT CH solve did not report convergence");
    expect(info.iterations == 1, "FFT CH solve did not report a direct solve");
    expect(maxAbsDifference(grid, rhs, matLocal) < 1.0e-7,
           "FFT CH solution does not satisfy assembled linear system");

    MatDestroy(&A);
    VecDestroy(&matLocal);
    VecDestroy(&seqOut);
    VecDestroy(&seqC);
    VecDestroy(&rhs);
    VecDestroy(&u_nm1);
    VecDestroy(&u_n);
    VecDestroy(&C_np1);
    VecDestroy(&C_nm1);
    VecDestroy(&C_n);
  }
}

void testFFTStepSatisfiesMixedRayleighTaylorBoundarySystem() {
  ding2007::Grid grid = makeXPeriodicYWallGrid(12, 16);
  const auto boundary = xPeriodicYWallBoundary();
  const double dt = 5.0e-5;
  const double Pe = 10.0;
  const double Cn = 0.02;
  Vec C_n = grid.createScalarLocal();
  Vec C_nm1 = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  Vec rhs = grid.createScalarLocal();
  Vec seqC = createSeqCellVec(grid);
  Vec seqOut = createSeqCellVec(grid);
  Vec matLocal = grid.createScalarLocal();
  Mat A = createCHMatrix(grid);

  fillSmoothXPeriodicYNeumannC(grid, C_n);
  ding2007::initializeFirstStepHistory(grid, C_n, C_nm1);
  fillZeroVelocity(grid, u_n);
  fillZeroVelocity(grid, u_nm1);

  ding2007::computeCHRHS(grid, boundary, C_n, C_nm1, u_n, u_nm1, dt, Pe, Cn,
                         rhs);
  const double mass0 = ding2007::computeMass(grid, C_n);
  const ding2007::CHSolveInfo info =
      ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1, dt, Pe, Cn,
                            C_np1);
  const double mass1 = ding2007::computeMass(grid, C_np1);

  ding2007::assembleCHMatrix(grid, boundary, dt, Pe, Cn, A);
  localToSeq(grid, C_np1, seqC);
  checkPetsc(MatMult(A, seqC, seqOut), "MatMult(CH mixed FFT solution)");
  seqToLocal(grid, seqOut, matLocal);

  expect(info.reason > 0, "mixed-boundary FFT CH solve did not report convergence");
  expect(info.iterations == 1,
         "mixed-boundary FFT CH solve did not report a direct solve");
  expect(std::abs(mass1 - mass0) < 1.0e-10,
         "mixed Rayleigh-Taylor CH step did not conserve mass");
  expect(maxAbsDifference(grid, rhs, matLocal) < 1.0e-7,
         "mixed-boundary FFT CH solution does not satisfy assembled linear system");

  MatDestroy(&A);
  VecDestroy(&matLocal);
  VecDestroy(&seqOut);
  VecDestroy(&seqC);
  VecDestroy(&rhs);
  VecDestroy(&u_nm1);
  VecDestroy(&u_n);
  VecDestroy(&C_np1);
  VecDestroy(&C_nm1);
  VecDestroy(&C_n);
}

void testMultipleStepSmoke() {
  ding2007::Grid grid =
      makeGrid(12, ding2007::BoundaryType::ZeroNormalGradient);
  const auto boundary = scalarBoundary(ding2007::ScalarBCType::NeumannZero);
  Vec C_nm1 = grid.createScalarLocal();
  Vec C_n = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec C_start = grid.createScalarLocal();
  fillDroplet(grid, C_n);
  fillZeroVelocity(grid, u_n);
  fillZeroVelocity(grid, u_nm1);

  const double mass0 = ding2007::computeMass(grid, C_n);
  ding2007::CHSolveInfo last_info =
      ding2007::solveCHStartupStep(grid, boundary, C_n, u_n, 2.0e-5, 10.0,
                                   0.02, C_start);
  copyCell(grid, C_n, C_nm1);
  copyCell(grid, C_start, C_n);
  for (int step = 1; step < 5; ++step) {
    last_info = ding2007::solveCHStep(grid, boundary, C_n, C_nm1, u_n, u_nm1,
                                      2.0e-5, 10.0, 0.02, C_np1);
    copyCell(grid, C_n, C_nm1);
    copyCell(grid, C_np1, C_n);
  }
  const double mass_error = ding2007::computeMass(grid, C_n) - mass0;
  const PetscReal cmin = minCell(grid, C_n);
  const PetscReal cmax = maxCell(grid, C_n);
  std::cout << std::setprecision(8)
            << "CH multi-step smoke: mass_error=" << mass_error
            << " minC=" << cmin << " maxC=" << cmax
            << " ksp_reason=" << static_cast<int>(last_info.reason)
            << " ksp_iterations=" << last_info.iterations
            << " ksp_residual=" << last_info.residual_norm << '\n';
  expect(last_info.reason > 0, "multi-step CH KSP did not converge");
  expect(std::abs(mass_error) < 1.0e-9,
         "multi-step CH smoke test lost too much mass");
  expect(std::isfinite(cmin) && std::isfinite(cmax),
         "multi-step CH smoke produced non-finite extrema");

  VecDestroy(&u_n);
  VecDestroy(&u_nm1);
  VecDestroy(&C_start);
  VecDestroy(&C_np1);
  VecDestroy(&C_n);
  VecDestroy(&C_nm1);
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
      std::cerr << "test_ch_solver failure: MPI_Comm_size failed\n";
      return 1;
    }
    if (mpi_size != 1) {
      PetscFinalize();
      std::cerr << "test_ch_solver must be run with exactly one MPI rank\n";
      return 1;
    }

    testStartupConstantFieldStep();
    testConstantFieldStep();
    testMassConservationPeriodic();
    testMassConservationNeumann();
    testMatrixConsistency();
    testStartupMatrixConsistency();
    testFFTStepSatisfiesAssembledLinearSystem();
    testFFTStepSatisfiesMixedRayleighTaylorBoundarySystem();
    testMultipleStepSmoke();
  } catch (const std::exception &ex) {
    std::cerr << "test_ch_solver exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
