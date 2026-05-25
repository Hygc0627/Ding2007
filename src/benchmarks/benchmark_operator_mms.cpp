#include "Boundary.hpp"
#include "Grid.hpp"
#include "Operators.hpp"
#include "VariablePoisson.hpp"

#include <petscmat.h>
#include <petscsys.h>
#include <petscvec.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr PetscReal pi = 3.141592653589793238462643383279502884;
constexpr PetscReal two_pi = 2.0 * pi;

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                             std::to_string(ierr));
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

PetscScalar readAt(DM dm, const PetscScalar *values, PetscInt i, PetscInt j,
                   DMStagStencilLocation location) {
  return values[localIndex(dm, i, j, location)];
}

void writeAt(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  values[localIndex(dm, i, j, location)] = value;
}

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i,
                     PetscInt j) {
  return readAt(dm, values, i, j, DMSTAG_ELEMENT);
}

void writeCell(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
               PetscScalar value) {
  writeAt(dm, values, i, j, DMSTAG_ELEMENT, value);
}

PetscScalar readU(DM dm, const PetscScalar *values, PetscInt face_i,
                  PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, values, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, values, face_i - 1, j, DMSTAG_RIGHT);
}

void writeU(DM dm, PetscScalar *values, PetscInt face_i, PetscInt j,
            PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, values, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, values, face_i - 1, j, DMSTAG_RIGHT, value);
}

PetscScalar readV(DM dm, const PetscScalar *values, PetscInt i,
                  PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, values, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, values, i, face_j - 1, DMSTAG_UP);
}

void writeV(DM dm, PetscScalar *values, PetscInt i, PetscInt face_j,
            PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, values, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, values, i, face_j - 1, DMSTAG_UP, value);
}

PetscInt rowId(const ding2007::Grid &grid, PetscInt i, PetscInt j) {
  return j * grid.config().nx + i;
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

ding2007::Grid makeGrid(PetscInt n) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::Periodic;
  return ding2007::Grid(config, PETSC_COMM_WORLD);
}

PetscReal pExact(PetscReal x, PetscReal y) {
  return std::sin(two_pi * x) * std::cos(two_pi * y);
}

PetscReal dpdxExact(PetscReal x, PetscReal y) {
  return two_pi * std::cos(two_pi * x) * std::cos(two_pi * y);
}

PetscReal dpdyExact(PetscReal x, PetscReal y) {
  return -two_pi * std::sin(two_pi * x) * std::sin(two_pi * y);
}

PetscReal betaExact(PetscReal x, PetscReal y) {
  return 1.0 + 0.25 * std::sin(two_pi * x) * std::sin(two_pi * y);
}

PetscReal dbdxExact(PetscReal x, PetscReal y) {
  return 0.25 * two_pi * std::cos(two_pi * x) * std::sin(two_pi * y);
}

PetscReal dbdyExact(PetscReal x, PetscReal y) {
  return 0.25 * two_pi * std::sin(two_pi * x) * std::cos(two_pi * y);
}

PetscReal lapExact(PetscReal x, PetscReal y) {
  return -2.0 * two_pi * two_pi * pExact(x, y);
}

PetscReal bihExact(PetscReal x, PetscReal y) {
  const PetscReal lambda = 2.0 * two_pi * two_pi;
  return lambda * lambda * pExact(x, y);
}

PetscReal poissonExact(PetscReal x, PetscReal y) {
  return betaExact(x, y) * lapExact(x, y) +
         dbdxExact(x, y) * dpdxExact(x, y) +
         dbdyExact(x, y) * dpdyExact(x, y);
}

PetscReal uExact(PetscReal x, PetscReal y) {
  return std::sin(two_pi * x) * std::cos(two_pi * y);
}

PetscReal vExact(PetscReal x, PetscReal y) {
  return std::cos(two_pi * x) * std::sin(two_pi * y);
}

PetscReal divExact(PetscReal x, PetscReal y) {
  return 2.0 * two_pi * std::cos(two_pi * x) * std::cos(two_pi * y);
}

struct Norms {
  PetscReal l2 = 0.0;
  PetscReal linf = 0.0;
};

struct Accumulator {
  PetscReal sum2 = 0.0;
  PetscReal linf = 0.0;
  PetscReal measure = 0.0;

  void add(PetscReal error, PetscReal weight) {
    sum2 += error * error * weight;
    linf = std::max(linf, std::abs(error));
    measure += weight;
  }

  Norms norms() const {
    if (measure <= 0.0) {
      return {};
    }
    return {std::sqrt(sum2 / measure), linf};
  }
};

void fillScalarFields(const ding2007::Grid &grid, Vec p, Vec beta) {
  DM dm = grid.scalarDM();
  PetscScalar *p_values = nullptr;
  PetscScalar *beta_values = nullptr;
  checkPetsc(VecGetArray(p, &p_values), "VecGetArray(p)");
  try {
    checkPetsc(VecGetArray(beta, &beta_values), "VecGetArray(beta)");
  } catch (...) {
    VecRestoreArray(p, &p_values);
    throw;
  }

  try {
    const auto &config = grid.config();
    for (PetscInt j = 0; j < config.ny; ++j) {
      const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
        writeCell(dm, p_values, i, j, pExact(x, y));
        writeCell(dm, beta_values, i, j, betaExact(x, y));
      }
    }
  } catch (...) {
    VecRestoreArray(beta, &beta_values);
    VecRestoreArray(p, &p_values);
    throw;
  }

  checkPetsc(VecRestoreArray(beta, &beta_values), "VecRestoreArray(beta)");
  checkPetsc(VecRestoreArray(p, &p_values), "VecRestoreArray(p)");
}

void fillVelocityField(const ding2007::Grid &grid, Vec velocity) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  try {
    const auto &config = grid.config();
    for (PetscInt j = 0; j < config.ny; ++j) {
      const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
        writeU(dm, values, face_i, j, uExact(x, y));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
        writeV(dm, values, i, face_j, vExact(x, y));
      }
    }
  } catch (...) {
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

Vec createSeqCellVec(const ding2007::Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, grid.config().nx * grid.config().ny,
                          &vec),
             "VecCreateSeq");
  return vec;
}

Mat createPoissonMatrix(const ding2007::Grid &grid) {
  Mat A = nullptr;
  const PetscInt n = grid.config().nx * grid.config().ny;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 5, nullptr, &A),
             "MatCreateSeqAIJ");
  return A;
}

void localToSeq(const ding2007::Grid &grid, Vec local, Vec seq) {
  const PetscScalar *local_values = nullptr;
  PetscScalar *seq_values = nullptr;
  checkPetsc(VecGetArrayRead(local, &local_values), "VecGetArrayRead(local)");
  try {
    checkPetsc(VecGetArray(seq, &seq_values), "VecGetArray(seq)");
  } catch (...) {
    VecRestoreArrayRead(local, &local_values);
    throw;
  }

  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        seq_values[rowId(grid, i, j)] =
            readCell(grid.scalarDM(), local_values, i, j);
      }
    }
  } catch (...) {
    VecRestoreArray(seq, &seq_values);
    VecRestoreArrayRead(local, &local_values);
    throw;
  }
  checkPetsc(VecRestoreArray(seq, &seq_values), "VecRestoreArray(seq)");
  checkPetsc(VecRestoreArrayRead(local, &local_values),
             "VecRestoreArrayRead(local)");
}

void seqToLocal(const ding2007::Grid &grid, Vec seq, Vec local) {
  const PetscScalar *seq_values = nullptr;
  PetscScalar *local_values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &seq_values), "VecGetArrayRead(seq)");
  try {
    checkPetsc(VecGetArray(local, &local_values), "VecGetArray(local)");
  } catch (...) {
    VecRestoreArrayRead(seq, &seq_values);
    throw;
  }

  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), local_values, i, j,
                  seq_values[rowId(grid, i, j)]);
      }
    }
  } catch (...) {
    VecRestoreArray(local, &local_values);
    VecRestoreArrayRead(seq, &seq_values);
    throw;
  }
  checkPetsc(VecRestoreArray(local, &local_values), "VecRestoreArray(local)");
  checkPetsc(VecRestoreArrayRead(seq, &seq_values), "VecRestoreArrayRead(seq)");
}

Norms cellFieldError(const ding2007::Grid &grid, Vec field,
                     PetscReal (*exact)(PetscReal, PetscReal)) {
  const auto &config = grid.config();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(field, &values), "VecGetArrayRead(field)");
  Accumulator acc;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
        const PetscReal error =
            PetscRealPart(readCell(grid.scalarDM(), values, i, j)) -
            exact(x, y);
        acc.add(error, config.dx * config.dy);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(field, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(field, &values), "VecRestoreArrayRead(field)");
  return acc.norms();
}

Norms gradientError(const ding2007::Grid &grid, Vec gradx, Vec grady) {
  const auto &config = grid.config();
  const PetscScalar *gx = nullptr;
  const PetscScalar *gy = nullptr;
  checkPetsc(VecGetArrayRead(gradx, &gx), "VecGetArrayRead(gradx)");
  try {
    checkPetsc(VecGetArrayRead(grady, &gy), "VecGetArrayRead(grady)");
  } catch (...) {
    VecRestoreArrayRead(gradx, &gx);
    throw;
  }

  Accumulator acc;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
        const PetscReal error =
            PetscRealPart(readU(grid.velocityDM(), gx, face_i, j)) -
            dpdxExact(x, y);
        acc.add(error, config.dx * config.dy);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
        const PetscReal error =
            PetscRealPart(readV(grid.velocityDM(), gy, i, face_j)) -
            dpdyExact(x, y);
        acc.add(error, config.dx * config.dy);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(grady, &gy);
    VecRestoreArrayRead(gradx, &gx);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(grady, &gy), "VecRestoreArrayRead(grady)");
  checkPetsc(VecRestoreArrayRead(gradx, &gx), "VecRestoreArrayRead(gradx)");
  return acc.norms();
}

Norms averageError(const ding2007::Grid &grid, Vec avgx, Vec avgy) {
  const auto &config = grid.config();
  const PetscScalar *ax = nullptr;
  const PetscScalar *ay = nullptr;
  checkPetsc(VecGetArrayRead(avgx, &ax), "VecGetArrayRead(avgx)");
  try {
    checkPetsc(VecGetArrayRead(avgy, &ay), "VecGetArrayRead(avgy)");
  } catch (...) {
    VecRestoreArrayRead(avgx, &ax);
    throw;
  }

  Accumulator acc;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const PetscReal y = (static_cast<PetscReal>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscReal x = static_cast<PetscReal>(face_i) * config.dx;
        const PetscReal error =
            PetscRealPart(readU(grid.velocityDM(), ax, face_i, j)) -
            pExact(x, y);
        acc.add(error, config.dx * config.dy);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const PetscReal y = static_cast<PetscReal>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal x = (static_cast<PetscReal>(i) + 0.5) * config.dx;
        const PetscReal error =
            PetscRealPart(readV(grid.velocityDM(), ay, i, face_j)) -
            pExact(x, y);
        acc.add(error, config.dx * config.dy);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(avgy, &ay);
    VecRestoreArrayRead(avgx, &ax);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(avgy, &ay), "VecRestoreArrayRead(avgy)");
  checkPetsc(VecRestoreArrayRead(avgx, &ax), "VecRestoreArrayRead(avgx)");
  return acc.norms();
}

Norms matApplyError(const ding2007::Grid &grid, Vec apply_local,
                    Vec mat_local) {
  const auto &config = grid.config();
  const PetscScalar *a = nullptr;
  const PetscScalar *m = nullptr;
  checkPetsc(VecGetArrayRead(apply_local, &a), "VecGetArrayRead(apply)");
  try {
    checkPetsc(VecGetArrayRead(mat_local, &m), "VecGetArrayRead(mat)");
  } catch (...) {
    VecRestoreArrayRead(apply_local, &a);
    throw;
  }
  Accumulator acc;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal error =
            PetscRealPart(readCell(grid.scalarDM(), m, i, j) -
                          readCell(grid.scalarDM(), a, i, j));
        acc.add(error, config.dx * config.dy);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(mat_local, &m);
    VecRestoreArrayRead(apply_local, &a);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(mat_local, &m), "VecRestoreArrayRead(mat)");
  checkPetsc(VecRestoreArrayRead(apply_local, &a),
             "VecRestoreArrayRead(apply)");
  return acc.norms();
}

struct Row {
  PetscInt N = 0;
  PetscReal h = 0.0;
  Norms grad;
  Norms div;
  Norms lap;
  Norms biharm;
  Norms average;
  Norms poisson;
  Norms mat_apply;
  PetscReal grad_order = 0.0 / 0.0;
  PetscReal div_order = 0.0 / 0.0;
  PetscReal lap_order = 0.0 / 0.0;
  PetscReal biharm_order = 0.0 / 0.0;
  PetscReal average_order = 0.0 / 0.0;
  PetscReal poisson_order = 0.0 / 0.0;
};

PetscReal observedOrder(PetscReal coarse, PetscReal fine) {
  if (coarse <= 0.0 || fine <= 0.0) {
    return 0.0 / 0.0;
  }
  return std::log(coarse / fine) / std::log(2.0);
}

Row runGrid(PetscInt n) {
  ding2007::Grid grid = makeGrid(n);
  const ding2007::BoundaryConfig boundary = periodicBoundary();
  ding2007::validateBoundaryConfig(grid, boundary);

  Vec p = grid.createScalarLocal();
  Vec beta = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  Vec bih = grid.createScalarLocal();
  Vec poisson = grid.createScalarLocal();
  Vec mat_poisson = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  Vec div = grid.createScalarLocal();
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  Vec avgx = grid.createVelocityLocal();
  Vec avgy = grid.createVelocityLocal();

  checkPetsc(VecSet(p, 0.0), "VecSet(p)");
  checkPetsc(VecSet(beta, 0.0), "VecSet(beta)");
  checkPetsc(VecSet(lap, 0.0), "VecSet(lap)");
  checkPetsc(VecSet(bih, 0.0), "VecSet(bih)");
  checkPetsc(VecSet(poisson, 0.0), "VecSet(poisson)");
  checkPetsc(VecSet(mat_poisson, 0.0), "VecSet(mat_poisson)");
  checkPetsc(VecSet(div, 0.0), "VecSet(div)");
  checkPetsc(VecSet(gradx, 0.0), "VecSet(gradx)");
  checkPetsc(VecSet(grady, 0.0), "VecSet(grady)");
  checkPetsc(VecSet(avgx, 0.0), "VecSet(avgx)");
  checkPetsc(VecSet(avgy, 0.0), "VecSet(avgy)");

  fillScalarFields(grid, p, beta);
  fillVelocityField(grid, velocity);
  ding2007::fillScalarGhosts(grid, boundary, p);
  ding2007::fillScalarGhosts(grid, boundary, beta);

  ding2007::gradientCellToXFace(grid, p, gradx);
  ding2007::gradientCellToYFace(grid, p, grady);
  ding2007::averageCellToXFace(grid, p, avgx);
  ding2007::averageCellToYFace(grid, p, avgy);
  ding2007::divergenceFaceToCell(grid, velocity, div);
  ding2007::laplacianCell(grid, p, lap);
  ding2007::biharmonicCell(grid, p, bih);
  ding2007::applyVariablePoissonCellBeta(grid, boundary, beta, p, poisson);

  Vec p_seq = createSeqCellVec(grid);
  Vec mat_seq = createSeqCellVec(grid);
  Mat A = createPoissonMatrix(grid);
  localToSeq(grid, p, p_seq);
  ding2007::assembleVariablePoissonCellBetaMatrix(grid, boundary, beta, A);
  checkPetsc(MatMult(A, p_seq, mat_seq), "MatMult(A,p)");
  seqToLocal(grid, mat_seq, mat_poisson);

  Row row;
  row.N = n;
  row.h = grid.config().dx;
  row.grad = gradientError(grid, gradx, grady);
  row.div = cellFieldError(grid, div, divExact);
  row.lap = cellFieldError(grid, lap, lapExact);
  row.biharm = cellFieldError(grid, bih, bihExact);
  row.average = averageError(grid, avgx, avgy);
  row.poisson = cellFieldError(grid, poisson, poissonExact);
  row.mat_apply = matApplyError(grid, poisson, mat_poisson);

  MatDestroy(&A);
  VecDestroy(&mat_seq);
  VecDestroy(&p_seq);
  VecDestroy(&avgy);
  VecDestroy(&avgx);
  VecDestroy(&grady);
  VecDestroy(&gradx);
  VecDestroy(&div);
  VecDestroy(&velocity);
  VecDestroy(&mat_poisson);
  VecDestroy(&poisson);
  VecDestroy(&bih);
  VecDestroy(&lap);
  VecDestroy(&beta);
  VecDestroy(&p);
  return row;
}

void addOrders(std::vector<Row> &rows) {
  for (std::size_t i = 1; i < rows.size(); ++i) {
    rows[i].grad_order = observedOrder(rows[i - 1].grad.l2, rows[i].grad.l2);
    rows[i].div_order = observedOrder(rows[i - 1].div.l2, rows[i].div.l2);
    rows[i].lap_order = observedOrder(rows[i - 1].lap.l2, rows[i].lap.l2);
    rows[i].biharm_order =
        observedOrder(rows[i - 1].biharm.l2, rows[i].biharm.l2);
    rows[i].average_order =
        observedOrder(rows[i - 1].average.l2, rows[i].average.l2);
    rows[i].poisson_order =
        observedOrder(rows[i - 1].poisson.l2, rows[i].poisson.l2);
  }
}

void writeCsv(const std::filesystem::path &path, const std::vector<Row> &rows) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path.string());
  }
  out << std::setprecision(17);
  out << "N,h,"
         "grad_l2,grad_linf,"
         "div_l2,div_linf,"
         "lap_l2,lap_linf,"
         "biharm_l2,biharm_linf,"
         "average_l2,average_linf,"
         "poisson_l2,poisson_linf,"
         "mat_apply_l2,mat_apply_linf,"
         "grad_order,div_order,lap_order,biharm_order,average_order,"
         "poisson_order\n";
  for (const Row &row : rows) {
    out << row.N << ',' << row.h << ',' << row.grad.l2 << ','
        << row.grad.linf << ',' << row.div.l2 << ',' << row.div.linf << ','
        << row.lap.l2 << ',' << row.lap.linf << ',' << row.biharm.l2 << ','
        << row.biharm.linf << ',' << row.average.l2 << ','
        << row.average.linf << ',' << row.poisson.l2 << ','
        << row.poisson.linf << ',' << row.mat_apply.l2 << ','
        << row.mat_apply.linf << ',' << row.grad_order << ','
        << row.div_order << ',' << row.lap_order << ','
        << row.biharm_order << ',' << row.average_order << ','
        << row.poisson_order << '\n';
  }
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
      throw std::runtime_error("MPI_Comm_size failed");
    }
    if (mpi_size != 1) {
      throw std::runtime_error(
          "benchmark_operator_mms is single-core only; run with one MPI rank");
    }

    char output_buffer[PETSC_MAX_PATH_LEN] =
        "artifacts/benchmarks/operator_mms/operator_mms_errors.csv";
    PetscBool output_set = PETSC_FALSE;
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-output", output_buffer,
                                     sizeof(output_buffer), &output_set),
               "PetscOptionsGetString(-output)");

    std::vector<PetscInt> grids = {16, 32, 64, 128};
    std::vector<Row> rows;
    for (PetscInt n : grids) {
      rows.push_back(runGrid(n));
      const Row &row = rows.back();
      std::cout << "N=" << row.N << " h=" << row.h
                << " grad_l2=" << row.grad.l2
                << " div_l2=" << row.div.l2 << " lap_l2=" << row.lap.l2
                << " biharm_l2=" << row.biharm.l2
                << " average_l2=" << row.average.l2
                << " poisson_l2=" << row.poisson.l2
                << " mat_apply_linf=" << row.mat_apply.linf << '\n';
    }
    addOrders(rows);
    writeCsv(output_buffer, rows);
    std::cout << "wrote " << output_buffer << '\n';
  } catch (const std::exception &ex) {
    std::cerr << "benchmark_operator_mms exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}

