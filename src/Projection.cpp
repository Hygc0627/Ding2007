#include "Projection.hpp"

#include "MaterialProperties.hpp"
#include "Operators.hpp"
#include "VariablePoisson.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ding2007 {
namespace {

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                             std::to_string(ierr));
  }
}

void checkSingleRank(DM dm) {
  MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
  int mpi_size = 0;
  const int ierr = MPI_Comm_size(comm, &mpi_size);
  if (ierr != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_size failed during projection operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Projection solver is currently single-core only");
  }
}

bool isSupportedPressureBoundary(ScalarBCType type) {
  return type == ScalarBCType::Periodic || type == ScalarBCType::NeumannZero;
}

void validateProjectionBoundary(const Grid &grid,
                                const BoundaryConfig &boundary) {
  validateBoundaryConfig(grid, boundary);
  if (!isSupportedPressureBoundary(boundary.scalarLeft) ||
      !isSupportedPressureBoundary(boundary.scalarRight) ||
      !isSupportedPressureBoundary(boundary.scalarBottom) ||
      !isSupportedPressureBoundary(boundary.scalarTop)) {
    throw std::invalid_argument(
        "Projection supports only Periodic and NeumannZero pressure boundaries");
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

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i, PetscInt j) {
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

PetscInt rowId(const GridConfig &config, PetscInt i, PetscInt j) {
  return j * config.nx + i;
}

Vec createSeqCellVec(const Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, grid.config().nx * grid.config().ny,
                          &vec),
             "VecCreateSeq");
  return vec;
}

Mat createProjectionMatrix(const Grid &grid) {
  const PetscInt n = grid.config().nx * grid.config().ny;
  Mat A = nullptr;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 5, nullptr, &A),
             "MatCreateSeqAIJ");
  return A;
}

void localToSeq(const Grid &grid, Vec local, Vec seq) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *local_values = nullptr;
  PetscScalar *seq_values = nullptr;
  checkPetsc(VecGetArrayRead(local, &local_values), "VecGetArrayRead(local)");
  try {
    checkPetsc(VecGetArray(seq, &seq_values), "VecGetArray(seq)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        seq_values[rowId(config, i, j)] = readCell(dm, local_values, i, j);
      }
    }
  } catch (...) {
    if (seq_values != nullptr) {
      VecRestoreArray(seq, &seq_values);
    }
    VecRestoreArrayRead(local, &local_values);
    throw;
  }
  checkPetsc(VecRestoreArray(seq, &seq_values), "VecRestoreArray(seq)");
  checkPetsc(VecRestoreArrayRead(local, &local_values),
             "VecRestoreArrayRead(local)");
}

void seqToLocal(const Grid &grid, Vec seq, Vec local) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *seq_values = nullptr;
  PetscScalar *local_values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &seq_values), "VecGetArrayRead(seq)");
  try {
    checkPetsc(VecGetArray(local, &local_values), "VecGetArray(local)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, local_values, i, j, seq_values[rowId(config, i, j)]);
      }
    }
  } catch (...) {
    if (local_values != nullptr) {
      VecRestoreArray(local, &local_values);
    }
    VecRestoreArrayRead(seq, &seq_values);
    throw;
  }
  checkPetsc(VecRestoreArray(local, &local_values), "VecRestoreArray(local)");
  checkPetsc(VecRestoreArrayRead(seq, &seq_values), "VecRestoreArrayRead(seq)");
}

void imposeReferencePressure(const Grid &grid, Mat A, Vec rhs, Vec pressure) {
  const PetscInt reference_row = rowId(grid.config(), 0, 0);
  checkPetsc(VecSetValue(pressure, reference_row, 0.0, INSERT_VALUES),
             "VecSetValue(reference pressure)");
  checkPetsc(VecAssemblyBegin(pressure),
             "VecAssemblyBegin(reference pressure)");
  checkPetsc(VecAssemblyEnd(pressure), "VecAssemblyEnd(reference pressure)");
  checkPetsc(MatZeroRowsColumns(A, 1, &reference_row, 1.0, pressure, rhs),
             "MatZeroRowsColumns(reference pressure)");
}

ProjectionSolveInfo solveLinearProjectionSystem(const Grid &grid, Mat A,
                                                Vec rhsLocal,
                                                Vec pressureLocal) {
  Vec rhs = createSeqCellVec(grid);
  Vec pressure = createSeqCellVec(grid);
  localToSeq(grid, rhsLocal, rhs);
  localToSeq(grid, pressureLocal, pressure);
  imposeReferencePressure(grid, A, rhs, pressure);

  KSP ksp = nullptr;
  checkPetsc(KSPCreate(PETSC_COMM_SELF, &ksp), "KSPCreate");
  checkPetsc(KSPSetOptionsPrefix(ksp, "proj_"), "KSPSetOptionsPrefix");
  checkPetsc(KSPSetOperators(ksp, A, A), "KSPSetOperators");
  checkPetsc(KSPSetType(ksp, KSPCG), "KSPSetType(KSPCG)");
  checkPetsc(KSPSetInitialGuessNonzero(ksp, PETSC_TRUE),
             "KSPSetInitialGuessNonzero");
  PC pc = nullptr;
  checkPetsc(KSPGetPC(ksp, &pc), "KSPGetPC");
  checkPetsc(PCSetType(pc, PCGAMG), "PCSetType(PCGAMG)");
  checkPetsc(KSPSetTolerances(ksp, 0.0, 1.0e-10, PETSC_INFINITY,
                              PETSC_DEFAULT),
             "KSPSetTolerances");
  checkPetsc(KSPSetFromOptions(ksp), "KSPSetFromOptions");
  checkPetsc(KSPSolve(ksp, rhs, pressure), "KSPSolve");

  ProjectionSolveInfo info;
  checkPetsc(KSPGetConvergedReason(ksp, &info.reason),
             "KSPGetConvergedReason");
  checkPetsc(KSPGetIterationNumber(ksp, &info.iterations),
             "KSPGetIterationNumber");
  checkPetsc(KSPGetResidualNorm(ksp, &info.residualNorm), "KSPGetResidualNorm");
  if (info.reason < 0) {
    const KSPConvergedReason reason = info.reason;
    const PetscInt iterations = info.iterations;
    const PetscReal residual = info.residualNorm;
    KSPDestroy(&ksp);
    VecDestroy(&pressure);
    VecDestroy(&rhs);
    throw std::runtime_error("Projection pressure KSP solve failed, reason=" +
                             std::to_string(static_cast<int>(reason)) +
                             ", iterations=" + std::to_string(iterations) +
                             ", residual=" + std::to_string(residual));
  }

  seqToLocal(grid, pressure, pressureLocal);

  checkPetsc(KSPDestroy(&ksp), "KSPDestroy");
  checkPetsc(VecDestroy(&pressure), "VecDestroy(pressure)");
  checkPetsc(VecDestroy(&rhs), "VecDestroy(rhs)");
  return info;
}

struct ProjectionSolverCache {
  PetscInt nx = -1;
  PetscInt ny = -1;
  PetscReal dx = -1.0;
  PetscReal dy = -1.0;
  ScalarBCType left = ScalarBCType::Periodic;
  ScalarBCType right = ScalarBCType::Periodic;
  ScalarBCType bottom = ScalarBCType::Periodic;
  ScalarBCType top = ScalarBCType::Periodic;
  Mat A = nullptr;
  KSP ksp = nullptr;
  Vec rhsCompatibleLocal = nullptr;
  Vec rhs = nullptr;
  Vec pressure = nullptr;
};

ProjectionSolverCache &projectionSolverCache() {
  static ProjectionSolverCache cache;
  return cache;
}

bool sameReal(double a, double b) {
  return std::abs(a - b) <=
         1.0e-14 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

bool cacheMatches(const ProjectionSolverCache &cache, const Grid &grid,
                  const BoundaryConfig &boundary) {
  const GridConfig &config = grid.config();
  return cache.A != nullptr && cache.ksp != nullptr &&
         cache.rhsCompatibleLocal != nullptr && cache.rhs != nullptr &&
         cache.pressure != nullptr && cache.nx == config.nx &&
         cache.ny == config.ny && sameReal(cache.dx, config.dx) &&
         sameReal(cache.dy, config.dy) && cache.left == boundary.scalarLeft &&
         cache.right == boundary.scalarRight &&
         cache.bottom == boundary.scalarBottom && cache.top == boundary.scalarTop;
}

void clearProjectionSolverCache(ProjectionSolverCache &cache) {
  if (cache.ksp != nullptr) {
    checkPetsc(KSPDestroy(&cache.ksp), "KSPDestroy(projection cache)");
  }
  if (cache.A != nullptr) {
    checkPetsc(MatDestroy(&cache.A), "MatDestroy(projection cache)");
  }
  if (cache.rhsCompatibleLocal != nullptr) {
    checkPetsc(VecDestroy(&cache.rhsCompatibleLocal),
               "VecDestroy(projection compatible rhs local cache)");
  }
  if (cache.rhs != nullptr) {
    checkPetsc(VecDestroy(&cache.rhs), "VecDestroy(projection rhs cache)");
  }
  if (cache.pressure != nullptr) {
    checkPetsc(VecDestroy(&cache.pressure),
               "VecDestroy(projection pressure cache)");
  }
  cache = ProjectionSolverCache{};
}

ProjectionSolverCache &ensureProjectionSolverCache(
    const Grid &grid, const BoundaryConfig &boundary) {
  ProjectionSolverCache &cache = projectionSolverCache();
  if (cacheMatches(cache, grid, boundary)) {
    return cache;
  }

  clearProjectionSolverCache(cache);
  const GridConfig &config = grid.config();
  cache.nx = config.nx;
  cache.ny = config.ny;
  cache.dx = config.dx;
  cache.dy = config.dy;
  cache.left = boundary.scalarLeft;
  cache.right = boundary.scalarRight;
  cache.bottom = boundary.scalarBottom;
  cache.top = boundary.scalarTop;
  cache.A = createProjectionMatrix(grid);
  checkPetsc(MatSetOption(cache.A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE),
             "MatSetOption(projection cache new nonzero allocation)");
  cache.rhsCompatibleLocal = grid.createScalarLocal();
  cache.rhs = createSeqCellVec(grid);
  cache.pressure = createSeqCellVec(grid);
  checkPetsc(KSPCreate(PETSC_COMM_SELF, &cache.ksp),
             "KSPCreate(projection cache)");
  checkPetsc(KSPSetOptionsPrefix(cache.ksp, "proj_"),
             "KSPSetOptionsPrefix(projection cache)");
  checkPetsc(KSPSetType(cache.ksp, KSPCG),
             "KSPSetType(KSPCG projection cache)");
  checkPetsc(KSPSetInitialGuessNonzero(cache.ksp, PETSC_TRUE),
             "KSPSetInitialGuessNonzero(projection cache)");
  PC pc = nullptr;
  checkPetsc(KSPGetPC(cache.ksp, &pc), "KSPGetPC(projection cache)");
  checkPetsc(PCSetType(pc, PCGAMG), "PCSetType(PCGAMG projection cache)");
  checkPetsc(KSPSetTolerances(cache.ksp, 0.0, 1.0e-10, PETSC_INFINITY,
                              PETSC_DEFAULT),
             "KSPSetTolerances(projection cache)");
  checkPetsc(KSPSetFromOptions(cache.ksp),
             "KSPSetFromOptions(projection cache)");
  return cache;
}

ProjectionSolveInfo solveCachedProjectionSystem(const Grid &grid,
                                                ProjectionSolverCache &cache,
                                                Vec rhsLocal,
                                                Vec pressureLocal) {
  localToSeq(grid, rhsLocal, cache.rhs);
  localToSeq(grid, pressureLocal, cache.pressure);
  imposeReferencePressure(grid, cache.A, cache.rhs, cache.pressure);

  checkPetsc(KSPSetOperators(cache.ksp, cache.A, cache.A),
             "KSPSetOperators(projection cache)");
  checkPetsc(KSPSolve(cache.ksp, cache.rhs, cache.pressure),
             "KSPSolve(projection cache)");

  ProjectionSolveInfo info;
  checkPetsc(KSPGetConvergedReason(cache.ksp, &info.reason),
             "KSPGetConvergedReason(projection cache)");
  checkPetsc(KSPGetIterationNumber(cache.ksp, &info.iterations),
             "KSPGetIterationNumber(projection cache)");
  checkPetsc(KSPGetResidualNorm(cache.ksp, &info.residualNorm),
             "KSPGetResidualNorm(projection cache)");
  if (info.reason < 0) {
    throw std::runtime_error(
        "Projection pressure KSP solve failed, reason=" +
        std::to_string(static_cast<int>(info.reason)) +
        ", iterations=" + std::to_string(info.iterations) +
        ", residual=" + std::to_string(info.residualNorm));
  }

  seqToLocal(grid, cache.pressure, pressureLocal);
  return info;
}

void scaleCellVec(const Grid &grid, Vec vec, PetscScalar scale) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray(scaleCellVec)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, values, i, j, scale * readCell(dm, values, i, j));
      }
    }
  } catch (...) {
    VecRestoreArray(vec, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray(scaleCellVec)");
}

} // namespace

void assembleProjectionRHS(const Grid &grid, const BoundaryConfig &boundary,
                           Vec uStarLocal, double dt, Vec rhsPLocal) {
  checkSingleRank(grid.scalarDM());
  validateProjectionBoundary(grid, boundary);
  if (dt <= 0.0) {
    throw std::invalid_argument("Projection dt must be positive");
  }

  applyVelocityBoundary(grid, boundary, uStarLocal);
  divergenceFaceToCell(grid, uStarLocal, rhsPLocal);
  scaleCellVec(grid, rhsPLocal, 1.0 / dt);
}

ProjectionSolveInfo solveProjectionPressure(const Grid &grid,
                                            const BoundaryConfig &boundary,
                                            Vec rhoCellLocal, Vec rhsPLocal,
                                            Vec pressureLocal) {
  checkSingleRank(grid.scalarDM());
  validateProjectionBoundary(grid, boundary);

  ProjectionSolverCache &cache = ensureProjectionSolverCache(grid, boundary);
  checkPetsc(VecCopy(rhsPLocal, cache.rhsCompatibleLocal),
             "VecCopy(rhsCompatible)");

  assembleVariablePoissonCellDensityMatrix(grid, boundary, rhoCellLocal,
                                           cache.A);
  removeMean(grid, cache.rhsCompatibleLocal);
  // The assembled finite-volume Laplacian has the conventional negative
  // semidefinite sign. Flip both sides so CG/GAMG sees an SPD operator while
  // preserving the pressure solution.
  checkPetsc(MatScale(cache.A, -1.0), "MatScale(projection SPD sign)");
  checkPetsc(VecScale(cache.rhsCompatibleLocal, -1.0),
             "VecScale(projection RHS sign)");

  ProjectionSolveInfo info = solveCachedProjectionSystem(
      grid, cache, cache.rhsCompatibleLocal, pressureLocal);

  return info;
}

void correctVelocity(const Grid &grid, const BoundaryConfig &boundary,
                     Vec uStarLocal, Vec rhoCellLocal, Vec pressureLocal,
                     double dt, Vec uNewLocal) {
  checkSingleRank(grid.scalarDM());
  validateProjectionBoundary(grid, boundary);
  if (dt <= 0.0) {
    throw std::invalid_argument("Projection dt must be positive");
  }

  // General projection boundary would be:
  // beta dp/dn = (u_star_n - u_bc_n) / dt.
  // This task enforces u_star_n = u_bc_n first, so homogeneous Neumann is used.
  fillScalarGhosts(grid, boundary, pressureLocal);

  Vec betaX = grid.createVelocityLocal();
  Vec betaY = grid.createVelocityLocal();
  computeBetaXFace(grid, rhoCellLocal, betaX);
  computeBetaYFace(grid, rhoCellLocal, betaY);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *u_star = nullptr;
  const PetscScalar *pressure = nullptr;
  const PetscScalar *betax = nullptr;
  const PetscScalar *betay = nullptr;
  PetscScalar *u_new = nullptr;

  checkPetsc(VecGetArrayRead(uStarLocal, &u_star),
             "VecGetArrayRead(uStarLocal)");
  try {
    checkPetsc(VecGetArrayRead(pressureLocal, &pressure),
               "VecGetArrayRead(pressureLocal)");
    checkPetsc(VecGetArrayRead(betaX, &betax), "VecGetArrayRead(betaX)");
    checkPetsc(VecGetArrayRead(betaY, &betay), "VecGetArrayRead(betaY)");
    checkPetsc(VecSet(uNewLocal, 0.0), "VecSet(uNewLocal)");
    checkPetsc(VecGetArray(uNewLocal, &u_new), "VecGetArray(uNewLocal)");
  } catch (...) {
    if (u_new != nullptr) {
      VecRestoreArray(uNewLocal, &u_new);
    }
    if (betay != nullptr) {
      VecRestoreArrayRead(betaY, &betay);
    }
    if (betax != nullptr) {
      VecRestoreArrayRead(betaX, &betax);
    }
    if (pressure != nullptr) {
      VecRestoreArrayRead(pressureLocal, &pressure);
    }
    VecRestoreArrayRead(uStarLocal, &u_star);
    VecDestroy(&betaY);
    VecDestroy(&betaX);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscScalar gradp =
            (readCell(scalar_dm, pressure, face_i, j) -
             readCell(scalar_dm, pressure, face_i - 1, j)) /
            config.dx;
        const PetscScalar corrected =
            readU(velocity_dm, u_star, face_i, j) -
            dt * readU(velocity_dm, betax, face_i, j) * gradp;
        writeU(velocity_dm, u_new, face_i, j, corrected);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar gradp =
            (readCell(scalar_dm, pressure, i, face_j) -
             readCell(scalar_dm, pressure, i, face_j - 1)) /
            config.dy;
        const PetscScalar corrected =
            readV(velocity_dm, u_star, i, face_j) -
            dt * readV(velocity_dm, betay, i, face_j) * gradp;
        writeV(velocity_dm, u_new, i, face_j, corrected);
      }
    }
  } catch (...) {
    VecRestoreArray(uNewLocal, &u_new);
    VecRestoreArrayRead(betaY, &betay);
    VecRestoreArrayRead(betaX, &betax);
    VecRestoreArrayRead(pressureLocal, &pressure);
    VecRestoreArrayRead(uStarLocal, &u_star);
    VecDestroy(&betaY);
    VecDestroy(&betaX);
    throw;
  }

  checkPetsc(VecRestoreArray(uNewLocal, &u_new), "VecRestoreArray(uNewLocal)");
  checkPetsc(VecRestoreArrayRead(betaY, &betay), "VecRestoreArrayRead(betaY)");
  checkPetsc(VecRestoreArrayRead(betaX, &betax), "VecRestoreArrayRead(betaX)");
  checkPetsc(VecRestoreArrayRead(pressureLocal, &pressure),
             "VecRestoreArrayRead(pressureLocal)");
  checkPetsc(VecRestoreArrayRead(uStarLocal, &u_star),
             "VecRestoreArrayRead(uStarLocal)");
  checkPetsc(VecDestroy(&betaY), "VecDestroy(betaY)");
  checkPetsc(VecDestroy(&betaX), "VecDestroy(betaX)");

  applyVelocityBoundary(grid, boundary, uNewLocal);
}

ProjectionSolveInfo projectVelocity(const Grid &grid,
                                    const BoundaryConfig &boundary,
                                    Vec uStarLocal, Vec rhoCellLocal,
                                    double dt, Vec pressureLocal,
                                    Vec uNewLocal) {
  checkSingleRank(grid.scalarDM());
  validateProjectionBoundary(grid, boundary);

  applyVelocityBoundary(grid, boundary, uStarLocal);
  Vec rhs = grid.createScalarLocal();
  Vec phi = grid.createScalarLocal();
  checkPetsc(VecSet(phi, 0.0), "VecSet(projection pressure increment)");
  assembleProjectionRHS(grid, boundary, uStarLocal, dt, rhs);
  ProjectionSolveInfo info =
      solveProjectionPressure(grid, boundary, rhoCellLocal, rhs, phi);
  correctVelocity(grid, boundary, uStarLocal, rhoCellLocal, phi, dt, uNewLocal);
  checkPetsc(VecAXPY(pressureLocal, 1.0, phi),
             "VecAXPY(update incremental pressure)");
  applyVelocityBoundary(grid, boundary, uNewLocal);
  checkPetsc(VecDestroy(&phi), "VecDestroy(phi)");
  checkPetsc(VecDestroy(&rhs), "VecDestroy(rhs)");
  return info;
}

} // namespace ding2007
