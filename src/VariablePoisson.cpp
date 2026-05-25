#include "VariablePoisson.hpp"

#include <array>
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
    throw std::runtime_error("MPI_Comm_size failed during variable Poisson operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Variable Poisson is currently single-core only");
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

PetscInt rowId(const GridConfig &config, PetscInt i, PetscInt j) {
  return j * config.nx + i;
}

bool isSupportedPressureBoundary(ScalarBCType type) {
  return type == ScalarBCType::Periodic || type == ScalarBCType::NeumannZero;
}

bool hasOnlyPressureBoundaries(const BoundaryConfig &boundary) {
  return isSupportedPressureBoundary(boundary.scalarLeft) &&
         isSupportedPressureBoundary(boundary.scalarRight) &&
         isSupportedPressureBoundary(boundary.scalarBottom) &&
         isSupportedPressureBoundary(boundary.scalarTop);
}

bool isPeriodicPair(ScalarBCType a, ScalarBCType b) {
  return a == ScalarBCType::Periodic && b == ScalarBCType::Periodic;
}

void validatePressureBoundary(const Grid &grid, const BoundaryConfig &boundary) {
  validateBoundaryConfig(grid, boundary);
  if (!hasOnlyPressureBoundaries(boundary)) {
    throw std::invalid_argument(
        "Variable Poisson supports only Periodic and NeumannZero scalar boundaries");
  }
}

struct Neighbor {
  bool active = false;
  PetscInt i = 0;
  PetscInt j = 0;
};

Neighbor eastNeighbor(const GridConfig &config, const BoundaryConfig &boundary,
                      PetscInt i, PetscInt j) {
  if (i + 1 < config.nx) {
    return {true, i + 1, j};
  }
  if (isPeriodicPair(boundary.scalarLeft, boundary.scalarRight)) {
    return {true, 0, j};
  }
  return {};
}

Neighbor westNeighbor(const GridConfig &config, const BoundaryConfig &boundary,
                      PetscInt i, PetscInt j) {
  if (i > 0) {
    return {true, i - 1, j};
  }
  if (isPeriodicPair(boundary.scalarLeft, boundary.scalarRight)) {
    return {true, config.nx - 1, j};
  }
  return {};
}

Neighbor northNeighbor(const GridConfig &config, const BoundaryConfig &boundary,
                       PetscInt i, PetscInt j) {
  if (j + 1 < config.ny) {
    return {true, i, j + 1};
  }
  if (isPeriodicPair(boundary.scalarBottom, boundary.scalarTop)) {
    return {true, i, 0};
  }
  return {};
}

Neighbor southNeighbor(const GridConfig &config, const BoundaryConfig &boundary,
                       PetscInt i, PetscInt j) {
  if (j > 0) {
    return {true, i, j - 1};
  }
  if (isPeriodicPair(boundary.scalarBottom, boundary.scalarTop)) {
    return {true, i, config.ny - 1};
  }
  return {};
}

PetscScalar faceAverage(DM dm, const PetscScalar *beta, PetscInt i0, PetscInt j0,
                        PetscInt i1, PetscInt j1) {
  return 0.5 * (readCell(dm, beta, i0, j0) + readCell(dm, beta, i1, j1));
}

PetscScalar inverseFaceDensityAverage(DM dm, const PetscScalar *rho,
                                      PetscInt i0, PetscInt j0, PetscInt i1,
                                      PetscInt j1) {
  const PetscScalar rho_face =
      0.5 * (readCell(dm, rho, i0, j0) + readCell(dm, rho, i1, j1));
  if (rho_face == 0.0) {
    throw std::domain_error(
        "Variable Poisson density operator encountered zero face density");
  }
  return 1.0 / rho_face;
}

void setMatrixEntry(Mat A, PetscInt row, PetscInt col, PetscScalar value) {
  checkPetsc(MatSetValue(A, row, col, value, ADD_VALUES), "MatSetValue");
}

} // namespace

void applyVariablePoissonCellBeta(const Grid &grid,
                                  const BoundaryConfig &boundary,
                                  Vec betaCellLocal, Vec pLocal, Vec ApLocal) {
  checkSingleRank(grid.scalarDM());
  validatePressureBoundary(grid, boundary);

  fillScalarGhosts(grid, boundary, betaCellLocal);
  fillScalarGhosts(grid, boundary, pLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);

  const PetscScalar *beta = nullptr;
  const PetscScalar *p = nullptr;
  PetscScalar *Ap = nullptr;

  checkPetsc(VecGetArrayRead(betaCellLocal, &beta),
             "VecGetArrayRead(betaCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(pLocal, &p), "VecGetArrayRead(pLocal)");
    checkPetsc(VecGetArray(ApLocal, &Ap), "VecGetArray(ApLocal)");
  } catch (...) {
    if (p != nullptr) {
      VecRestoreArrayRead(pLocal, &p);
    }
    VecRestoreArrayRead(betaCellLocal, &beta);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar pc = readCell(dm, p, i, j);
        const PetscScalar beta_e = faceAverage(dm, beta, i, j, i + 1, j);
        const PetscScalar beta_w = faceAverage(dm, beta, i, j, i - 1, j);
        const PetscScalar beta_n = faceAverage(dm, beta, i, j, i, j + 1);
        const PetscScalar beta_s = faceAverage(dm, beta, i, j, i, j - 1);

        const PetscScalar value =
            (beta_e * (readCell(dm, p, i + 1, j) - pc) -
             beta_w * (pc - readCell(dm, p, i - 1, j))) *
                inv_dx2 +
            (beta_n * (readCell(dm, p, i, j + 1) - pc) -
             beta_s * (pc - readCell(dm, p, i, j - 1))) *
                inv_dy2;
        writeCell(dm, Ap, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(ApLocal, &Ap);
    VecRestoreArrayRead(pLocal, &p);
    VecRestoreArrayRead(betaCellLocal, &beta);
    throw;
  }

  checkPetsc(VecRestoreArray(ApLocal, &Ap), "VecRestoreArray(ApLocal)");
  checkPetsc(VecRestoreArrayRead(pLocal, &p), "VecRestoreArrayRead(pLocal)");
  checkPetsc(VecRestoreArrayRead(betaCellLocal, &beta),
             "VecRestoreArrayRead(betaCellLocal)");
}

void assembleVariablePoissonCellBetaMatrix(const Grid &grid,
                                           const BoundaryConfig &boundary,
                                           Vec betaCellLocal, Mat A) {
  checkSingleRank(grid.scalarDM());
  validatePressureBoundary(grid, boundary);
  fillScalarGhosts(grid, boundary, betaCellLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);

  const PetscScalar *beta = nullptr;
  checkPetsc(VecGetArrayRead(betaCellLocal, &beta),
             "VecGetArrayRead(betaCellLocal)");

  try {
    checkPetsc(MatZeroEntries(A), "MatZeroEntries");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscInt row = rowId(config, i, j);
        PetscScalar diagonal = 0.0;

        const std::array<Neighbor, 4> neighbors = {
            eastNeighbor(config, boundary, i, j),
            westNeighbor(config, boundary, i, j),
            northNeighbor(config, boundary, i, j),
            southNeighbor(config, boundary, i, j)};
        const std::array<PetscScalar, 4> coeffs = {
            faceAverage(dm, beta, i, j, i + 1, j) * inv_dx2,
            faceAverage(dm, beta, i, j, i - 1, j) * inv_dx2,
            faceAverage(dm, beta, i, j, i, j + 1) * inv_dy2,
            faceAverage(dm, beta, i, j, i, j - 1) * inv_dy2};

        for (std::size_t k = 0; k < neighbors.size(); ++k) {
          if (!neighbors[k].active) {
            continue;
          }
          setMatrixEntry(A, row, rowId(config, neighbors[k].i, neighbors[k].j),
                         coeffs[k]);
          diagonal -= coeffs[k];
        }
        setMatrixEntry(A, row, row, diagonal);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(betaCellLocal, &beta);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(betaCellLocal, &beta),
             "VecRestoreArrayRead(betaCellLocal)");
  checkPetsc(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
  checkPetsc(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
}

void applyVariablePoissonCellDensity(const Grid &grid,
                                     const BoundaryConfig &boundary,
                                     Vec rhoCellLocal, Vec pLocal,
                                     Vec ApLocal) {
  checkSingleRank(grid.scalarDM());
  validatePressureBoundary(grid, boundary);

  fillScalarGhosts(grid, boundary, rhoCellLocal);
  fillScalarGhosts(grid, boundary, pLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);

  const PetscScalar *rho = nullptr;
  const PetscScalar *p = nullptr;
  PetscScalar *Ap = nullptr;

  checkPetsc(VecGetArrayRead(rhoCellLocal, &rho),
             "VecGetArrayRead(rhoCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(pLocal, &p), "VecGetArrayRead(pLocal)");
    checkPetsc(VecGetArray(ApLocal, &Ap), "VecGetArray(ApLocal)");
  } catch (...) {
    if (p != nullptr) {
      VecRestoreArrayRead(pLocal, &p);
    }
    VecRestoreArrayRead(rhoCellLocal, &rho);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar pc = readCell(dm, p, i, j);
        const PetscScalar beta_e =
            inverseFaceDensityAverage(dm, rho, i, j, i + 1, j);
        const PetscScalar beta_w =
            inverseFaceDensityAverage(dm, rho, i, j, i - 1, j);
        const PetscScalar beta_n =
            inverseFaceDensityAverage(dm, rho, i, j, i, j + 1);
        const PetscScalar beta_s =
            inverseFaceDensityAverage(dm, rho, i, j, i, j - 1);

        const PetscScalar value =
            (beta_e * (readCell(dm, p, i + 1, j) - pc) -
             beta_w * (pc - readCell(dm, p, i - 1, j))) *
                inv_dx2 +
            (beta_n * (readCell(dm, p, i, j + 1) - pc) -
             beta_s * (pc - readCell(dm, p, i, j - 1))) *
                inv_dy2;
        writeCell(dm, Ap, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(ApLocal, &Ap);
    VecRestoreArrayRead(pLocal, &p);
    VecRestoreArrayRead(rhoCellLocal, &rho);
    throw;
  }

  checkPetsc(VecRestoreArray(ApLocal, &Ap), "VecRestoreArray(ApLocal)");
  checkPetsc(VecRestoreArrayRead(pLocal, &p), "VecRestoreArrayRead(pLocal)");
  checkPetsc(VecRestoreArrayRead(rhoCellLocal, &rho),
             "VecRestoreArrayRead(rhoCellLocal)");
}

void assembleVariablePoissonCellDensityMatrix(const Grid &grid,
                                              const BoundaryConfig &boundary,
                                              Vec rhoCellLocal, Mat A) {
  checkSingleRank(grid.scalarDM());
  validatePressureBoundary(grid, boundary);
  fillScalarGhosts(grid, boundary, rhoCellLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);

  const PetscScalar *rho = nullptr;
  checkPetsc(VecGetArrayRead(rhoCellLocal, &rho),
             "VecGetArrayRead(rhoCellLocal)");

  try {
    checkPetsc(MatZeroEntries(A), "MatZeroEntries");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscInt row = rowId(config, i, j);
        PetscScalar diagonal = 0.0;

        const std::array<Neighbor, 4> neighbors = {
            eastNeighbor(config, boundary, i, j),
            westNeighbor(config, boundary, i, j),
            northNeighbor(config, boundary, i, j),
            southNeighbor(config, boundary, i, j)};
        const std::array<PetscScalar, 4> coeffs = {
            inverseFaceDensityAverage(dm, rho, i, j, i + 1, j) * inv_dx2,
            inverseFaceDensityAverage(dm, rho, i, j, i - 1, j) * inv_dx2,
            inverseFaceDensityAverage(dm, rho, i, j, i, j + 1) * inv_dy2,
            inverseFaceDensityAverage(dm, rho, i, j, i, j - 1) * inv_dy2};

        for (std::size_t k = 0; k < neighbors.size(); ++k) {
          if (!neighbors[k].active) {
            continue;
          }
          setMatrixEntry(A, row, rowId(config, neighbors[k].i, neighbors[k].j),
                         coeffs[k]);
          diagonal -= coeffs[k];
        }
        setMatrixEntry(A, row, row, diagonal);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(rhoCellLocal, &rho);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(rhoCellLocal, &rho),
             "VecRestoreArrayRead(rhoCellLocal)");
  checkPetsc(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
  checkPetsc(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
}

void attachConstantNullspaceIfNeeded(Mat A, const BoundaryConfig &boundary) {
  if (!hasOnlyPressureBoundaries(boundary)) {
    return;
  }
  MatNullSpace nullspace = nullptr;
  checkPetsc(MatNullSpaceCreate(PetscObjectComm(reinterpret_cast<PetscObject>(A)),
                                PETSC_TRUE, 0, nullptr, &nullspace),
             "MatNullSpaceCreate");
  checkPetsc(MatSetNullSpace(A, nullspace), "MatSetNullSpace");
  checkPetsc(MatNullSpaceDestroy(&nullspace), "MatNullSpaceDestroy");
}

void removeMean(const Grid &grid, Vec pLocal) {
  checkSingleRank(grid.scalarDM());

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *p = nullptr;
  checkPetsc(VecGetArray(pLocal, &p), "VecGetArray(pLocal)");

  PetscScalar sum = 0.0;
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      sum += readCell(dm, p, i, j);
    }
  }
  const PetscScalar mean =
      sum / static_cast<PetscScalar>(config.nx * config.ny);
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      writeCell(dm, p, i, j, readCell(dm, p, i, j) - mean);
    }
  }

  checkPetsc(VecRestoreArray(pLocal, &p), "VecRestoreArray(pLocal)");
}

} // namespace ding2007
