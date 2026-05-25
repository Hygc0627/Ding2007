#include "MomentumPredictor.hpp"

#include "MaterialProperties.hpp"
#include "MomentumConvection.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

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
    throw std::runtime_error("MPI_Comm_size failed during momentum predictor operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Momentum predictor is currently single-core only");
  }
}

bool supportedVelocityBoundary(VelocityBCType type) {
  return type == VelocityBCType::Periodic ||
         type == VelocityBCType::FreeSlipNoPenetration ||
         type == VelocityBCType::NoSlipNoPenetration ||
         type == VelocityBCType::SymmetryAxis;
}

void validateMomentumBoundary(const Grid &grid, const BoundaryConfig &boundary) {
  validateBoundaryConfig(grid, boundary);
  if (!supportedVelocityBoundary(boundary.velocityLeft) ||
      !supportedVelocityBoundary(boundary.velocityRight) ||
      !supportedVelocityBoundary(boundary.velocityBottom) ||
      !supportedVelocityBoundary(boundary.velocityTop)) {
    throw std::invalid_argument("Unsupported momentum velocity boundary");
  }
}

bool noPenetration(VelocityBCType type) {
  return type == VelocityBCType::FreeSlipNoPenetration ||
         type == VelocityBCType::NoSlipNoPenetration ||
         type == VelocityBCType::SymmetryAxis;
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

PetscInt uRow(const GridConfig &config, PetscInt face_i, PetscInt j) {
  return j * (config.nx + 1) + face_i;
}

PetscInt vRow(const GridConfig &config, PetscInt i, PetscInt face_j) {
  return (config.nx + 1) * config.ny + face_j * config.nx + i;
}

bool isWallNormalU(const BoundaryConfig &boundary, const GridConfig &config,
                   PetscInt face_i) {
  return (face_i == 0 && noPenetration(boundary.velocityLeft)) ||
         (face_i == config.nx && noPenetration(boundary.velocityRight));
}

bool isWallNormalV(const BoundaryConfig &boundary, const GridConfig &config,
                   PetscInt face_j) {
  return (face_j == 0 && noPenetration(boundary.velocityBottom)) ||
         (face_j == config.ny && noPenetration(boundary.velocityTop));
}

void zeroVelocityLayout(const Grid &grid, Vec vec) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray(velocity-layout vec)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
        writeU(dm, values, face_i, j, 0.0);
      }
    }
    for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeV(dm, values, i, face_j, 0.0);
      }
    }
  } catch (...) {
    VecRestoreArray(vec, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray(velocity-layout vec)");
}

void subtractPressureGradientFromVelocityRHS(const Grid &grid,
                                             const BoundaryConfig &boundary,
                                             Vec pressureLocal, Vec rhsLocal) {
  fillScalarGhosts(grid, boundary, pressureLocal);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *pressure = nullptr;
  PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(pressureLocal, &pressure),
             "VecGetArrayRead(pressureOldLocal)");
  try {
    checkPetsc(VecGetArray(rhsLocal, &rhs),
               "VecGetArray(momentum rhs pressure gradient)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        if (isWallNormalU(boundary, config, face_i)) {
          continue;
        }
        const PetscScalar gradp =
            (readCell(scalar_dm, pressure, face_i, j) -
             readCell(scalar_dm, pressure, face_i - 1, j)) /
            config.dx;
        writeU(velocity_dm, rhs, face_i, j,
               readU(velocity_dm, rhs, face_i, j) - gradp);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        if (isWallNormalV(boundary, config, face_j)) {
          continue;
        }
        const PetscScalar gradp =
            (readCell(scalar_dm, pressure, i, face_j) -
             readCell(scalar_dm, pressure, i, face_j - 1)) /
            config.dy;
        writeV(velocity_dm, rhs, i, face_j,
               readV(velocity_dm, rhs, i, face_j) - gradp);
      }
    }
  } catch (...) {
    if (rhs != nullptr) {
      VecRestoreArray(rhsLocal, &rhs);
    }
    VecRestoreArrayRead(pressureLocal, &pressure);
    throw;
  }
  checkPetsc(VecRestoreArray(rhsLocal, &rhs),
             "VecRestoreArray(momentum rhs pressure gradient)");
  checkPetsc(VecRestoreArrayRead(pressureLocal, &pressure),
             "VecRestoreArrayRead(pressureOldLocal)");
}

PetscScalar duDxCell(DM velocity_dm, const PetscScalar *velocity, PetscInt i,
                     PetscInt j, PetscReal dx) {
  return (readU(velocity_dm, velocity, i + 1, j) -
          readU(velocity_dm, velocity, i, j)) /
         dx;
}

PetscScalar dvDyCell(DM velocity_dm, const PetscScalar *velocity, PetscInt i,
                     PetscInt j, PetscReal dy) {
  return (readV(velocity_dm, velocity, i, j + 1) -
          readV(velocity_dm, velocity, i, j)) /
         dy;
}

PetscScalar shearCorner(DM velocity_dm, const PetscScalar *velocity,
                        PetscInt i, PetscInt j, PetscReal dx, PetscReal dy) {
  const PetscScalar du_dy =
      (readU(velocity_dm, velocity, i + 1, j + 1) -
       readU(velocity_dm, velocity, i + 1, j)) /
      dy;
  const PetscScalar dv_dx =
      (readV(velocity_dm, velocity, i + 1, j + 1) -
       readV(velocity_dm, velocity, i, j + 1)) /
      dx;
  return du_dy + dv_dx;
}

PetscInt dofCount(const GridConfig &config) {
  return (config.nx + 1) * config.ny + config.nx * (config.ny + 1);
}

Vec createSeqVelocityVec(const Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, dofCount(grid.config()), &vec),
             "VecCreateSeq(velocity)");
  return vec;
}

void localVelocityToSeq(const Grid &grid, Vec local, Vec seq) {
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *local_values = nullptr;
  PetscScalar *seq_values = nullptr;
  checkPetsc(VecGetArrayRead(local, &local_values), "VecGetArrayRead(local velocity)");
  try {
    checkPetsc(VecGetArray(seq, &seq_values), "VecGetArray(seq velocity)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        seq_values[uRow(config, face_i, j)] =
            readU(dm, local_values, face_i, j);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        seq_values[vRow(config, i, face_j)] =
            readV(dm, local_values, i, face_j);
      }
    }
  } catch (...) {
    if (seq_values != nullptr) {
      VecRestoreArray(seq, &seq_values);
    }
    VecRestoreArrayRead(local, &local_values);
    throw;
  }
  checkPetsc(VecRestoreArray(seq, &seq_values), "VecRestoreArray(seq velocity)");
  checkPetsc(VecRestoreArrayRead(local, &local_values),
             "VecRestoreArrayRead(local velocity)");
}

void seqToLocalVelocity(const Grid &grid, Vec seq, Vec local) {
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *seq_values = nullptr;
  PetscScalar *local_values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &seq_values), "VecGetArrayRead(seq velocity)");
  try {
    checkPetsc(VecSet(local, 0.0), "VecSet(local velocity)");
    checkPetsc(VecGetArray(local, &local_values), "VecGetArray(local velocity)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, local_values, face_i, j, seq_values[uRow(config, face_i, j)]);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, local_values, i, face_j, seq_values[vRow(config, i, face_j)]);
      }
    }
  } catch (...) {
    if (local_values != nullptr) {
      VecRestoreArray(local, &local_values);
    }
    VecRestoreArrayRead(seq, &seq_values);
    throw;
  }
  checkPetsc(VecRestoreArray(local, &local_values), "VecRestoreArray(local velocity)");
  checkPetsc(VecRestoreArrayRead(seq, &seq_values),
             "VecRestoreArrayRead(seq velocity)");
}

void setVelocityBasis(const Grid &grid, PetscInt column, Vec basis) {
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(basis, 0.0), "VecSet(basis)");
  checkPetsc(VecGetArray(basis, &values), "VecGetArray(basis)");
  try {
    const PetscInt n_u = (config.nx + 1) * config.ny;
    if (column < n_u) {
      const PetscInt j = column / (config.nx + 1);
      const PetscInt face_i = column - j * (config.nx + 1);
      writeU(dm, values, face_i, j, 1.0);
    } else {
      const PetscInt v_col = column - n_u;
      const PetscInt face_j = v_col / config.nx;
      const PetscInt i = v_col - face_j * config.nx;
      writeV(dm, values, i, face_j, 1.0);
    }
  } catch (...) {
    VecRestoreArray(basis, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(basis, &values), "VecRestoreArray(basis)");
}

PetscScalar readVelocityDof(const Grid &grid, Vec velocity, PetscInt row) {
  const GridConfig &config = grid.config();
  const PetscInt n_u = (config.nx + 1) * config.ny;
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(velocity, &values), "VecGetArrayRead(velocity dof)");
  PetscScalar value = 0.0;
  if (row < n_u) {
    const PetscInt j = row / (config.nx + 1);
    const PetscInt face_i = row - j * (config.nx + 1);
    value = readU(grid.velocityDM(), values, face_i, j);
  } else {
    const PetscInt v_row = row - n_u;
    const PetscInt face_j = v_row / config.nx;
    const PetscInt i = v_row - face_j * config.nx;
    value = readV(grid.velocityDM(), values, i, face_j);
  }
  checkPetsc(VecRestoreArrayRead(velocity, &values),
             "VecRestoreArrayRead(velocity dof)");
  return value;
}

PetscScalar readVelocityDofFromArray(const Grid &grid,
                                     const PetscScalar *values, PetscInt row) {
  const GridConfig &config = grid.config();
  const PetscInt n_u = (config.nx + 1) * config.ny;
  if (row < n_u) {
    const PetscInt j = row / (config.nx + 1);
    const PetscInt face_i = row - j * (config.nx + 1);
    return readU(grid.velocityDM(), values, face_i, j);
  }
  const PetscInt v_row = row - n_u;
  const PetscInt face_j = v_row / config.nx;
  const PetscInt i = v_row - face_j * config.nx;
  return readV(grid.velocityDM(), values, i, face_j);
}

PetscInt periodicIndex(PetscInt value, PetscInt period) {
  PetscInt result = value % period;
  if (result < 0) {
    result += period;
  }
  return result;
}

void addUniqueRow(std::vector<PetscInt> &rows, PetscInt row) {
  for (PetscInt existing : rows) {
    if (existing == row) {
      return;
    }
  }
  rows.push_back(row);
}

void addUCandidateRow(const GridConfig &config, const BoundaryConfig &boundary,
                      std::vector<PetscInt> &rows, PetscInt face_i,
                      PetscInt j) {
  const bool x_periodic = boundary.velocityLeft == VelocityBCType::Periodic &&
                          boundary.velocityRight == VelocityBCType::Periodic;
  const bool y_periodic = boundary.velocityBottom == VelocityBCType::Periodic &&
                          boundary.velocityTop == VelocityBCType::Periodic;

  if (y_periodic) {
    j = periodicIndex(j, config.ny);
  } else if (j < 0 || j >= config.ny) {
    return;
  }

  if (x_periodic) {
    if (face_i == 0 || face_i == config.nx ||
        periodicIndex(face_i, config.nx) == 0) {
      addUniqueRow(rows, uRow(config, 0, j));
      addUniqueRow(rows, uRow(config, config.nx, j));
      return;
    }
    face_i = periodicIndex(face_i, config.nx);
  } else if (face_i < 0 || face_i > config.nx) {
    return;
  }
  addUniqueRow(rows, uRow(config, face_i, j));
}

void addVCandidateRow(const GridConfig &config, const BoundaryConfig &boundary,
                      std::vector<PetscInt> &rows, PetscInt i,
                      PetscInt face_j) {
  const bool x_periodic = boundary.velocityLeft == VelocityBCType::Periodic &&
                          boundary.velocityRight == VelocityBCType::Periodic;
  const bool y_periodic = boundary.velocityBottom == VelocityBCType::Periodic &&
                          boundary.velocityTop == VelocityBCType::Periodic;

  if (x_periodic) {
    i = periodicIndex(i, config.nx);
  } else if (i < 0 || i >= config.nx) {
    return;
  }

  if (y_periodic) {
    if (face_j == 0 || face_j == config.ny ||
        periodicIndex(face_j, config.ny) == 0) {
      addUniqueRow(rows, vRow(config, i, 0));
      addUniqueRow(rows, vRow(config, i, config.ny));
      return;
    }
    face_j = periodicIndex(face_j, config.ny);
  } else if (face_j < 0 || face_j > config.ny) {
    return;
  }
  addUniqueRow(rows, vRow(config, i, face_j));
}

std::vector<PetscInt> candidateRowsForVelocityColumn(
    const GridConfig &config, const BoundaryConfig &boundary, PetscInt column) {
  std::vector<PetscInt> rows;
  rows.reserve(64);
  const PetscInt n_u = (config.nx + 1) * config.ny;

  if (column < n_u) {
    const PetscInt j = column / (config.nx + 1);
    const PetscInt face_i = column - j * (config.nx + 1);
    for (PetscInt dj = -2; dj <= 2; ++dj) {
      for (PetscInt di = -2; di <= 2; ++di) {
        addUCandidateRow(config, boundary, rows, face_i + di, j + dj);
        addVCandidateRow(config, boundary, rows, face_i + di, j + dj);
      }
    }
    return rows;
  }

  const PetscInt v_col = column - n_u;
  const PetscInt face_j = v_col / config.nx;
  const PetscInt i = v_col - face_j * config.nx;
  for (PetscInt dj = -2; dj <= 2; ++dj) {
    for (PetscInt di = -2; di <= 2; ++di) {
      addUCandidateRow(config, boundary, rows, i + di, face_j + dj);
      addVCandidateRow(config, boundary, rows, i + di, face_j + dj);
    }
  }
  return rows;
}

void addMassDiagonal(const Grid &grid, Vec rhoCellLocal, double dt, Mat A) {
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  computeDensityXFace(grid, rhoCellLocal, rhoX);
  computeDensityYFace(grid, rhoCellLocal, rhoY);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *rx = nullptr;
  const PetscScalar *ry = nullptr;
  checkPetsc(VecGetArrayRead(rhoX, &rx), "VecGetArrayRead(rhoX)");
  try {
    checkPetsc(VecGetArrayRead(rhoY, &ry), "VecGetArrayRead(rhoY)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscInt row = uRow(config, face_i, j);
        checkPetsc(MatSetValue(A, row, row, readU(dm, rx, face_i, j) / dt,
                               ADD_VALUES),
                   "MatSetValue(u mass)");
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscInt row = vRow(config, i, face_j);
        checkPetsc(MatSetValue(A, row, row, readV(dm, ry, i, face_j) / dt,
                               ADD_VALUES),
                   "MatSetValue(v mass)");
      }
    }
  } catch (...) {
    if (ry != nullptr) {
      VecRestoreArrayRead(rhoY, &ry);
    }
    VecRestoreArrayRead(rhoX, &rx);
    VecDestroy(&rhoY);
    VecDestroy(&rhoX);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(rhoY, &ry), "VecRestoreArrayRead(rhoY)");
  checkPetsc(VecRestoreArrayRead(rhoX, &rx), "VecRestoreArrayRead(rhoX)");
  checkPetsc(VecDestroy(&rhoY), "VecDestroy(rhoY)");
  checkPetsc(VecDestroy(&rhoX), "VecDestroy(rhoX)");
}

bool rowIsWallNormal(const GridConfig &config, const BoundaryConfig &boundary,
                     PetscInt row) {
  const PetscInt n_u = (config.nx + 1) * config.ny;
  if (row < n_u) {
    const PetscInt j = row / (config.nx + 1);
    (void)j;
    const PetscInt face_i = row % (config.nx + 1);
    return isWallNormalU(boundary, config, face_i);
  }
  const PetscInt v_row = row - n_u;
  const PetscInt face_j = v_row / config.nx;
  return isWallNormalV(boundary, config, face_j);
}

bool isFullyPeriodicMomentumBoundary(const BoundaryConfig &boundary) {
  return boundary.scalarLeft == ScalarBCType::Periodic &&
         boundary.scalarRight == ScalarBCType::Periodic &&
         boundary.scalarBottom == ScalarBCType::Periodic &&
         boundary.scalarTop == ScalarBCType::Periodic &&
         boundary.velocityLeft == VelocityBCType::Periodic &&
         boundary.velocityRight == VelocityBCType::Periodic &&
         boundary.velocityBottom == VelocityBCType::Periodic &&
         boundary.velocityTop == VelocityBCType::Periodic;
}

bool isXPeriodicYWallMomentumBoundary(const BoundaryConfig &boundary) {
  return boundary.scalarLeft == ScalarBCType::Periodic &&
         boundary.scalarRight == ScalarBCType::Periodic &&
         boundary.scalarBottom != ScalarBCType::Periodic &&
         boundary.scalarTop != ScalarBCType::Periodic &&
         boundary.velocityLeft == VelocityBCType::Periodic &&
         boundary.velocityRight == VelocityBCType::Periodic &&
         boundary.velocityBottom != VelocityBCType::Periodic &&
         boundary.velocityTop != VelocityBCType::Periodic &&
         noPenetration(boundary.velocityBottom) &&
         noPenetration(boundary.velocityTop);
}

BoundaryConfig homogeneousWallVelocityBoundary(BoundaryConfig boundary) {
  boundary.wallVelocityU = 0.0;
  boundary.wallVelocityV = 0.0;
  boundary.wallVelocityULeft = 0.0;
  boundary.wallVelocityURight = 0.0;
  boundary.wallVelocityUBottom = 0.0;
  boundary.wallVelocityUTop = 0.0;
  boundary.wallVelocityVLeft = 0.0;
  boundary.wallVelocityVRight = 0.0;
  boundary.wallVelocityVBottom = 0.0;
  boundary.wallVelocityVTop = 0.0;
  return boundary;
}

bool sameReal(double a, double b) {
  return std::abs(a - b) <=
         1.0e-14 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

bool isUniformCellField(const Grid &grid, Vec cellLocal, double &value) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(cellLocal, &values),
             "VecGetArrayRead(uniform cell field)");
  bool first = true;
  bool uniform = true;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double cell_value = PetscRealPart(readCell(dm, values, i, j));
        if (first) {
          value = cell_value;
          first = false;
        } else if (std::abs(cell_value - value) >
                   1.0e-13 * std::max(1.0, std::abs(value))) {
          uniform = false;
          break;
        }
      }
      if (!uniform) {
        break;
      }
    }
  } catch (...) {
    VecRestoreArrayRead(cellLocal, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(cellLocal, &values),
             "VecRestoreArrayRead(uniform cell field)");
  return uniform;
}

PetscInt uColumnPeriodic(const GridConfig &config, PetscInt face_i,
                         PetscInt j) {
  return uRow(config, periodicIndex(face_i, config.nx),
              periodicIndex(j, config.ny));
}

PetscInt vColumnPeriodic(const GridConfig &config, PetscInt i,
                         PetscInt face_j) {
  return vRow(config, periodicIndex(i, config.nx),
              periodicIndex(face_j, config.ny));
}

void addPeriodicViscosityValue(Mat A, PetscInt row, PetscInt col,
                               PetscScalar coefficient, PetscScalar alpha) {
  if (coefficient == 0.0) {
    return;
  }
  checkPetsc(MatSetValue(A, row, col, -alpha * coefficient, ADD_VALUES),
             "MatSetValue(periodic Stokes viscosity)");
}

void addPeriodicUViscosityValue(Mat A, const GridConfig &config, PetscInt row,
                                PetscInt face_i, PetscInt j,
                                PetscScalar coefficient,
                                PetscScalar alpha) {
  addPeriodicViscosityValue(A, row, uColumnPeriodic(config, face_i, j),
                            coefficient, alpha);
}

void addPeriodicVViscosityValue(Mat A, const GridConfig &config, PetscInt row,
                                PetscInt i, PetscInt face_j,
                                PetscScalar coefficient,
                                PetscScalar alpha) {
  addPeriodicViscosityValue(A, row, vColumnPeriodic(config, i, face_j),
                            coefficient, alpha);
}

PetscScalar tangentialHomogeneousGhostSign(VelocityBCType type) {
  switch (type) {
  case VelocityBCType::Periodic:
  case VelocityBCType::FreeSlipNoPenetration:
  case VelocityBCType::SymmetryAxis:
    return 1.0;
  case VelocityBCType::NoSlipNoPenetration:
    return -1.0;
  }
  throw std::invalid_argument("Unknown velocity boundary type");
}

void addMappedViscosityValue(Mat A, PetscInt row, PetscInt col,
                             PetscScalar coefficient, PetscScalar sign,
                             PetscScalar alpha) {
  const PetscScalar value = coefficient * sign;
  if (value == 0.0) {
    return;
  }
  checkPetsc(MatSetValue(A, row, col, -alpha * value, ADD_VALUES),
             "MatSetValue(mapped Stokes viscosity)");
}

void addXPeriodicYWallUViscosityValue(Mat A, const GridConfig &config,
                                      const BoundaryConfig &boundary,
                                      PetscInt row, PetscInt face_i,
                                      PetscInt j, PetscScalar coefficient,
                                      PetscScalar alpha) {
  PetscScalar sign = 1.0;
  if (j < 0) {
    const PetscInt layer = -1 - j;
    j = layer;
    sign = tangentialHomogeneousGhostSign(boundary.velocityBottom);
  } else if (j >= config.ny) {
    const PetscInt layer = j - config.ny;
    j = config.ny - 1 - layer;
    sign = tangentialHomogeneousGhostSign(boundary.velocityTop);
  }
  if (j < 0 || j >= config.ny) {
    return;
  }
  const PetscInt col = uRow(config, periodicIndex(face_i, config.nx), j);
  addMappedViscosityValue(A, row, col, coefficient, sign, alpha);
}

void addXPeriodicYWallVViscosityValue(Mat A, const GridConfig &config,
                                      PetscInt row, PetscInt i,
                                      PetscInt face_j,
                                      PetscScalar coefficient,
                                      PetscScalar alpha) {
  PetscScalar sign = 1.0;
  if (face_j == 0 || face_j == config.ny) {
    return;
  }
  if (face_j < 0) {
    const PetscInt layer = -1 - face_j;
    face_j = 1 + layer;
    sign = -1.0;
  } else if (face_j > config.ny) {
    const PetscInt layer = face_j - config.ny - 1;
    face_j = config.ny - 1 - layer;
    sign = -1.0;
  }
  if (face_j <= 0 || face_j >= config.ny) {
    return;
  }
  const PetscInt col = vRow(config, periodicIndex(i, config.nx), face_j);
  addMappedViscosityValue(A, row, col, coefficient, sign, alpha);
}

void assemblePeriodicStokesViscosityMatrix(const Grid &grid,
                                           const BoundaryConfig &boundary,
                                           Vec etaCellLocal,
                                           PetscScalar alpha, Mat A) {
  (void)boundary;
  const GridConfig &config = grid.config();
  const PetscScalar idx2 = 1.0 / (config.dx * config.dx);
  const PetscScalar idy2 = 1.0 / (config.dy * config.dy);
  const PetscScalar idxdy = 1.0 / (config.dx * config.dy);

  fillScalarGhosts(grid, boundary, etaCellLocal);
  Vec etaCorner = grid.createScalarLocal();
  computeViscosityCorner(grid, etaCellLocal, etaCorner);
  fillScalarGhosts(grid, boundary, etaCorner);

  DM scalar_dm = grid.scalarDM();
  const PetscScalar *eta = nullptr;
  const PetscScalar *corner = nullptr;
  checkPetsc(VecGetArrayRead(etaCellLocal, &eta),
             "VecGetArrayRead(etaCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(etaCorner, &corner),
               "VecGetArrayRead(etaCorner)");

    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscInt row = uRow(config, face_i, j);
        const PetscScalar eta_right = readCell(scalar_dm, eta, face_i, j);
        const PetscScalar eta_left = readCell(scalar_dm, eta, face_i - 1, j);
        const PetscScalar corner_top =
            readCell(scalar_dm, corner, face_i - 1, j);
        const PetscScalar corner_bottom =
            readCell(scalar_dm, corner, face_i - 1, j - 1);

        addPeriodicUViscosityValue(A, config, row, face_i + 1, j,
                                   2.0 * eta_right * idx2, alpha);
        addPeriodicUViscosityValue(A, config, row, face_i - 1, j,
                                   2.0 * eta_left * idx2, alpha);
        addPeriodicUViscosityValue(
            A, config, row, face_i, j,
            -2.0 * (eta_right + eta_left) * idx2 -
                (corner_top + corner_bottom) * idy2,
            alpha);
        addPeriodicUViscosityValue(A, config, row, face_i, j + 1,
                                   corner_top * idy2, alpha);
        addPeriodicUViscosityValue(A, config, row, face_i, j - 1,
                                   corner_bottom * idy2, alpha);
        addPeriodicVViscosityValue(A, config, row, face_i, j + 1,
                                   corner_top * idxdy, alpha);
        addPeriodicVViscosityValue(A, config, row, face_i - 1, j + 1,
                                   -corner_top * idxdy, alpha);
        addPeriodicVViscosityValue(A, config, row, face_i, j,
                                   -corner_bottom * idxdy, alpha);
        addPeriodicVViscosityValue(A, config, row, face_i - 1, j,
                                   corner_bottom * idxdy, alpha);
      }
    }

    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscInt row = vRow(config, i, face_j);
        const PetscScalar corner_right =
            readCell(scalar_dm, corner, i, face_j - 1);
        const PetscScalar corner_left =
            readCell(scalar_dm, corner, i - 1, face_j - 1);
        const PetscScalar eta_top = readCell(scalar_dm, eta, i, face_j);
        const PetscScalar eta_bottom = readCell(scalar_dm, eta, i, face_j - 1);

        addPeriodicUViscosityValue(A, config, row, i + 1, face_j,
                                   corner_right * idxdy, alpha);
        addPeriodicUViscosityValue(A, config, row, i + 1, face_j - 1,
                                   -corner_right * idxdy, alpha);
        addPeriodicUViscosityValue(A, config, row, i, face_j,
                                   -corner_left * idxdy, alpha);
        addPeriodicUViscosityValue(A, config, row, i, face_j - 1,
                                   corner_left * idxdy, alpha);
        addPeriodicVViscosityValue(A, config, row, i + 1, face_j,
                                   corner_right * idx2, alpha);
        addPeriodicVViscosityValue(A, config, row, i - 1, face_j,
                                   corner_left * idx2, alpha);
        addPeriodicVViscosityValue(
            A, config, row, i, face_j,
            -(corner_right + corner_left) * idx2 -
                2.0 * (eta_top + eta_bottom) * idy2,
            alpha);
        addPeriodicVViscosityValue(A, config, row, i, face_j + 1,
                                   2.0 * eta_top * idy2, alpha);
        addPeriodicVViscosityValue(A, config, row, i, face_j - 1,
                                   2.0 * eta_bottom * idy2, alpha);
      }
    }
  } catch (...) {
    if (corner != nullptr) {
      VecRestoreArrayRead(etaCorner, &corner);
    }
    VecRestoreArrayRead(etaCellLocal, &eta);
    VecDestroy(&etaCorner);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(etaCorner, &corner),
             "VecRestoreArrayRead(etaCorner)");
  checkPetsc(VecRestoreArrayRead(etaCellLocal, &eta),
             "VecRestoreArrayRead(etaCellLocal)");
  checkPetsc(VecDestroy(&etaCorner), "VecDestroy(etaCorner)");
}

void assembleXPeriodicYWallStokesViscosityMatrix(const Grid &grid,
                                                 const BoundaryConfig &boundary,
                                                 Vec etaCellLocal,
                                                 PetscScalar alpha, Mat A) {
  const GridConfig &config = grid.config();
  const PetscScalar idx2 = 1.0 / (config.dx * config.dx);
  const PetscScalar idy2 = 1.0 / (config.dy * config.dy);
  const PetscScalar idxdy = 1.0 / (config.dx * config.dy);

  fillScalarGhosts(grid, boundary, etaCellLocal);
  Vec etaCorner = grid.createScalarLocal();
  computeViscosityCorner(grid, etaCellLocal, etaCorner);
  fillScalarGhosts(grid, boundary, etaCorner);

  DM scalar_dm = grid.scalarDM();
  const PetscScalar *eta = nullptr;
  const PetscScalar *corner = nullptr;
  checkPetsc(VecGetArrayRead(etaCellLocal, &eta),
             "VecGetArrayRead(etaCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(etaCorner, &corner),
               "VecGetArrayRead(etaCorner)");

    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscInt row = uRow(config, face_i, j);
        const PetscScalar eta_right = readCell(scalar_dm, eta, face_i, j);
        const PetscScalar eta_left = readCell(scalar_dm, eta, face_i - 1, j);
        const PetscScalar corner_top =
            readCell(scalar_dm, corner, face_i - 1, j);
        const PetscScalar corner_bottom =
            readCell(scalar_dm, corner, face_i - 1, j - 1);

        addXPeriodicYWallUViscosityValue(
            A, config, boundary, row, face_i + 1, j,
            2.0 * eta_right * idx2, alpha);
        addXPeriodicYWallUViscosityValue(
            A, config, boundary, row, face_i - 1, j,
            2.0 * eta_left * idx2, alpha);
        addXPeriodicYWallUViscosityValue(
            A, config, boundary, row, face_i, j,
            -2.0 * (eta_right + eta_left) * idx2 -
                (corner_top + corner_bottom) * idy2,
            alpha);
        addXPeriodicYWallUViscosityValue(
            A, config, boundary, row, face_i, j + 1, corner_top * idy2,
            alpha);
        addXPeriodicYWallUViscosityValue(
            A, config, boundary, row, face_i, j - 1, corner_bottom * idy2,
            alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, face_i, j + 1,
                                         corner_top * idxdy, alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, face_i - 1, j + 1,
                                         -corner_top * idxdy, alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, face_i, j,
                                         -corner_bottom * idxdy, alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, face_i - 1, j,
                                         corner_bottom * idxdy, alpha);
      }
    }

    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        if (isWallNormalV(boundary, config, face_j)) {
          continue;
        }
        const PetscInt row = vRow(config, i, face_j);
        const PetscScalar corner_right =
            readCell(scalar_dm, corner, i, face_j - 1);
        const PetscScalar corner_left =
            readCell(scalar_dm, corner, i - 1, face_j - 1);
        const PetscScalar eta_top = readCell(scalar_dm, eta, i, face_j);
        const PetscScalar eta_bottom = readCell(scalar_dm, eta, i, face_j - 1);

        addXPeriodicYWallUViscosityValue(A, config, boundary, row, i + 1,
                                         face_j, corner_right * idxdy, alpha);
        addXPeriodicYWallUViscosityValue(A, config, boundary, row, i + 1,
                                         face_j - 1,
                                         -corner_right * idxdy, alpha);
        addXPeriodicYWallUViscosityValue(A, config, boundary, row, i, face_j,
                                         -corner_left * idxdy, alpha);
        addXPeriodicYWallUViscosityValue(A, config, boundary, row, i,
                                         face_j - 1, corner_left * idxdy,
                                         alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, i + 1, face_j,
                                         corner_right * idx2, alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, i - 1, face_j,
                                         corner_left * idx2, alpha);
        addXPeriodicYWallVViscosityValue(
            A, config, row, i, face_j,
            -(corner_right + corner_left) * idx2 -
                2.0 * (eta_top + eta_bottom) * idy2,
            alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, i, face_j + 1,
                                         2.0 * eta_top * idy2, alpha);
        addXPeriodicYWallVViscosityValue(A, config, row, i, face_j - 1,
                                         2.0 * eta_bottom * idy2, alpha);
      }
    }
  } catch (...) {
    if (corner != nullptr) {
      VecRestoreArrayRead(etaCorner, &corner);
    }
    VecRestoreArrayRead(etaCellLocal, &eta);
    VecDestroy(&etaCorner);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(etaCorner, &corner),
             "VecRestoreArrayRead(etaCorner)");
  checkPetsc(VecRestoreArrayRead(etaCellLocal, &eta),
             "VecRestoreArrayRead(etaCellLocal)");
  checkPetsc(VecDestroy(&etaCorner), "VecDestroy(etaCorner)");
}

struct MomentumViscosityMatrixCache {
  PetscInt nx = -1;
  PetscInt ny = -1;
  PetscReal dx = -1.0;
  PetscReal dy = -1.0;
  double Re = 0.0;
  double eta = 0.0;
  ScalarBCType scalarLeft = ScalarBCType::Periodic;
  ScalarBCType scalarRight = ScalarBCType::Periodic;
  ScalarBCType scalarBottom = ScalarBCType::Periodic;
  ScalarBCType scalarTop = ScalarBCType::Periodic;
  VelocityBCType velocityLeft = VelocityBCType::Periodic;
  VelocityBCType velocityRight = VelocityBCType::Periodic;
  VelocityBCType velocityBottom = VelocityBCType::Periodic;
  VelocityBCType velocityTop = VelocityBCType::Periodic;
  Mat A_visc = nullptr;
};

MomentumViscosityMatrixCache &momentumViscosityMatrixCache() {
  static MomentumViscosityMatrixCache cache;
  return cache;
}

void clearMomentumViscosityMatrixCache(MomentumViscosityMatrixCache &cache) {
  if (cache.A_visc != nullptr) {
    checkPetsc(MatDestroy(&cache.A_visc),
               "MatDestroy(momentum viscosity cache)");
  }
  cache = MomentumViscosityMatrixCache{};
}

bool cacheMatches(const MomentumViscosityMatrixCache &cache, const Grid &grid,
                  const BoundaryConfig &boundary, double Re,
                  double uniformEta) {
  const GridConfig &config = grid.config();
  return cache.A_visc != nullptr && cache.nx == config.nx &&
         cache.ny == config.ny && sameReal(cache.dx, config.dx) &&
         sameReal(cache.dy, config.dy) && sameReal(cache.Re, Re) &&
         sameReal(cache.eta, uniformEta) &&
         cache.scalarLeft == boundary.scalarLeft &&
         cache.scalarRight == boundary.scalarRight &&
         cache.scalarBottom == boundary.scalarBottom &&
         cache.scalarTop == boundary.scalarTop &&
         cache.velocityLeft == boundary.velocityLeft &&
         cache.velocityRight == boundary.velocityRight &&
         cache.velocityBottom == boundary.velocityBottom &&
         cache.velocityTop == boundary.velocityTop;
}

Mat ensureUniformViscosityMatrixCache(const Grid &grid,
                                      const BoundaryConfig &boundary,
                                      Vec etaCellLocal, double Re,
                                      double uniformEta) {
  MomentumViscosityMatrixCache &cache = momentumViscosityMatrixCache();
  if (cacheMatches(cache, grid, boundary, Re, uniformEta)) {
    return cache.A_visc;
  }

  clearMomentumViscosityMatrixCache(cache);
  const GridConfig &config = grid.config();
  const PetscInt n = dofCount(config);
  const PetscScalar alpha = 1.0 / (2.0 * Re);
  cache.nx = config.nx;
  cache.ny = config.ny;
  cache.dx = config.dx;
  cache.dy = config.dy;
  cache.Re = Re;
  cache.eta = uniformEta;
  cache.scalarLeft = boundary.scalarLeft;
  cache.scalarRight = boundary.scalarRight;
  cache.scalarBottom = boundary.scalarBottom;
  cache.scalarTop = boundary.scalarTop;
  cache.velocityLeft = boundary.velocityLeft;
  cache.velocityRight = boundary.velocityRight;
  cache.velocityBottom = boundary.velocityBottom;
  cache.velocityTop = boundary.velocityTop;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 25, nullptr,
                             &cache.A_visc),
             "MatCreateSeqAIJ(momentum viscosity cache)");
  checkPetsc(MatSetOption(cache.A_visc, MAT_NEW_NONZERO_ALLOCATION_ERR,
                          PETSC_FALSE),
             "MatSetOption(momentum viscosity cache)");

  if (isFullyPeriodicMomentumBoundary(boundary)) {
    assemblePeriodicStokesViscosityMatrix(grid, boundary, etaCellLocal, alpha,
                                          cache.A_visc);
  } else if (isXPeriodicYWallMomentumBoundary(boundary)) {
    assembleXPeriodicYWallStokesViscosityMatrix(grid, boundary, etaCellLocal,
                                                alpha, cache.A_visc);
  } else {
    throw std::invalid_argument(
        "uniform viscosity cache supports only periodic or x-periodic y-wall "
        "momentum boundaries");
  }

  checkPetsc(MatAssemblyBegin(cache.A_visc, MAT_FINAL_ASSEMBLY),
             "MatAssemblyBegin(momentum viscosity cache)");
  checkPetsc(MatAssemblyEnd(cache.A_visc, MAT_FINAL_ASSEMBLY),
             "MatAssemblyEnd(momentum viscosity cache)");
  return cache.A_visc;
}

struct MomentumSolverCache {
  PetscInt n = -1;
  Mat A = nullptr;
  KSP ksp = nullptr;
  Vec rhs = nullptr;
  Vec solution = nullptr;
};

MomentumSolverCache &momentumSolverCache() {
  static MomentumSolverCache cache;
  return cache;
}

void clearMomentumSolverCache(MomentumSolverCache &cache) {
  if (cache.ksp != nullptr) {
    checkPetsc(KSPDestroy(&cache.ksp), "KSPDestroy(momentum cache)");
  }
  if (cache.A != nullptr) {
    checkPetsc(MatDestroy(&cache.A), "MatDestroy(momentum cache)");
  }
  if (cache.rhs != nullptr) {
    checkPetsc(VecDestroy(&cache.rhs), "VecDestroy(momentum rhs cache)");
  }
  if (cache.solution != nullptr) {
    checkPetsc(VecDestroy(&cache.solution),
               "VecDestroy(momentum solution cache)");
  }
  cache.n = -1;
}

MomentumSolverCache &ensureMomentumSolverCache(const Grid &grid) {
  MomentumSolverCache &cache = momentumSolverCache();
  const PetscInt n = dofCount(grid.config());
  if (cache.n == n && cache.A != nullptr && cache.ksp != nullptr &&
      cache.rhs != nullptr && cache.solution != nullptr) {
    return cache;
  }

  clearMomentumSolverCache(cache);
  cache.n = n;
  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 25, nullptr, &cache.A),
             "MatCreateSeqAIJ(momentum cache)");
  checkPetsc(MatSetOption(cache.A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE),
             "MatSetOption(momentum cache new nonzero allocation)");
  checkPetsc(MatAssemblyBegin(cache.A, MAT_FINAL_ASSEMBLY),
             "MatAssemblyBegin(momentum cache empty)");
  checkPetsc(MatAssemblyEnd(cache.A, MAT_FINAL_ASSEMBLY),
             "MatAssemblyEnd(momentum cache empty)");
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, n, &cache.rhs),
             "VecCreateSeq(momentum rhs cache)");
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, n, &cache.solution),
             "VecCreateSeq(momentum solution cache)");
  checkPetsc(KSPCreate(PETSC_COMM_SELF, &cache.ksp),
             "KSPCreate(momentum cache)");
  checkPetsc(KSPSetOptionsPrefix(cache.ksp, "mom_"),
             "KSPSetOptionsPrefix(momentum cache)");
  checkPetsc(KSPSetType(cache.ksp, KSPGMRES),
             "KSPSetType(KSPGMRES momentum cache)");
  PC pc = nullptr;
  checkPetsc(KSPGetPC(cache.ksp, &pc), "KSPGetPC(momentum cache)");
  checkPetsc(PCSetType(pc, PCGAMG), "PCSetType(PCGAMG momentum cache)");
  checkPetsc(KSPSetTolerances(cache.ksp, 0.0, 1.0e-10,
                              PETSC_DEFAULT, PETSC_DEFAULT),
             "KSPSetTolerances(momentum cache)");
  checkPetsc(KSPSetFromOptions(cache.ksp), "KSPSetFromOptions(momentum cache)");
  return cache;
}

MomentumSolveInfo solveLinearMomentumSystem(const Grid &grid, Mat A,
                                            Vec rhsLocal, Vec solutionLocal) {
  MomentumSolverCache &cache = ensureMomentumSolverCache(grid);
  localVelocityToSeq(grid, rhsLocal, cache.rhs);

  checkPetsc(KSPSetOperators(cache.ksp, A, A), "KSPSetOperators");
  checkPetsc(KSPSolve(cache.ksp, cache.rhs, cache.solution), "KSPSolve");

  MomentumSolveInfo info;
  checkPetsc(KSPGetConvergedReason(cache.ksp, &info.reason),
             "KSPGetConvergedReason");
  checkPetsc(KSPGetIterationNumber(cache.ksp, &info.iterations),
             "KSPGetIterationNumber");
  checkPetsc(KSPGetResidualNorm(cache.ksp, &info.residualNorm),
             "KSPGetResidualNorm");
  if (info.reason < 0) {
    const KSPConvergedReason reason = info.reason;
    const PetscInt iterations = info.iterations;
    const PetscReal residual = info.residualNorm;
    throw std::runtime_error("Momentum predictor KSP solve failed, reason=" +
                             std::to_string(static_cast<int>(reason)) +
                             ", iterations=" + std::to_string(iterations) +
                             ", residual=" + std::to_string(residual));
  }

  seqToLocalVelocity(grid, cache.solution, solutionLocal);
  return info;
}

} // namespace

PetscInt stokesVelocityDofCount(const Grid &grid) {
  return dofCount(grid.config());
}

void applyFullVariableViscosityOperator(const Grid &grid,
                                        const BoundaryConfig &boundary,
                                        Vec etaCellLocal,
                                        Vec velocityLocal,
                                        Vec LvelocityLocal) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);

  applyVelocityBoundary(grid, boundary, velocityLocal);
  fillScalarGhosts(grid, boundary, etaCellLocal);
  Vec etaCorner = grid.createScalarLocal();
  computeViscosityCorner(grid, etaCellLocal, etaCorner);
  fillScalarGhosts(grid, boundary, etaCorner);
  zeroVelocityLayout(grid, LvelocityLocal);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *eta = nullptr;
  const PetscScalar *corner = nullptr;
  const PetscScalar *velocity = nullptr;
  PetscScalar *L = nullptr;
  checkPetsc(VecGetArrayRead(etaCellLocal, &eta), "VecGetArrayRead(etaCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(etaCorner, &corner), "VecGetArrayRead(etaCorner)");
    checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
               "VecGetArrayRead(velocityLocal)");
    checkPetsc(VecGetArray(LvelocityLocal, &L), "VecGetArray(LvelocityLocal)");

    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        if (isWallNormalU(boundary, config, face_i)) {
          writeU(velocity_dm, L, face_i, j, 0.0);
          continue;
        }
        const PetscScalar normal_right =
            2.0 * readCell(scalar_dm, eta, face_i, j) *
            duDxCell(velocity_dm, velocity, face_i, j, config.dx);
        const PetscScalar normal_left =
            2.0 * readCell(scalar_dm, eta, face_i - 1, j) *
            duDxCell(velocity_dm, velocity, face_i - 1, j, config.dx);
        const PetscScalar shear_top =
            readCell(scalar_dm, corner, face_i - 1, j) *
            shearCorner(velocity_dm, velocity, face_i - 1, j, config.dx,
                        config.dy);
        const PetscScalar shear_bottom =
            readCell(scalar_dm, corner, face_i - 1, j - 1) *
            shearCorner(velocity_dm, velocity, face_i - 1, j - 1, config.dx,
                        config.dy);
        writeU(velocity_dm, L, face_i, j,
               (normal_right - normal_left) / config.dx +
                   (shear_top - shear_bottom) / config.dy);
      }
    }

    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        if (isWallNormalV(boundary, config, face_j)) {
          writeV(velocity_dm, L, i, face_j, 0.0);
          continue;
        }
        const PetscScalar shear_right =
            readCell(scalar_dm, corner, i, face_j - 1) *
            shearCorner(velocity_dm, velocity, i, face_j - 1, config.dx,
                        config.dy);
        const PetscScalar shear_left =
            readCell(scalar_dm, corner, i - 1, face_j - 1) *
            shearCorner(velocity_dm, velocity, i - 1, face_j - 1, config.dx,
                        config.dy);
        const PetscScalar normal_top =
            2.0 * readCell(scalar_dm, eta, i, face_j) *
            dvDyCell(velocity_dm, velocity, i, face_j, config.dy);
        const PetscScalar normal_bottom =
            2.0 * readCell(scalar_dm, eta, i, face_j - 1) *
            dvDyCell(velocity_dm, velocity, i, face_j - 1, config.dy);
        writeV(velocity_dm, L, i, face_j,
               (shear_right - shear_left) / config.dx +
                   (normal_top - normal_bottom) / config.dy);
      }
    }
  } catch (...) {
    if (L != nullptr) {
      VecRestoreArray(LvelocityLocal, &L);
    }
    if (velocity != nullptr) {
      VecRestoreArrayRead(velocityLocal, &velocity);
    }
    if (corner != nullptr) {
      VecRestoreArrayRead(etaCorner, &corner);
    }
    VecRestoreArrayRead(etaCellLocal, &eta);
    VecDestroy(&etaCorner);
    throw;
  }

  checkPetsc(VecRestoreArray(LvelocityLocal, &L), "VecRestoreArray(LvelocityLocal)");
  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
  checkPetsc(VecRestoreArrayRead(etaCorner, &corner),
             "VecRestoreArrayRead(etaCorner)");
  checkPetsc(VecRestoreArrayRead(etaCellLocal, &eta),
             "VecRestoreArrayRead(etaCellLocal)");
  checkPetsc(VecDestroy(&etaCorner), "VecDestroy(etaCorner)");
}

void assembleStokesPredictorMatrix(const Grid &grid,
                                   const BoundaryConfig &boundary,
                                   Vec rhoCellLocal, Vec etaCellLocal,
                                   double dt, double Re, Mat A) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);
  if (dt <= 0.0 || Re == 0.0) {
    throw std::invalid_argument("Stokes predictor requires dt > 0 and nonzero Re");
  }

  const GridConfig &config = grid.config();
  const PetscInt n = dofCount(config);
  const PetscScalar alpha = 1.0 / (2.0 * Re);
  double uniform_eta = 0.0;
  const bool can_use_uniform_eta_cache =
      (isFullyPeriodicMomentumBoundary(boundary) ||
       isXPeriodicYWallMomentumBoundary(boundary)) &&
      isUniformCellField(grid, etaCellLocal, uniform_eta);
  if (can_use_uniform_eta_cache) {
    Mat A_visc = ensureUniformViscosityMatrixCache(
        grid, boundary, etaCellLocal, Re, uniform_eta);
    checkPetsc(MatCopy(A_visc, A, DIFFERENT_NONZERO_PATTERN),
               "MatCopy(momentum cached viscosity)");
    checkPetsc(MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE),
               "MatSetOption(momentum cached matrix allocation)");
    addMassDiagonal(grid, rhoCellLocal, dt, A);
    checkPetsc(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY),
               "MatAssemblyBegin(Stokes cached)");
    checkPetsc(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY),
               "MatAssemblyEnd(Stokes cached)");
    for (PetscInt row = 0; row < n; ++row) {
      if (!rowIsWallNormal(config, boundary, row)) {
        continue;
      }
      checkPetsc(MatZeroRows(A, 1, &row, 1.0, nullptr, nullptr),
                 "MatZeroRows(wall normal cached)");
    }
    return;
  }

  checkPetsc(MatZeroEntries(A), "MatZeroEntries(Stokes matrix)");
  addMassDiagonal(grid, rhoCellLocal, dt, A);
  if (isFullyPeriodicMomentumBoundary(boundary)) {
    assemblePeriodicStokesViscosityMatrix(grid, boundary, etaCellLocal, alpha,
                                          A);
  } else if (isXPeriodicYWallMomentumBoundary(boundary)) {
    assembleXPeriodicYWallStokesViscosityMatrix(grid, boundary, etaCellLocal,
                                                alpha, A);
  } else {
    const BoundaryConfig homogeneous_boundary =
        homogeneousWallVelocityBoundary(boundary);
    Vec basis = grid.createVelocityLocal();
    Vec Lbasis = grid.createVelocityLocal();
    for (PetscInt col = 0; col < n; ++col) {
      setVelocityBasis(grid, col, basis);
      applyFullVariableViscosityOperator(grid, homogeneous_boundary,
                                         etaCellLocal, basis, Lbasis);
      const std::vector<PetscInt> candidate_rows =
          candidateRowsForVelocityColumn(config, boundary, col);
      const PetscScalar *Lvalues = nullptr;
      checkPetsc(VecGetArrayRead(Lbasis, &Lvalues), "VecGetArrayRead(Lbasis)");
      try {
        for (PetscInt row : candidate_rows) {
          const PetscScalar value =
              -alpha * readVelocityDofFromArray(grid, Lvalues, row);
          if (value != 0.0) {
            checkPetsc(MatSetValue(A, row, col, value, ADD_VALUES),
                       "MatSetValue(Stokes viscosity)");
          }
        }
      } catch (...) {
        VecRestoreArrayRead(Lbasis, &Lvalues);
        VecDestroy(&Lbasis);
        VecDestroy(&basis);
        throw;
      }
      checkPetsc(VecRestoreArrayRead(Lbasis, &Lvalues),
                 "VecRestoreArrayRead(Lbasis)");
    }
    checkPetsc(VecDestroy(&Lbasis), "VecDestroy(Lbasis)");
    checkPetsc(VecDestroy(&basis), "VecDestroy(basis)");
  }

  checkPetsc(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin(Stokes)");
  checkPetsc(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd(Stokes)");

  for (PetscInt row = 0; row < n; ++row) {
    if (!rowIsWallNormal(config, boundary, row)) {
      continue;
    }
    checkPetsc(MatZeroRows(A, 1, &row, 1.0, nullptr, nullptr),
               "MatZeroRows(wall normal)");
  }

}

void assembleStokesPredictorRHS(const Grid &grid,
                                const BoundaryConfig &boundary,
                                Vec rhoCellLocal, Vec etaCellLocal,
                                Vec unLocal, Vec forceMidLocal,
                                Vec bodyForceLocal, double dt, double Re,
                                Vec rhsLocal, Vec pressureOldLocal) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);
  if (dt <= 0.0 || Re == 0.0) {
    throw std::invalid_argument("Stokes predictor requires dt > 0 and nonzero Re");
  }

  applyVelocityBoundary(grid, boundary, unLocal);
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  Vec Lun = grid.createVelocityLocal();
  Vec Lboundary = grid.createVelocityLocal();
  Vec zeroVelocity = grid.createVelocityLocal();
  computeDensityXFace(grid, rhoCellLocal, rhoX);
  computeDensityYFace(grid, rhoCellLocal, rhoY);
  applyFullVariableViscosityOperator(grid, boundary, etaCellLocal, unLocal, Lun);
  zeroVelocityLayout(grid, zeroVelocity);
  applyFullVariableViscosityOperator(grid, boundary, etaCellLocal, zeroVelocity,
                                     Lboundary);
  zeroVelocityLayout(grid, rhsLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar alpha = 1.0 / (2.0 * Re);
  const PetscScalar *rx = nullptr;
  const PetscScalar *ry = nullptr;
  const PetscScalar *un = nullptr;
  const PetscScalar *Lu = nullptr;
  const PetscScalar *Lb = nullptr;
  const PetscScalar *force = nullptr;
  const PetscScalar *body = nullptr;
  PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(rhoX, &rx), "VecGetArrayRead(rhoX)");
  try {
    checkPetsc(VecGetArrayRead(rhoY, &ry), "VecGetArrayRead(rhoY)");
    checkPetsc(VecGetArrayRead(unLocal, &un), "VecGetArrayRead(unLocal)");
    checkPetsc(VecGetArrayRead(Lun, &Lu), "VecGetArrayRead(Lun)");
    checkPetsc(VecGetArrayRead(Lboundary, &Lb),
               "VecGetArrayRead(Lboundary)");
    checkPetsc(VecGetArrayRead(forceMidLocal, &force),
               "VecGetArrayRead(forceMidLocal)");
    checkPetsc(VecGetArrayRead(bodyForceLocal, &body),
               "VecGetArrayRead(bodyForceLocal)");
    checkPetsc(VecGetArray(rhsLocal, &rhs), "VecGetArray(rhsLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        PetscScalar value = 0.0;
        if (!isWallNormalU(boundary, config, face_i)) {
          value = readU(dm, rx, face_i, j) / dt * readU(dm, un, face_i, j) +
                  alpha * readU(dm, Lu, face_i, j) +
                  alpha * readU(dm, Lb, face_i, j) +
                  readU(dm, force, face_i, j) + readU(dm, body, face_i, j);
        }
        writeU(dm, rhs, face_i, j, value);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        PetscScalar value = 0.0;
        if (!isWallNormalV(boundary, config, face_j)) {
          value = readV(dm, ry, i, face_j) / dt * readV(dm, un, i, face_j) +
                  alpha * readV(dm, Lu, i, face_j) +
                  alpha * readV(dm, Lb, i, face_j) +
                  readV(dm, force, i, face_j) + readV(dm, body, i, face_j);
        }
        writeV(dm, rhs, i, face_j, value);
      }
    }
  } catch (...) {
    if (rhs != nullptr) {
      VecRestoreArray(rhsLocal, &rhs);
    }
    if (body != nullptr) {
      VecRestoreArrayRead(bodyForceLocal, &body);
    }
    if (force != nullptr) {
      VecRestoreArrayRead(forceMidLocal, &force);
    }
    if (Lb != nullptr) {
      VecRestoreArrayRead(Lboundary, &Lb);
    }
    if (Lu != nullptr) {
      VecRestoreArrayRead(Lun, &Lu);
    }
    if (un != nullptr) {
      VecRestoreArrayRead(unLocal, &un);
    }
    if (ry != nullptr) {
      VecRestoreArrayRead(rhoY, &ry);
    }
    VecRestoreArrayRead(rhoX, &rx);
    VecDestroy(&zeroVelocity);
    VecDestroy(&Lboundary);
    VecDestroy(&Lun);
    VecDestroy(&rhoY);
    VecDestroy(&rhoX);
    throw;
  }

  checkPetsc(VecRestoreArray(rhsLocal, &rhs), "VecRestoreArray(rhsLocal)");
  checkPetsc(VecRestoreArrayRead(bodyForceLocal, &body),
             "VecRestoreArrayRead(bodyForceLocal)");
  checkPetsc(VecRestoreArrayRead(forceMidLocal, &force),
             "VecRestoreArrayRead(forceMidLocal)");
  checkPetsc(VecRestoreArrayRead(Lboundary, &Lb),
             "VecRestoreArrayRead(Lboundary)");
  checkPetsc(VecRestoreArrayRead(Lun, &Lu), "VecRestoreArrayRead(Lun)");
  checkPetsc(VecRestoreArrayRead(unLocal, &un), "VecRestoreArrayRead(unLocal)");
  checkPetsc(VecRestoreArrayRead(rhoY, &ry), "VecRestoreArrayRead(rhoY)");
  checkPetsc(VecRestoreArrayRead(rhoX, &rx), "VecRestoreArrayRead(rhoX)");
  checkPetsc(VecDestroy(&zeroVelocity), "VecDestroy(zeroVelocity)");
  checkPetsc(VecDestroy(&Lboundary), "VecDestroy(Lboundary)");
  checkPetsc(VecDestroy(&Lun), "VecDestroy(Lun)");
  checkPetsc(VecDestroy(&rhoY), "VecDestroy(rhoY)");
  checkPetsc(VecDestroy(&rhoX), "VecDestroy(rhoX)");
  if (pressureOldLocal != nullptr) {
    subtractPressureGradientFromVelocityRHS(grid, boundary, pressureOldLocal,
                                           rhsLocal);
  }
}

MomentumSolveInfo solveStokesPredictor(const Grid &grid,
                                       const BoundaryConfig &boundary,
                                       Vec rhoCellLocal, Vec etaCellLocal,
                                       Vec unLocal, Vec forceMidLocal,
                                       Vec bodyForceLocal, double dt,
                                       double Re, Vec uStarLocal,
                                       Vec pressureOldLocal) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);

  MomentumSolverCache &cache = ensureMomentumSolverCache(grid);
  Mat A = cache.A;
  Vec rhs = grid.createVelocityLocal();

  applyVelocityBoundary(grid, boundary, unLocal);
  assembleStokesPredictorMatrix(grid, boundary, rhoCellLocal, etaCellLocal, dt,
                                Re, A);
  assembleStokesPredictorRHS(grid, boundary, rhoCellLocal, etaCellLocal, unLocal,
                             forceMidLocal, bodyForceLocal, dt, Re, rhs,
                             pressureOldLocal);
  MomentumSolveInfo info = solveLinearMomentumSystem(grid, A, rhs, uStarLocal);
  applyVelocityBoundary(grid, boundary, uStarLocal);

  checkPetsc(VecDestroy(&rhs), "VecDestroy(momentum rhs)");
  return info;
}

void assembleFullMomentumPredictorRHS(const Grid &grid,
                                      const BoundaryConfig &boundary,
                                      Vec rhoCellLocal, Vec etaCellLocal,
                                      Vec unLocal, Vec unm1Local,
                                      Vec forceMidLocal, Vec bodyForceLocal,
                                      double dt, double Re, Vec rhsLocal,
                                      Vec pressureOldLocal,
                                      MomentumConvectionScheme
                                          momentumConvectionScheme) {
  assembleFullMomentumPredictorRHSWithConvectionDensity(
      grid, boundary, rhoCellLocal, etaCellLocal, rhoCellLocal, unLocal,
      rhoCellLocal, unm1Local, forceMidLocal, bodyForceLocal, dt, Re, rhsLocal,
      pressureOldLocal, momentumConvectionScheme);
}

void assembleFullMomentumPredictorRHSWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec rhsLocal, Vec pressureOldLocal,
    MomentumConvectionScheme momentumConvectionScheme) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);
  if (dt <= 0.0 || Re == 0.0) {
    throw std::invalid_argument(
        "Full momentum predictor requires dt > 0 and nonzero Re");
  }

  applyVelocityBoundary(grid, boundary, unLocal);
  applyVelocityBoundary(grid, boundary, unm1Local);
  assembleStokesPredictorRHS(grid, boundary, rhoCellLocal, etaCellLocal,
                             unLocal, forceMidLocal, bodyForceLocal, dt, Re,
                             rhsLocal, pressureOldLocal);

  Vec Hab2 = grid.createVelocityLocal();
  computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rhoNCellLocal, unLocal, rhoNm1CellLocal, unm1Local, Hab2,
      momentumConvectionScheme);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *hab2 = nullptr;
  PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(Hab2, &hab2), "VecGetArrayRead(Hab2)");
  try {
    checkPetsc(VecGetArray(rhsLocal, &rhs), "VecGetArray(rhsLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, rhs, face_i, j,
               readU(dm, rhs, face_i, j) -
                   readU(dm, hab2, face_i, j));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, rhs, i, face_j,
               readV(dm, rhs, i, face_j) -
                   readV(dm, hab2, i, face_j));
      }
    }
  } catch (...) {
    if (rhs != nullptr) {
      VecRestoreArray(rhsLocal, &rhs);
    }
    VecRestoreArrayRead(Hab2, &hab2);
    VecDestroy(&Hab2);
    throw;
  }
  checkPetsc(VecRestoreArray(rhsLocal, &rhs), "VecRestoreArray(rhsLocal)");
  checkPetsc(VecRestoreArrayRead(Hab2, &hab2), "VecRestoreArrayRead(Hab2)");
  checkPetsc(VecDestroy(&Hab2), "VecDestroy(Hab2)");
}

MomentumSolveInfo solveFullMomentumPredictor(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec unm1Local, Vec forceMidLocal,
    Vec bodyForceLocal, double dt, double Re, Vec uStarLocal,
    Vec pressureOldLocal,
    MomentumConvectionScheme momentumConvectionScheme) {
  return solveFullMomentumPredictorWithConvectionDensity(
      grid, boundary, rhoCellLocal, etaCellLocal, rhoCellLocal, unLocal,
      rhoCellLocal, unm1Local, forceMidLocal, bodyForceLocal, dt, Re,
      uStarLocal, pressureOldLocal, momentumConvectionScheme);
}

MomentumSolveInfo solveFullMomentumPredictorWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec uStarLocal, Vec pressureOldLocal,
    MomentumConvectionScheme momentumConvectionScheme) {
  checkSingleRank(grid.velocityDM());
  validateMomentumBoundary(grid, boundary);

  MomentumSolverCache &cache = ensureMomentumSolverCache(grid);
  Mat A = cache.A;
  Vec rhs = grid.createVelocityLocal();

  applyVelocityBoundary(grid, boundary, unLocal);
  applyVelocityBoundary(grid, boundary, unm1Local);
  assembleStokesPredictorMatrix(grid, boundary, rhoCellLocal, etaCellLocal, dt,
                                Re, A);
  assembleFullMomentumPredictorRHSWithConvectionDensity(
      grid, boundary, rhoCellLocal, etaCellLocal, rhoNCellLocal, unLocal,
      rhoNm1CellLocal, unm1Local, forceMidLocal, bodyForceLocal, dt, Re, rhs,
      pressureOldLocal, momentumConvectionScheme);
  MomentumSolveInfo info = solveLinearMomentumSystem(grid, A, rhs, uStarLocal);
  applyVelocityBoundary(grid, boundary, uStarLocal);

  checkPetsc(VecDestroy(&rhs), "VecDestroy(full momentum rhs)");
  return info;
}

} // namespace ding2007
