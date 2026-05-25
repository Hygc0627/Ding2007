#include "MaterialProperties.hpp"

#include "Boundary.hpp"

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
    throw std::runtime_error("MPI_Comm_size failed during material-property operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Material-property utilities are currently single-core only");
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

void writeU(DM dm, PetscScalar *values, PetscInt face_i, PetscInt j,
            PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, values, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, values, face_i - 1, j, DMSTAG_RIGHT, value);
}

void writeV(DM dm, PetscScalar *values, PetscInt i, PetscInt face_j,
            PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, values, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, values, i, face_j - 1, DMSTAG_UP, value);
}

ScalarBCType scalarTypeFromBoundaryType(BoundaryType type) {
  switch (type) {
  case BoundaryType::Periodic:
    return ScalarBCType::Periodic;
  case BoundaryType::ZeroNormalGradient:
  case BoundaryType::FreeSlipWall:
  case BoundaryType::NoSlipWall:
    return ScalarBCType::NeumannZero;
  case BoundaryType::Dirichlet:
    throw std::invalid_argument(
        "Material-property face interpolation does not support Dirichlet grid boundaries");
  }
  throw std::invalid_argument("Unknown grid boundary type");
}

BoundaryConfig materialBoundary(const Grid &grid) {
  BoundaryConfig boundary;
  boundary.scalarLeft = scalarTypeFromBoundaryType(grid.config().x_boundary);
  boundary.scalarRight = boundary.scalarLeft;
  boundary.scalarBottom = scalarTypeFromBoundaryType(grid.config().y_boundary);
  boundary.scalarTop = boundary.scalarBottom;
  boundary.velocityLeft = boundary.scalarLeft == ScalarBCType::Periodic
                              ? VelocityBCType::Periodic
                              : VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityRight = boundary.velocityLeft;
  boundary.velocityBottom = boundary.scalarBottom == ScalarBCType::Periodic
                                ? VelocityBCType::Periodic
                                : VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityTop = boundary.velocityBottom;
  return boundary;
}

void fillMaterialGhosts(const Grid &grid, Vec cellLocal) {
  fillScalarGhosts(grid, materialBoundary(grid), cellLocal);
}

void computeCellLaw(const Grid &grid, Vec CLocal, double ratio, Vec outLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *C = nullptr;
  PetscScalar *out = nullptr;
  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(CLocal)");
  try {
    checkPetsc(VecGetArray(outLocal, &out), "VecGetArray(outLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar c = readCell(dm, C, i, j);
        writeCell(dm, out, i, j, c + (1.0 - c) * ratio);
      }
    }
  } catch (...) {
    if (out != nullptr) {
      VecRestoreArray(outLocal, &out);
    }
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }
  checkPetsc(VecRestoreArray(outLocal, &out), "VecRestoreArray(outLocal)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(CLocal)");
}

void computeFaceAverageX(const Grid &grid, Vec cellLocal, Vec faceLocal,
                         bool reciprocal) {
  checkSingleRank(grid.scalarDM());
  fillMaterialGhosts(grid, cellLocal);
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *cell = nullptr;
  PetscScalar *face = nullptr;
  checkPetsc(VecGetArrayRead(cellLocal, &cell), "VecGetArrayRead(cellLocal)");
  try {
    checkPetsc(VecSet(faceLocal, 0.0), "VecSet(faceLocal)");
    checkPetsc(VecGetArray(faceLocal, &face), "VecGetArray(faceLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscScalar avg =
            0.5 * (readCell(scalar_dm, cell, face_i - 1, j) +
                   readCell(scalar_dm, cell, face_i, j));
        if (reciprocal && avg == 0.0) {
          throw std::domain_error("Material-property reciprocal encountered zero density");
        }
        writeU(velocity_dm, face, face_i, j, reciprocal ? 1.0 / avg : avg);
      }
    }
  } catch (...) {
    if (face != nullptr) {
      VecRestoreArray(faceLocal, &face);
    }
    VecRestoreArrayRead(cellLocal, &cell);
    throw;
  }
  checkPetsc(VecRestoreArray(faceLocal, &face), "VecRestoreArray(faceLocal)");
  checkPetsc(VecRestoreArrayRead(cellLocal, &cell), "VecRestoreArrayRead(cellLocal)");
}

void computeFaceAverageY(const Grid &grid, Vec cellLocal, Vec faceLocal,
                         bool reciprocal) {
  checkSingleRank(grid.scalarDM());
  fillMaterialGhosts(grid, cellLocal);
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *cell = nullptr;
  PetscScalar *face = nullptr;
  checkPetsc(VecGetArrayRead(cellLocal, &cell), "VecGetArrayRead(cellLocal)");
  try {
    checkPetsc(VecSet(faceLocal, 0.0), "VecSet(faceLocal)");
    checkPetsc(VecGetArray(faceLocal, &face), "VecGetArray(faceLocal)");
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar avg =
            0.5 * (readCell(scalar_dm, cell, i, face_j - 1) +
                   readCell(scalar_dm, cell, i, face_j));
        if (reciprocal && avg == 0.0) {
          throw std::domain_error("Material-property reciprocal encountered zero density");
        }
        writeV(velocity_dm, face, i, face_j, reciprocal ? 1.0 / avg : avg);
      }
    }
  } catch (...) {
    if (face != nullptr) {
      VecRestoreArray(faceLocal, &face);
    }
    VecRestoreArrayRead(cellLocal, &cell);
    throw;
  }
  checkPetsc(VecRestoreArray(faceLocal, &face), "VecRestoreArray(faceLocal)");
  checkPetsc(VecRestoreArrayRead(cellLocal, &cell), "VecRestoreArrayRead(cellLocal)");
}

} // namespace

void computeDensityCell(const Grid &grid, Vec CLocal, double rhoRatio,
                        Vec rhoLocal) {
  computeCellLaw(grid, CLocal, rhoRatio, rhoLocal);
}

void computeViscosityCell(const Grid &grid, Vec CLocal, double muRatio,
                          Vec etaLocal) {
  computeCellLaw(grid, CLocal, muRatio, etaLocal);
}

void computeBetaCell(const Grid &grid, Vec rhoLocal, Vec betaLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *rho = nullptr;
  PetscScalar *beta = nullptr;
  checkPetsc(VecGetArrayRead(rhoLocal, &rho), "VecGetArrayRead(rhoLocal)");
  try {
    checkPetsc(VecGetArray(betaLocal, &beta), "VecGetArray(betaLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar value = readCell(dm, rho, i, j);
        if (value == 0.0) {
          throw std::domain_error("computeBetaCell encountered zero density");
        }
        writeCell(dm, beta, i, j, 1.0 / value);
      }
    }
  } catch (...) {
    if (beta != nullptr) {
      VecRestoreArray(betaLocal, &beta);
    }
    VecRestoreArrayRead(rhoLocal, &rho);
    throw;
  }
  checkPetsc(VecRestoreArray(betaLocal, &beta), "VecRestoreArray(betaLocal)");
  checkPetsc(VecRestoreArrayRead(rhoLocal, &rho), "VecRestoreArrayRead(rhoLocal)");
}

void computeMidC(const Grid &grid, Vec CnLocal, Vec Cnp1Local, Vec CmidLocal) {
  checkSingleRank(grid.scalarDM());
  (void)CnLocal;
  checkPetsc(VecCopy(Cnp1Local, CmidLocal), "VecCopy(C_np1 to C_mid)");
}

void computeDensityXFace(const Grid &grid, Vec rhoCellLocal, Vec rhoXLocal) {
  computeFaceAverageX(grid, rhoCellLocal, rhoXLocal, false);
}

void computeDensityYFace(const Grid &grid, Vec rhoCellLocal, Vec rhoYLocal) {
  computeFaceAverageY(grid, rhoCellLocal, rhoYLocal, false);
}

void computeBetaXFace(const Grid &grid, Vec rhoCellLocal, Vec betaXLocal) {
  computeFaceAverageX(grid, rhoCellLocal, betaXLocal, true);
}

void computeBetaYFace(const Grid &grid, Vec rhoCellLocal, Vec betaYLocal) {
  computeFaceAverageY(grid, rhoCellLocal, betaYLocal, true);
}

void computeViscosityXFace(const Grid &grid, Vec etaCellLocal, Vec etaXLocal) {
  computeFaceAverageX(grid, etaCellLocal, etaXLocal, false);
}

void computeViscosityYFace(const Grid &grid, Vec etaCellLocal, Vec etaYLocal) {
  computeFaceAverageY(grid, etaCellLocal, etaYLocal, false);
}

void computeViscosityCorner(const Grid &grid, Vec etaCellLocal,
                            Vec etaCornerLocal) {
  checkSingleRank(grid.scalarDM());
  fillMaterialGhosts(grid, etaCellLocal);
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *eta = nullptr;
  PetscScalar *corner = nullptr;
  checkPetsc(VecGetArrayRead(etaCellLocal, &eta), "VecGetArrayRead(etaCellLocal)");
  try {
    checkPetsc(VecGetArray(etaCornerLocal, &corner), "VecGetArray(etaCornerLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, corner, i, j,
                  0.25 * (readCell(dm, eta, i, j) +
                          readCell(dm, eta, i + 1, j) +
                          readCell(dm, eta, i, j + 1) +
                          readCell(dm, eta, i + 1, j + 1)));
      }
    }
  } catch (...) {
    if (corner != nullptr) {
      VecRestoreArray(etaCornerLocal, &corner);
    }
    VecRestoreArrayRead(etaCellLocal, &eta);
    throw;
  }
  checkPetsc(VecRestoreArray(etaCornerLocal, &corner),
             "VecRestoreArray(etaCornerLocal)");
  checkPetsc(VecRestoreArrayRead(etaCellLocal, &eta),
             "VecRestoreArrayRead(etaCellLocal)");
}

} // namespace ding2007
