#include "Operators.hpp"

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
    throw std::runtime_error("MPI_Comm_size failed during operator application");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Operators are currently single-core only");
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

} // namespace

void gradientCellToXFace(const Grid &grid, Vec phiLocal, Vec gradxLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *phi = nullptr;
  PetscScalar *gradx = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(gradxLocal, &gradx), "VecGetArray(gradxLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscScalar value =
            (readCell(scalar_dm, phi, face_i, j) -
             readCell(scalar_dm, phi, face_i - 1, j)) /
            config.dx;
        writeU(velocity_dm, gradx, face_i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(gradxLocal, &gradx);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(gradxLocal, &gradx), "VecRestoreArray(gradxLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

void gradientCellToYFace(const Grid &grid, Vec phiLocal, Vec gradyLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *phi = nullptr;
  PetscScalar *grady = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(gradyLocal, &grady), "VecGetArray(gradyLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar value =
            (readCell(scalar_dm, phi, i, face_j) -
             readCell(scalar_dm, phi, i, face_j - 1)) /
            config.dy;
        writeV(velocity_dm, grady, i, face_j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(gradyLocal, &grady);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(gradyLocal, &grady), "VecRestoreArray(gradyLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

void divergenceFaceToCell(const Grid &grid, Vec velocityLocal, Vec divLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM velocity_dm = grid.velocityDM();
  DM scalar_dm = grid.scalarDM();

  const PetscScalar *velocity = nullptr;
  PetscScalar *div = nullptr;
  checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
             "VecGetArrayRead(velocityLocal)");
  try {
    checkPetsc(VecGetArray(divLocal, &div), "VecGetArray(divLocal)");
  } catch (...) {
    VecRestoreArrayRead(velocityLocal, &velocity);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar value =
            (readU(velocity_dm, velocity, i + 1, j) -
             readU(velocity_dm, velocity, i, j)) /
                config.dx +
            (readV(velocity_dm, velocity, i, j + 1) -
             readV(velocity_dm, velocity, i, j)) /
                config.dy;
        writeCell(scalar_dm, div, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(divLocal, &div);
    VecRestoreArrayRead(velocityLocal, &velocity);
    throw;
  }

  checkPetsc(VecRestoreArray(divLocal, &div), "VecRestoreArray(divLocal)");
  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
}

void laplacianCell(const Grid &grid, Vec phiLocal, Vec lapLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);

  const PetscScalar *phi = nullptr;
  PetscScalar *lap = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(lapLocal, &lap), "VecGetArray(lapLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar center = readCell(dm, phi, i, j);
        const PetscScalar value =
            (readCell(dm, phi, i + 1, j) - 2.0 * center +
             readCell(dm, phi, i - 1, j)) *
                inv_dx2 +
            (readCell(dm, phi, i, j + 1) - 2.0 * center +
             readCell(dm, phi, i, j - 1)) *
                inv_dy2;
        writeCell(dm, lap, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(lapLocal, &lap);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(lapLocal, &lap), "VecRestoreArray(lapLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

void biharmonicCell(const Grid &grid, Vec phiLocal, Vec bihLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);
  const PetscReal inv_dx4 = inv_dx2 * inv_dx2;
  const PetscReal inv_dy4 = inv_dy2 * inv_dy2;
  const PetscReal inv_dx2dy2 = inv_dx2 * inv_dy2;

  const PetscScalar *phi = nullptr;
  PetscScalar *bih = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(bihLocal, &bih), "VecGetArray(bihLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar center = readCell(dm, phi, i, j);
        const PetscScalar xxxx =
            readCell(dm, phi, i + 2, j) - 4.0 * readCell(dm, phi, i + 1, j) +
            6.0 * center - 4.0 * readCell(dm, phi, i - 1, j) +
            readCell(dm, phi, i - 2, j);
        const PetscScalar yyyy =
            readCell(dm, phi, i, j + 2) - 4.0 * readCell(dm, phi, i, j + 1) +
            6.0 * center - 4.0 * readCell(dm, phi, i, j - 1) +
            readCell(dm, phi, i, j - 2);
        const PetscScalar xxyy =
            readCell(dm, phi, i + 1, j + 1) -
            2.0 * readCell(dm, phi, i + 1, j) +
            readCell(dm, phi, i + 1, j - 1) -
            2.0 * readCell(dm, phi, i, j + 1) + 4.0 * center -
            2.0 * readCell(dm, phi, i, j - 1) +
            readCell(dm, phi, i - 1, j + 1) -
            2.0 * readCell(dm, phi, i - 1, j) +
            readCell(dm, phi, i - 1, j - 1);
        writeCell(dm, bih, i, j,
                  xxxx * inv_dx4 + 2.0 * xxyy * inv_dx2dy2 +
                      yyyy * inv_dy4);
      }
    }
  } catch (...) {
    VecRestoreArray(bihLocal, &bih);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(bihLocal, &bih), "VecRestoreArray(bihLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

void averageCellToXFace(const Grid &grid, Vec phiLocal, Vec phixLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *phi = nullptr;
  PetscScalar *phix = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(phixLocal, &phix), "VecGetArray(phixLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(velocity_dm, phix, face_i, j,
               0.5 * (readCell(scalar_dm, phi, face_i, j) +
                      readCell(scalar_dm, phi, face_i - 1, j)));
      }
    }
  } catch (...) {
    VecRestoreArray(phixLocal, &phix);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(phixLocal, &phix), "VecRestoreArray(phixLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

void averageCellToYFace(const Grid &grid, Vec phiLocal, Vec phiyLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *phi = nullptr;
  PetscScalar *phiy = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phiLocal)");
  try {
    checkPetsc(VecGetArray(phiyLocal, &phiy), "VecGetArray(phiyLocal)");
  } catch (...) {
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  try {
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(velocity_dm, phiy, i, face_j,
               0.5 * (readCell(scalar_dm, phi, i, face_j) +
                      readCell(scalar_dm, phi, i, face_j - 1)));
      }
    }
  } catch (...) {
    VecRestoreArray(phiyLocal, &phiy);
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }

  checkPetsc(VecRestoreArray(phiyLocal, &phiy), "VecRestoreArray(phiyLocal)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi),
             "VecRestoreArrayRead(phiLocal)");
}

} // namespace ding2007

