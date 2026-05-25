#include "SurfaceTension.hpp"

#include "CHResidual.hpp"
#include "MaterialProperties.hpp"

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
    throw std::runtime_error("MPI_Comm_size failed during surface-tension operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Surface-tension utilities are currently single-core only");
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

} // namespace

void computeChemicalPotentialForSurfaceTension(const Grid &grid,
                                               const BoundaryConfig &boundary,
                                               Vec CLocal, double Cn,
                                               Vec muLocal) {
  checkSingleRank(grid.scalarDM());
  computeChemicalPotential(grid, boundary, CLocal, Cn, muLocal);
}

void computeSurfaceTensionForce(const Grid &grid,
                                const BoundaryConfig &boundary, Vec CLocal,
                                Vec muLocal, Vec forceLocal) {
  checkSingleRank(grid.scalarDM());
  validateBoundaryConfig(grid, boundary);

  fillScalarGhosts(grid, boundary, CLocal);
  fillChemicalPotentialGhosts(grid, boundary, muLocal);
  zeroVelocityLayout(grid, forceLocal);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *C = nullptr;
  const PetscScalar *mu = nullptr;
  PetscScalar *force = nullptr;

  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(CLocal)");
  try {
    checkPetsc(VecGetArrayRead(muLocal, &mu), "VecGetArrayRead(muLocal)");
    checkPetsc(VecGetArray(forceLocal, &force), "VecGetArray(forceLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscScalar mu_face =
            0.5 * (readCell(scalar_dm, mu, face_i - 1, j) +
                   readCell(scalar_dm, mu, face_i, j));
        const PetscScalar grad_c =
            (readCell(scalar_dm, C, face_i, j) -
             readCell(scalar_dm, C, face_i - 1, j)) /
            config.dx;
        writeU(velocity_dm, force, face_i, j, mu_face * grad_c);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar mu_face =
            0.5 * (readCell(scalar_dm, mu, i, face_j - 1) +
                   readCell(scalar_dm, mu, i, face_j));
        const PetscScalar grad_c =
            (readCell(scalar_dm, C, i, face_j) -
             readCell(scalar_dm, C, i, face_j - 1)) /
            config.dy;
        writeV(velocity_dm, force, i, face_j, mu_face * grad_c);
      }
    }
  } catch (...) {
    if (force != nullptr) {
      VecRestoreArray(forceLocal, &force);
    }
    if (mu != nullptr) {
      VecRestoreArrayRead(muLocal, &mu);
    }
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }

  checkPetsc(VecRestoreArray(forceLocal, &force), "VecRestoreArray(forceLocal)");
  checkPetsc(VecRestoreArrayRead(muLocal, &mu), "VecRestoreArrayRead(muLocal)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(CLocal)");
}

void computeMidSurfaceTensionForce(const Grid &grid,
                                   const BoundaryConfig &boundary, Vec CnLocal,
                                   Vec Cnp1Local, double Cn,
                                   Vec CmidLocal, Vec muMidLocal,
                                   Vec forceMidLocal) {
  checkSingleRank(grid.scalarDM());
  checkPetsc(VecCopy(CnLocal, CmidLocal), "VecCopy(Cn to Cmid)");
  checkPetsc(VecAXPY(CmidLocal, 1.0, Cnp1Local), "VecAXPY(Cmid += Cnp1)");
  checkPetsc(VecScale(CmidLocal, 0.5), "VecScale(Cmid average)");

  Vec mu_n = grid.createScalarLocal();
  Vec mu_np1 = grid.createScalarLocal();
  Vec force_n = grid.createVelocityLocal();
  Vec force_np1 = grid.createVelocityLocal();
  try {
    computeChemicalPotentialForSurfaceTension(grid, boundary, CnLocal, Cn, mu_n);
    computeChemicalPotentialForSurfaceTension(grid, boundary, Cnp1Local, Cn,
                                              mu_np1);
    checkPetsc(VecCopy(mu_n, muMidLocal), "VecCopy(mu_n to mu_mid)");
    checkPetsc(VecAXPY(muMidLocal, 1.0, mu_np1),
               "VecAXPY(mu_mid += mu_np1)");
    checkPetsc(VecScale(muMidLocal, 0.5), "VecScale(mu_mid average)");

    computeSurfaceTensionForce(grid, boundary, CnLocal, mu_n, force_n);
    computeSurfaceTensionForce(grid, boundary, Cnp1Local, mu_np1, force_np1);
    checkPetsc(VecCopy(force_n, forceMidLocal), "VecCopy(force_n to force_mid)");
    checkPetsc(VecAXPY(forceMidLocal, 1.0, force_np1),
               "VecAXPY(force_mid += force_np1)");
    checkPetsc(VecScale(forceMidLocal, 0.5), "VecScale(force_mid average)");
  } catch (...) {
    VecDestroy(&force_np1);
    VecDestroy(&force_n);
    VecDestroy(&mu_np1);
    VecDestroy(&mu_n);
    throw;
  }
  checkPetsc(VecDestroy(&force_np1), "VecDestroy(force_np1)");
  checkPetsc(VecDestroy(&force_n), "VecDestroy(force_n)");
  checkPetsc(VecDestroy(&mu_np1), "VecDestroy(mu_np1)");
  checkPetsc(VecDestroy(&mu_n), "VecDestroy(mu_n)");
}

void computeMidpointPhaseSurfaceTensionForce(const Grid &grid,
                                             const BoundaryConfig &boundary,
                                             Vec CnLocal, Vec Cnp1Local,
                                             double Cn, Vec CmidLocal,
                                             Vec muMidLocal,
                                             Vec forceMidLocal) {
  checkSingleRank(grid.scalarDM());
  checkPetsc(VecCopy(CnLocal, CmidLocal), "VecCopy(Cn to Cmid)");
  checkPetsc(VecAXPY(CmidLocal, 1.0, Cnp1Local), "VecAXPY(Cmid += Cnp1)");
  checkPetsc(VecScale(CmidLocal, 0.5), "VecScale(Cmid average)");

  computeChemicalPotentialForSurfaceTension(grid, boundary, CmidLocal, Cn,
                                            muMidLocal);
  computeSurfaceTensionForce(grid, boundary, CmidLocal, muMidLocal,
                             forceMidLocal);
}

} // namespace ding2007
