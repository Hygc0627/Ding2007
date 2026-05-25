#include "CHResidual.hpp"

#include "Operators.hpp"
#include "WENO5.hpp"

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
    throw std::runtime_error("MPI_Comm_size failed during CH residual operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("CH residual is currently single-core only");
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

void computeBulkDerivativeS(const Grid &grid, Vec CLocal, Vec SLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();

  const PetscScalar *C = nullptr;
  PetscScalar *S = nullptr;
  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(CLocal)");
  try {
    checkPetsc(VecGetArray(SLocal, &S), "VecGetArray(SLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar c = readCell(dm, C, i, j);
        writeCell(dm, S, i, j, c * c * c - 1.5 * c * c + 0.5 * c);
      }
    }
  } catch (...) {
    if (S != nullptr) {
      VecRestoreArray(SLocal, &S);
    }
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }
  checkPetsc(VecRestoreArray(SLocal, &S), "VecRestoreArray(SLocal)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(CLocal)");
}

void computeMobility(const Grid &grid, Vec CLocal, Vec MLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();

  const PetscScalar *C = nullptr;
  PetscScalar *M = nullptr;
  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(CLocal)");
  try {
    checkPetsc(VecGetArray(MLocal, &M), "VecGetArray(MLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar c = readCell(dm, C, i, j);
        writeCell(dm, M, i, j, c * (1.0 - c));
      }
    }
  } catch (...) {
    if (M != nullptr) {
      VecRestoreArray(MLocal, &M);
    }
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }
  checkPetsc(VecRestoreArray(MLocal, &M), "VecRestoreArray(MLocal)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(CLocal)");
}

void computeChemicalPotential(const Grid &grid, const BoundaryConfig &boundary,
                              Vec CLocal, double Cn, Vec muLocal) {
  checkSingleRank(grid.scalarDM());
  validateBoundaryConfig(grid, boundary);

  Vec S = grid.createScalarLocal();
  Vec lap = grid.createScalarLocal();
  computeBulkDerivativeS(grid, CLocal, S);
  fillScalarGhosts(grid, boundary, CLocal);
  laplacianCell(grid, CLocal, lap);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *S_values = nullptr;
  const PetscScalar *lap_values = nullptr;
  PetscScalar *mu = nullptr;
  checkPetsc(VecGetArrayRead(S, &S_values), "VecGetArrayRead(S)");
  try {
    checkPetsc(VecGetArrayRead(lap, &lap_values), "VecGetArrayRead(lap)");
    checkPetsc(VecGetArray(muLocal, &mu), "VecGetArray(muLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, mu, i, j,
                  readCell(dm, S_values, i, j) -
                      Cn * Cn * readCell(dm, lap_values, i, j));
      }
    }
  } catch (...) {
    if (mu != nullptr) {
      VecRestoreArray(muLocal, &mu);
    }
    if (lap_values != nullptr) {
      VecRestoreArrayRead(lap, &lap_values);
    }
    VecRestoreArrayRead(S, &S_values);
    VecDestroy(&lap);
    VecDestroy(&S);
    throw;
  }
  checkPetsc(VecRestoreArray(muLocal, &mu), "VecRestoreArray(muLocal)");
  checkPetsc(VecRestoreArrayRead(lap, &lap_values), "VecRestoreArrayRead(lap)");
  checkPetsc(VecRestoreArrayRead(S, &S_values), "VecRestoreArrayRead(S)");
  VecDestroy(&lap);
  VecDestroy(&S);
}

void computeCHDiffusiveFluxDivergence(const Grid &grid,
                                      const BoundaryConfig &boundary,
                                      Vec CLocal, Vec muLocal,
                                      Vec divMGradMuLocal) {
  checkSingleRank(grid.scalarDM());
  validateBoundaryConfig(grid, boundary);

  Vec M = grid.createScalarLocal();
  Vec flux = grid.createVelocityLocal();
  zeroVelocityLayout(grid, flux);

  fillScalarGhosts(grid, boundary, CLocal);
  fillChemicalPotentialGhosts(grid, boundary, muLocal);
  computeMobility(grid, CLocal, M);
  fillScalarGhosts(grid, boundary, M);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *m = nullptr;
  const PetscScalar *mu = nullptr;
  PetscScalar *f = nullptr;
  checkPetsc(VecGetArrayRead(M, &m), "VecGetArrayRead(M)");
  try {
    checkPetsc(VecGetArrayRead(muLocal, &mu), "VecGetArrayRead(muLocal)");
    checkPetsc(VecGetArray(flux, &f), "VecGetArray(flux)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const PetscScalar m_face =
            0.5 * (readCell(scalar_dm, m, face_i - 1, j) +
                   readCell(scalar_dm, m, face_i, j));
        const PetscScalar grad_mu =
            (readCell(scalar_dm, mu, face_i, j) -
             readCell(scalar_dm, mu, face_i - 1, j)) /
            config.dx;
        writeU(velocity_dm, f, face_i, j, m_face * grad_mu);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar m_face =
            0.5 * (readCell(scalar_dm, m, i, face_j - 1) +
                   readCell(scalar_dm, m, i, face_j));
        const PetscScalar grad_mu =
            (readCell(scalar_dm, mu, i, face_j) -
             readCell(scalar_dm, mu, i, face_j - 1)) /
            config.dy;
        writeV(velocity_dm, f, i, face_j, m_face * grad_mu);
      }
    }
  } catch (...) {
    if (f != nullptr) {
      VecRestoreArray(flux, &f);
    }
    if (mu != nullptr) {
      VecRestoreArrayRead(muLocal, &mu);
    }
    VecRestoreArrayRead(M, &m);
    VecDestroy(&flux);
    VecDestroy(&M);
    throw;
  }
  checkPetsc(VecRestoreArray(flux, &f), "VecRestoreArray(flux)");
  checkPetsc(VecRestoreArrayRead(muLocal, &mu), "VecRestoreArrayRead(muLocal)");
  checkPetsc(VecRestoreArrayRead(M, &m), "VecRestoreArrayRead(M)");

  divergenceFaceToCell(grid, flux, divMGradMuLocal);
  VecDestroy(&flux);
  VecDestroy(&M);
}

void computeCHExplicitResidual(const Grid &grid, const BoundaryConfig &boundary,
                               Vec CLocal, Vec velocityLocal, double Pe,
                               double Cn, Vec ALocal) {
  checkSingleRank(grid.scalarDM());
  validateBoundaryConfig(grid, boundary);
  if (Pe == 0.0) {
    throw std::invalid_argument("computeCHExplicitResidual requires nonzero Pe");
  }

  Vec mu = grid.createScalarLocal();
  Vec div_m_grad_mu = grid.createScalarLocal();
  Vec lap_c = grid.createScalarLocal();
  Vec bih_c = grid.createScalarLocal();
  Vec flux_x = grid.createVelocityLocal();
  Vec flux_y = grid.createVelocityLocal();
  Vec div_uc = grid.createScalarLocal();

  computeChemicalPotential(grid, boundary, CLocal, Cn, mu);
  computeCHDiffusiveFluxDivergence(grid, boundary, CLocal, mu, div_m_grad_mu);

  fillScalarGhosts(grid, boundary, CLocal);
  laplacianCell(grid, CLocal, lap_c);
  biharmonicCell(grid, CLocal, bih_c);

  fillPhaseGhostsForWENO(grid, boundary, CLocal);
  applyVelocityBoundary(grid, boundary, velocityLocal);
  zeroVelocityLayout(grid, flux_x);
  zeroVelocityLayout(grid, flux_y);
  computePhaseFluxWENO5(grid, CLocal, velocityLocal, flux_x, flux_y);
  imposeNoPenetrationPhaseFlux(grid, boundary, flux_x, flux_y);
  divergencePhaseFlux(grid, flux_x, flux_y, div_uc);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const double a1 = defaultCHSplitA1;
  const double a2 = Cn * Cn / 8.0;
  const PetscScalar *diff = nullptr;
  const PetscScalar *lap = nullptr;
  const PetscScalar *bih = nullptr;
  const PetscScalar *adv = nullptr;
  PetscScalar *A = nullptr;
  checkPetsc(VecGetArrayRead(div_m_grad_mu, &diff),
             "VecGetArrayRead(div_m_grad_mu)");
  try {
    checkPetsc(VecGetArrayRead(lap_c, &lap), "VecGetArrayRead(lap_c)");
    checkPetsc(VecGetArrayRead(bih_c, &bih), "VecGetArrayRead(bih_c)");
    checkPetsc(VecGetArrayRead(div_uc, &adv), "VecGetArrayRead(div_uc)");
    checkPetsc(VecGetArray(ALocal, &A), "VecGetArray(ALocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar split =
            a1 * readCell(dm, lap, i, j) - a2 * readCell(dm, bih, i, j);
        const PetscScalar value =
            (readCell(dm, diff, i, j) - split) / Pe -
            readCell(dm, adv, i, j);
        writeCell(dm, A, i, j, value);
      }
    }
  } catch (...) {
    if (A != nullptr) {
      VecRestoreArray(ALocal, &A);
    }
    if (adv != nullptr) {
      VecRestoreArrayRead(div_uc, &adv);
    }
    if (bih != nullptr) {
      VecRestoreArrayRead(bih_c, &bih);
    }
    if (lap != nullptr) {
      VecRestoreArrayRead(lap_c, &lap);
    }
    VecRestoreArrayRead(div_m_grad_mu, &diff);
    VecDestroy(&div_uc);
    VecDestroy(&flux_y);
    VecDestroy(&flux_x);
    VecDestroy(&bih_c);
    VecDestroy(&lap_c);
    VecDestroy(&div_m_grad_mu);
    VecDestroy(&mu);
    throw;
  }
  checkPetsc(VecRestoreArray(ALocal, &A), "VecRestoreArray(ALocal)");
  checkPetsc(VecRestoreArrayRead(div_uc, &adv), "VecRestoreArrayRead(div_uc)");
  checkPetsc(VecRestoreArrayRead(bih_c, &bih), "VecRestoreArrayRead(bih_c)");
  checkPetsc(VecRestoreArrayRead(lap_c, &lap), "VecRestoreArrayRead(lap_c)");
  checkPetsc(VecRestoreArrayRead(div_m_grad_mu, &diff),
             "VecRestoreArrayRead(div_m_grad_mu)");

  VecDestroy(&div_uc);
  VecDestroy(&flux_y);
  VecDestroy(&flux_x);
  VecDestroy(&bih_c);
  VecDestroy(&lap_c);
  VecDestroy(&div_m_grad_mu);
  VecDestroy(&mu);
}

} // namespace ding2007
