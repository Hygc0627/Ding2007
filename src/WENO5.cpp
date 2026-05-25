#include "WENO5.hpp"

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
    throw std::runtime_error("MPI_Comm_size failed during WENO5 application");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("WENO5 phase flux is currently single-core only");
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
  if (index < 0) {
    throw std::runtime_error("DMStagStencilToIndexLocal returned an invalid index");
  }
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

void checkGhostWidth(const Grid &grid) {
  if (grid.config().nghost < 3) {
    throw std::runtime_error("WENO5 phase flux requires nghost >= 3");
  }
}

} // namespace

double weno5LeftFace(double qm2, double qm1, double q0, double qp1,
                     double qp2) {
  const double p0 = (2.0 * qm2 - 7.0 * qm1 + 11.0 * q0) / 6.0;
  const double p1 = (-qm1 + 5.0 * q0 + 2.0 * qp1) / 6.0;
  const double p2 = (2.0 * q0 + 5.0 * qp1 - qp2) / 6.0;

  const double beta0 =
      (13.0 / 12.0) * std::pow(qm2 - 2.0 * qm1 + q0, 2) +
      0.25 * std::pow(qm2 - 4.0 * qm1 + 3.0 * q0, 2);
  const double beta1 =
      (13.0 / 12.0) * std::pow(qm1 - 2.0 * q0 + qp1, 2) +
      0.25 * std::pow(qm1 - qp1, 2);
  const double beta2 =
      (13.0 / 12.0) * std::pow(q0 - 2.0 * qp1 + qp2, 2) +
      0.25 * std::pow(3.0 * q0 - 4.0 * qp1 + qp2, 2);

  const double alpha0 = 0.1 / std::pow(epsilon_weno + beta0, 2);
  const double alpha1 = 0.6 / std::pow(epsilon_weno + beta1, 2);
  const double alpha2 = 0.3 / std::pow(epsilon_weno + beta2, 2);
  const double alpha_sum = alpha0 + alpha1 + alpha2;

  return (alpha0 * p0 + alpha1 * p1 + alpha2 * p2) / alpha_sum;
}

double weno5RightFace(double qm1, double q0, double qp1, double qp2,
                      double qp3) {
  return weno5LeftFace(qp3, qp2, qp1, q0, qm1);
}

void computePhaseFluxWENO5(const Grid &grid, Vec CLocal, Vec velocityLocal,
                           Vec fluxXLocal, Vec fluxYLocal) {
  checkSingleRank(grid.scalarDM());
  checkGhostWidth(grid);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *C = nullptr;
  const PetscScalar *velocity = nullptr;

  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(CLocal)");
  try {
    checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
               "VecGetArrayRead(velocityLocal)");
  } catch (...) {
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }

  try {
    PetscScalar *flux_x = nullptr;
    checkPetsc(VecGetArray(fluxXLocal, &flux_x), "VecGetArray(fluxXLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        if (config.x_boundary != BoundaryType::Periodic &&
            (face_i == 0 || face_i == config.nx)) {
          continue;
        }
        const double u =
            static_cast<double>(PetscRealPart(readU(velocity_dm, velocity, face_i, j)));
        if (u == 0.0) {
          writeU(velocity_dm, flux_x, face_i, j, 0.0);
          continue;
        }
        const PetscInt i_left = face_i - 1;
        const double Cface =
            u >= 0.0
                ? weno5LeftFace(PetscRealPart(readCell(scalar_dm, C, i_left - 2, j)),
                                PetscRealPart(readCell(scalar_dm, C, i_left - 1, j)),
                                PetscRealPart(readCell(scalar_dm, C, i_left, j)),
                                PetscRealPart(readCell(scalar_dm, C, i_left + 1, j)),
                                PetscRealPart(readCell(scalar_dm, C, i_left + 2, j)))
                : weno5RightFace(PetscRealPart(readCell(scalar_dm, C, i_left - 1, j)),
                                 PetscRealPart(readCell(scalar_dm, C, i_left, j)),
                                 PetscRealPart(readCell(scalar_dm, C, i_left + 1, j)),
                                 PetscRealPart(readCell(scalar_dm, C, i_left + 2, j)),
                                 PetscRealPart(readCell(scalar_dm, C, i_left + 3, j)));
        writeU(velocity_dm, flux_x, face_i, j, u * Cface);
      }
    }
    checkPetsc(VecRestoreArray(fluxXLocal, &flux_x),
               "VecRestoreArray(fluxXLocal)");

    PetscScalar *flux_y = nullptr;
    checkPetsc(VecGetArray(fluxYLocal, &flux_y), "VecGetArray(fluxYLocal)");
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      if (config.y_boundary != BoundaryType::Periodic &&
          (face_j == 0 || face_j == config.ny)) {
        continue;
      }
      const PetscInt j_down = face_j - 1;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double v =
            static_cast<double>(PetscRealPart(readV(velocity_dm, velocity, i, face_j)));
        if (v == 0.0) {
          writeV(velocity_dm, flux_y, i, face_j, 0.0);
          continue;
        }
        const double Cface =
            v >= 0.0
                ? weno5LeftFace(PetscRealPart(readCell(scalar_dm, C, i, j_down - 2)),
                                PetscRealPart(readCell(scalar_dm, C, i, j_down - 1)),
                                PetscRealPart(readCell(scalar_dm, C, i, j_down)),
                                PetscRealPart(readCell(scalar_dm, C, i, j_down + 1)),
                                PetscRealPart(readCell(scalar_dm, C, i, j_down + 2)))
                : weno5RightFace(PetscRealPart(readCell(scalar_dm, C, i, j_down - 1)),
                                 PetscRealPart(readCell(scalar_dm, C, i, j_down)),
                                 PetscRealPart(readCell(scalar_dm, C, i, j_down + 1)),
                                 PetscRealPart(readCell(scalar_dm, C, i, j_down + 2)),
                                 PetscRealPart(readCell(scalar_dm, C, i, j_down + 3)));
        writeV(velocity_dm, flux_y, i, face_j, v * Cface);
      }
    }
    checkPetsc(VecRestoreArray(fluxYLocal, &flux_y),
               "VecRestoreArray(fluxYLocal)");
  } catch (...) {
    VecRestoreArrayRead(velocityLocal, &velocity);
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(CLocal)");
}

void divergencePhaseFlux(const Grid &grid, Vec fluxXLocal, Vec fluxYLocal,
                         Vec divFluxLocal) {
  checkSingleRank(grid.scalarDM());

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();

  const PetscScalar *flux_x = nullptr;
  const PetscScalar *flux_y = nullptr;
  PetscScalar *div_flux = nullptr;

  checkPetsc(VecGetArrayRead(fluxXLocal, &flux_x),
             "VecGetArrayRead(fluxXLocal)");
  try {
    checkPetsc(VecGetArrayRead(fluxYLocal, &flux_y),
               "VecGetArrayRead(fluxYLocal)");
    checkPetsc(VecGetArray(divFluxLocal, &div_flux),
               "VecGetArray(divFluxLocal)");
  } catch (...) {
    if (flux_y != nullptr) {
      VecRestoreArrayRead(fluxYLocal, &flux_y);
    }
    VecRestoreArrayRead(fluxXLocal, &flux_x);
    throw;
  }

  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar value =
            (readU(velocity_dm, flux_x, i + 1, j) -
             readU(velocity_dm, flux_x, i, j)) /
                config.dx +
            (readV(velocity_dm, flux_y, i, j + 1) -
             readV(velocity_dm, flux_y, i, j)) /
                config.dy;
        writeCell(scalar_dm, div_flux, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(divFluxLocal, &div_flux);
    VecRestoreArrayRead(fluxYLocal, &flux_y);
    VecRestoreArrayRead(fluxXLocal, &flux_x);
    throw;
  }

  checkPetsc(VecRestoreArray(divFluxLocal, &div_flux),
             "VecRestoreArray(divFluxLocal)");
  checkPetsc(VecRestoreArrayRead(fluxYLocal, &flux_y),
             "VecRestoreArrayRead(fluxYLocal)");
  checkPetsc(VecRestoreArrayRead(fluxXLocal, &flux_x),
             "VecRestoreArrayRead(fluxXLocal)");
}

} // namespace ding2007
