#include "ProfilePreservation.hpp"

#include "CHSolver.hpp"
#include "MaterialProperties.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ding2007 {
namespace {

constexpr double sqrt2 = 1.41421356237309504880168872420969808;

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
    throw std::runtime_error(
        "MPI_Comm_size failed during profile-preservation operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error(
        "Profile preservation is currently single-core only");
  }
}

bool supportedScalarBoundary(ScalarBCType type) {
  return type == ScalarBCType::Periodic || type == ScalarBCType::NeumannZero ||
         type == ScalarBCType::SymmetryEven;
}

void validateProfileBoundary(const Grid &grid,
                             const BoundaryConfig &boundary) {
  validateBoundaryConfig(grid, boundary);
  if (!supportedScalarBoundary(boundary.scalarLeft) ||
      !supportedScalarBoundary(boundary.scalarRight) ||
      !supportedScalarBoundary(boundary.scalarBottom) ||
      !supportedScalarBoundary(boundary.scalarTop)) {
    throw std::invalid_argument(
        "Profile preservation supports only periodic, zero-gradient, and "
        "symmetry-even scalar boundaries");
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

void zeroVelocityLayout(const Grid &grid, Vec vec) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(vec, 0.0), "VecSet(profile flux)");
  checkPetsc(VecGetArray(vec, &values), "VecGetArray(profile flux)");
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
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray(profile flux)");
}

double boundedPhaseForLog(double c, double zeta) {
  const double lower = std::max(zeta, 1.0e-14);
  const double upper = 1.0 - lower;
  return std::min(std::max(c, lower), upper);
}

double normalize(double &nx, double &ny) {
  const double mag = std::sqrt(nx * nx + ny * ny);
  if (mag <= 1.0e-30) {
    nx = 0.0;
    ny = 0.0;
    return 0.0;
  }
  nx /= mag;
  ny /= mag;
  return mag;
}

bool wallXFace(const BoundaryConfig &boundary, const GridConfig &config,
               PetscInt face_i) {
  return (face_i == 0 && boundary.scalarLeft != ScalarBCType::Periodic) ||
         (face_i == config.nx && boundary.scalarRight != ScalarBCType::Periodic);
}

bool wallYFace(const BoundaryConfig &boundary, const GridConfig &config,
               PetscInt face_j) {
  return (face_j == 0 && boundary.scalarBottom != ScalarBCType::Periodic) ||
         (face_j == config.ny && boundary.scalarTop != ScalarBCType::Periodic);
}

void computeNormals(const Grid &grid, const BoundaryConfig &boundary,
                    Vec phiLocal, Vec nxLocal, Vec nyLocal) {
  fillScalarGhosts(grid, boundary, phiLocal);
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *phi = nullptr;
  PetscScalar *nx_values = nullptr;
  PetscScalar *ny_values = nullptr;
  checkPetsc(VecGetArrayRead(phiLocal, &phi), "VecGetArrayRead(phi)");
  try {
    checkPetsc(VecGetArray(nxLocal, &nx_values), "VecGetArray(nx)");
    checkPetsc(VecGetArray(nyLocal, &ny_values), "VecGetArray(ny)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        double nx = PetscRealPart(readCell(dm, phi, i + 1, j) -
                                  readCell(dm, phi, i - 1, j)) /
                    (2.0 * config.dx);
        double ny = PetscRealPart(readCell(dm, phi, i, j + 1) -
                                  readCell(dm, phi, i, j - 1)) /
                    (2.0 * config.dy);
        normalize(nx, ny);
        writeCell(dm, nx_values, i, j, nx);
        writeCell(dm, ny_values, i, j, ny);
      }
    }
  } catch (...) {
    if (ny_values != nullptr) {
      VecRestoreArray(nyLocal, &ny_values);
    }
    if (nx_values != nullptr) {
      VecRestoreArray(nxLocal, &nx_values);
    }
    VecRestoreArrayRead(phiLocal, &phi);
    throw;
  }
  checkPetsc(VecRestoreArray(nyLocal, &ny_values), "VecRestoreArray(ny)");
  checkPetsc(VecRestoreArray(nxLocal, &nx_values), "VecRestoreArray(nx)");
  checkPetsc(VecRestoreArrayRead(phiLocal, &phi), "VecRestoreArrayRead(phi)");
  fillScalarGhosts(grid, boundary, nxLocal);
  fillScalarGhosts(grid, boundary, nyLocal);
}

double xFaceFlux(const GridConfig &config, DM scalar_dm,
                 const PetscScalar *C, const PetscScalar *phi,
                 const PetscScalar *nx_values, const PetscScalar *ny_values,
                 PetscInt face_i, PetscInt j, double Cn) {
  double nx = 0.5 * PetscRealPart(readCell(scalar_dm, nx_values, face_i - 1, j) +
                                  readCell(scalar_dm, nx_values, face_i, j));
  double ny = 0.5 * PetscRealPart(readCell(scalar_dm, ny_values, face_i - 1, j) +
                                  readCell(scalar_dm, ny_values, face_i, j));
  normalize(nx, ny);
  if (nx == 0.0 && ny == 0.0) {
    return 0.0;
  }

  const double dc_dx = PetscRealPart(readCell(scalar_dm, C, face_i, j) -
                                     readCell(scalar_dm, C, face_i - 1, j)) /
                       config.dx;
  const double dc_dy_left =
      PetscRealPart(readCell(scalar_dm, C, face_i - 1, j + 1) -
                    readCell(scalar_dm, C, face_i - 1, j - 1)) /
      (2.0 * config.dy);
  const double dc_dy_right =
      PetscRealPart(readCell(scalar_dm, C, face_i, j + 1) -
                    readCell(scalar_dm, C, face_i, j - 1)) /
      (2.0 * config.dy);
  const double grad_dot_n = dc_dx * nx + 0.5 * (dc_dy_left + dc_dy_right) * ny;
  const double phi_face =
      0.5 * PetscRealPart(readCell(scalar_dm, phi, face_i - 1, j) +
                          readCell(scalar_dm, phi, face_i, j));
  const double tanh_arg = phi_face / (2.0 * sqrt2 * Cn);
  const double tanh_value = std::tanh(tanh_arg);
  const double compressive = 0.25 * (1.0 - tanh_value * tanh_value);
  const double profile_width = sqrt2 * Cn;
  return (profile_width * grad_dot_n - compressive) * nx;
}

double yFaceFlux(const GridConfig &config, DM scalar_dm,
                 const PetscScalar *C, const PetscScalar *phi,
                 const PetscScalar *nx_values, const PetscScalar *ny_values,
                 PetscInt i, PetscInt face_j, double Cn) {
  double nx = 0.5 * PetscRealPart(readCell(scalar_dm, nx_values, i, face_j - 1) +
                                  readCell(scalar_dm, nx_values, i, face_j));
  double ny = 0.5 * PetscRealPart(readCell(scalar_dm, ny_values, i, face_j - 1) +
                                  readCell(scalar_dm, ny_values, i, face_j));
  normalize(nx, ny);
  if (nx == 0.0 && ny == 0.0) {
    return 0.0;
  }

  const double dc_dy = PetscRealPart(readCell(scalar_dm, C, i, face_j) -
                                     readCell(scalar_dm, C, i, face_j - 1)) /
                       config.dy;
  const double dc_dx_down =
      PetscRealPart(readCell(scalar_dm, C, i + 1, face_j - 1) -
                    readCell(scalar_dm, C, i - 1, face_j - 1)) /
      (2.0 * config.dx);
  const double dc_dx_up =
      PetscRealPart(readCell(scalar_dm, C, i + 1, face_j) -
                    readCell(scalar_dm, C, i - 1, face_j)) /
      (2.0 * config.dx);
  const double grad_dot_n = 0.5 * (dc_dx_down + dc_dx_up) * nx + dc_dy * ny;
  const double phi_face =
      0.5 * PetscRealPart(readCell(scalar_dm, phi, i, face_j - 1) +
                          readCell(scalar_dm, phi, i, face_j));
  const double tanh_arg = phi_face / (2.0 * sqrt2 * Cn);
  const double tanh_value = std::tanh(tanh_arg);
  const double compressive = 0.25 * (1.0 - tanh_value * tanh_value);
  const double profile_width = sqrt2 * Cn;
  return (profile_width * grad_dot_n - compressive) * ny;
}

double meanAbsDifference(const Grid &grid, Vec aLocal, Vec bLocal) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *a = nullptr;
  const PetscScalar *b = nullptr;
  double sum = 0.0;
  checkPetsc(VecGetArrayRead(aLocal, &a), "VecGetArrayRead(a)");
  try {
    checkPetsc(VecGetArrayRead(bLocal, &b), "VecGetArrayRead(b)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        sum += std::abs(PetscRealPart(readCell(dm, a, i, j) -
                                      readCell(dm, b, i, j)));
      }
    }
  } catch (...) {
    if (b != nullptr) {
      VecRestoreArrayRead(bLocal, &b);
    }
    VecRestoreArrayRead(aLocal, &a);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(bLocal, &b), "VecRestoreArrayRead(b)");
  checkPetsc(VecRestoreArrayRead(aLocal, &a), "VecRestoreArrayRead(a)");
  return sum / static_cast<double>(config.nx * config.ny);
}

void axpbyInterior(const Grid &grid, double alpha, Vec xLocal, double beta,
                   Vec yLocal, Vec outLocal) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *x = nullptr;
  const PetscScalar *y = nullptr;
  PetscScalar *out = nullptr;
  checkPetsc(VecGetArrayRead(xLocal, &x), "VecGetArrayRead(x)");
  try {
    checkPetsc(VecGetArrayRead(yLocal, &y), "VecGetArrayRead(y)");
    checkPetsc(VecGetArray(outLocal, &out), "VecGetArray(out)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, out, i, j,
                  alpha * readCell(dm, x, i, j) +
                      beta * readCell(dm, y, i, j));
      }
    }
  } catch (...) {
    if (out != nullptr) {
      VecRestoreArray(outLocal, &out);
    }
    if (y != nullptr) {
      VecRestoreArrayRead(yLocal, &y);
    }
    VecRestoreArrayRead(xLocal, &x);
    throw;
  }
  checkPetsc(VecRestoreArray(outLocal, &out), "VecRestoreArray(out)");
  checkPetsc(VecRestoreArrayRead(yLocal, &y), "VecRestoreArrayRead(y)");
  checkPetsc(VecRestoreArrayRead(xLocal, &x), "VecRestoreArrayRead(x)");
}

} // namespace

void computeSignedDistanceFromPhase(const Grid &grid,
                                    const BoundaryConfig &boundary,
                                    Vec CLocal, double Cn, double zeta,
                                    Vec phiLocal) {
  checkSingleRank(grid.scalarDM());
  validateProfileBoundary(grid, boundary);
  if (Cn <= 0.0 || zeta <= 0.0) {
    throw std::invalid_argument(
        "computeSignedDistanceFromPhase requires Cn > 0 and zeta > 0");
  }

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *C = nullptr;
  PetscScalar *phi = nullptr;
  checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(C)");
  try {
    checkPetsc(VecGetArray(phiLocal, &phi), "VecGetArray(phi)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double c =
            boundedPhaseForLog(PetscRealPart(readCell(dm, C, i, j)), zeta);
        writeCell(dm, phi, i, j,
                  sqrt2 * Cn * std::log((c + zeta) / (1.0 - c + zeta)));
      }
    }
  } catch (...) {
    if (phi != nullptr) {
      VecRestoreArray(phiLocal, &phi);
    }
    VecRestoreArrayRead(CLocal, &C);
    throw;
  }
  checkPetsc(VecRestoreArray(phiLocal, &phi), "VecRestoreArray(phi)");
  checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(C)");
  fillScalarGhosts(grid, boundary, phiLocal);
}

void applyProfilePreservationRHS(const Grid &grid,
                                 const BoundaryConfig &boundary, Vec CLocal,
                                 double Cn, double zeta, Vec rhsLocal) {
  checkSingleRank(grid.scalarDM());
  validateProfileBoundary(grid, boundary);
  if (Cn <= 0.0 || zeta <= 0.0) {
    throw std::invalid_argument(
        "applyProfilePreservationRHS requires Cn > 0 and zeta > 0");
  }

  fillScalarGhosts(grid, boundary, CLocal);
  Vec phi = grid.createScalarLocal();
  Vec nx = grid.createScalarLocal();
  Vec ny = grid.createScalarLocal();
  Vec flux = grid.createVelocityLocal();
  try {
    computeSignedDistanceFromPhase(grid, boundary, CLocal, Cn, zeta, phi);
    computeNormals(grid, boundary, phi, nx, ny);
    zeroVelocityLayout(grid, flux);

    const GridConfig &config = grid.config();
    DM scalar_dm = grid.scalarDM();
    DM velocity_dm = grid.velocityDM();
    const PetscScalar *C = nullptr;
    const PetscScalar *phi_values = nullptr;
    const PetscScalar *nx_values = nullptr;
    const PetscScalar *ny_values = nullptr;
    PetscScalar *flux_values = nullptr;
    checkPetsc(VecGetArrayRead(CLocal, &C), "VecGetArrayRead(C)");
    try {
      checkPetsc(VecGetArrayRead(phi, &phi_values), "VecGetArrayRead(phi)");
      checkPetsc(VecGetArrayRead(nx, &nx_values), "VecGetArrayRead(nx)");
      checkPetsc(VecGetArrayRead(ny, &ny_values), "VecGetArrayRead(ny)");
      checkPetsc(VecGetArray(flux, &flux_values), "VecGetArray(flux)");

      for (PetscInt j = 0; j < config.ny; ++j) {
        for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
          const double value =
              wallXFace(boundary, config, face_i)
                  ? 0.0
                  : xFaceFlux(config, scalar_dm, C, phi_values, nx_values,
                              ny_values, face_i, j, Cn);
          writeU(velocity_dm, flux_values, face_i, j, value);
        }
      }
      for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
        for (PetscInt i = 0; i < config.nx; ++i) {
          const double value =
              wallYFace(boundary, config, face_j)
                  ? 0.0
                  : yFaceFlux(config, scalar_dm, C, phi_values, nx_values,
                              ny_values, i, face_j, Cn);
          writeV(velocity_dm, flux_values, i, face_j, value);
        }
      }
    } catch (...) {
      if (flux_values != nullptr) {
        VecRestoreArray(flux, &flux_values);
      }
      if (ny_values != nullptr) {
        VecRestoreArrayRead(ny, &ny_values);
      }
      if (nx_values != nullptr) {
        VecRestoreArrayRead(nx, &nx_values);
      }
      if (phi_values != nullptr) {
        VecRestoreArrayRead(phi, &phi_values);
      }
      VecRestoreArrayRead(CLocal, &C);
      throw;
    }
    checkPetsc(VecRestoreArray(flux, &flux_values), "VecRestoreArray(flux)");
    checkPetsc(VecRestoreArrayRead(ny, &ny_values), "VecRestoreArrayRead(ny)");
    checkPetsc(VecRestoreArrayRead(nx, &nx_values), "VecRestoreArrayRead(nx)");
    checkPetsc(VecRestoreArrayRead(phi, &phi_values),
               "VecRestoreArrayRead(phi)");
    checkPetsc(VecRestoreArrayRead(CLocal, &C), "VecRestoreArrayRead(C)");

    const PetscScalar *flux_values_read = nullptr;
    PetscScalar *rhs = nullptr;
    checkPetsc(VecGetArrayRead(flux, &flux_values_read),
               "VecGetArrayRead(flux)");
    try {
      checkPetsc(VecGetArray(rhsLocal, &rhs), "VecGetArray(rhs)");
      for (PetscInt j = 0; j < config.ny; ++j) {
        for (PetscInt i = 0; i < config.nx; ++i) {
          const double div_x =
              PetscRealPart(readU(velocity_dm, flux_values_read, i + 1, j) -
                            readU(velocity_dm, flux_values_read, i, j)) /
              config.dx;
          const double div_y =
              PetscRealPart(readV(velocity_dm, flux_values_read, i, j + 1) -
                            readV(velocity_dm, flux_values_read, i, j)) /
              config.dy;
          writeCell(scalar_dm, rhs, i, j, div_x + div_y);
        }
      }
    } catch (...) {
      if (rhs != nullptr) {
        VecRestoreArray(rhsLocal, &rhs);
      }
      VecRestoreArrayRead(flux, &flux_values_read);
      throw;
    }
    checkPetsc(VecRestoreArray(rhsLocal, &rhs), "VecRestoreArray(rhs)");
    checkPetsc(VecRestoreArrayRead(flux, &flux_values_read),
               "VecRestoreArrayRead(flux)");
  } catch (...) {
    VecDestroy(&flux);
    VecDestroy(&ny);
    VecDestroy(&nx);
    VecDestroy(&phi);
    throw;
  }
  checkPetsc(VecDestroy(&flux), "VecDestroy(profile flux)");
  checkPetsc(VecDestroy(&ny), "VecDestroy(profile ny)");
  checkPetsc(VecDestroy(&nx), "VecDestroy(profile nx)");
  checkPetsc(VecDestroy(&phi), "VecDestroy(profile phi)");
}

ProfilePreservationInfo preserveInterfaceProfile(
    const Grid &grid, const BoundaryConfig &boundary,
    const ProfilePreservationParams &params, Vec CLocal) {
  checkSingleRank(grid.scalarDM());
  validateProfileBoundary(grid, boundary);
  if (params.Cn <= 0.0 || params.pseudoTimeStep <= 0.0 ||
      params.tolerance < 0.0 || params.maxIterations < 0 ||
      params.zeta <= 0.0) {
    throw std::invalid_argument(
        "preserveInterfaceProfile requires Cn > 0, pseudoTimeStep > 0, "
        "tolerance >= 0, maxIterations >= 0, and zeta > 0");
  }

  ProfilePreservationInfo info;
  info.massBefore = computeMass(grid, CLocal);
  info.massAfter = info.massBefore;
  if (params.maxIterations == 0) {
    return info;
  }

  Vec C0 = grid.createScalarLocal();
  Vec C1 = grid.createScalarLocal();
  Vec rhs0 = grid.createScalarLocal();
  Vec rhs1 = grid.createScalarLocal();
  try {
    for (int iter = 0; iter < params.maxIterations; ++iter) {
      checkPetsc(VecCopy(CLocal, C0), "VecCopy(profile C0)");
      applyProfilePreservationRHS(grid, boundary, CLocal, params.Cn,
                                  params.zeta, rhs0);
      axpbyInterior(grid, 1.0, CLocal, params.pseudoTimeStep, rhs0, C1);
      fillScalarGhosts(grid, boundary, C1);

      applyProfilePreservationRHS(grid, boundary, C1, params.Cn, params.zeta,
                                  rhs1);
      axpbyInterior(grid, 1.0, C1, params.pseudoTimeStep, rhs1, C1);
      axpbyInterior(grid, 0.5, C0, 0.5, C1, CLocal);
      fillScalarGhosts(grid, boundary, CLocal);

      info.iterations = iter + 1;
      info.residual = meanAbsDifference(grid, CLocal, C0);
      if (info.residual <= params.tolerance * params.pseudoTimeStep) {
        break;
      }
    }
  } catch (...) {
    VecDestroy(&rhs1);
    VecDestroy(&rhs0);
    VecDestroy(&C1);
    VecDestroy(&C0);
    throw;
  }
  checkPetsc(VecDestroy(&rhs1), "VecDestroy(profile rhs1)");
  checkPetsc(VecDestroy(&rhs0), "VecDestroy(profile rhs0)");
  checkPetsc(VecDestroy(&C1), "VecDestroy(profile C1)");
  checkPetsc(VecDestroy(&C0), "VecDestroy(profile C0)");
  info.massAfter = computeMass(grid, CLocal);
  return info;
}

} // namespace ding2007
