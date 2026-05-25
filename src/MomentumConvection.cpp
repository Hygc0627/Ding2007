#include "MomentumConvection.hpp"

#include "Boundary.hpp"
#include "MaterialProperties.hpp"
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
    throw std::runtime_error("MPI_Comm_size failed during momentum convection");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Momentum convection is currently single-core only");
  }
}

bool noPenetration(VelocityBCType type) {
  return type == VelocityBCType::FreeSlipNoPenetration ||
         type == VelocityBCType::NoSlipNoPenetration ||
         type == VelocityBCType::SymmetryAxis;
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

PetscScalar readU(DM dm, const PetscScalar *values, PetscInt face_i,
                  PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, values, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, values, face_i - 1, j, DMSTAG_RIGHT);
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

PetscScalar normalMomentumXFlux(DM scalar_dm, DM velocity_dm,
                                const PetscScalar *rho,
                                const PetscScalar *velocity, PetscInt cell_i,
                                PetscInt j) {
  const PetscScalar u =
      0.5 * (readU(velocity_dm, velocity, cell_i, j) +
             readU(velocity_dm, velocity, cell_i + 1, j));
  return readCell(scalar_dm, rho, cell_i, j) * u * u;
}

PetscScalar normalMomentumYFlux(DM scalar_dm, DM velocity_dm,
                                const PetscScalar *rho,
                                const PetscScalar *velocity, PetscInt i,
                                PetscInt cell_j) {
  const PetscScalar v =
      0.5 * (readV(velocity_dm, velocity, i, cell_j) +
             readV(velocity_dm, velocity, i, cell_j + 1));
  return readCell(scalar_dm, rho, i, cell_j) * v * v;
}

PetscScalar crossMomentumFlux(DM scalar_dm, DM velocity_dm,
                              const PetscScalar *rho,
                              const PetscScalar *velocity, PetscInt corner_i,
                              PetscInt corner_j) {
  const PetscScalar u =
      0.5 * (readU(velocity_dm, velocity, corner_i, corner_j - 1) +
             readU(velocity_dm, velocity, corner_i, corner_j));
  const PetscScalar v =
      0.5 * (readV(velocity_dm, velocity, corner_i - 1, corner_j) +
             readV(velocity_dm, velocity, corner_i, corner_j));
  const PetscScalar rho_corner =
      0.25 * (readCell(scalar_dm, rho, corner_i - 1, corner_j - 1) +
              readCell(scalar_dm, rho, corner_i, corner_j - 1) +
              readCell(scalar_dm, rho, corner_i - 1, corner_j) +
              readCell(scalar_dm, rho, corner_i, corner_j));
  return rho_corner * u * v;
}

void checkWENO5GhostWidth(const Grid &grid) {
  if (grid.config().nghost < 3) {
    throw std::runtime_error("WENO5 momentum convection requires nghost >= 3");
  }
}

void checkUpwindGhostWidth(const Grid &grid, MomentumConvectionScheme scheme) {
  if (scheme == MomentumConvectionScheme::WENO5) {
    checkWENO5GhostWidth(grid);
    return;
  }
  if (scheme == MomentumConvectionScheme::QUICK1 && grid.config().nghost < 2) {
    throw std::runtime_error("QUICK1 momentum convection requires nghost >= 2");
  }
}

bool scalarXPeriodic(const BoundaryConfig &boundary) {
  return boundary.scalarLeft == ScalarBCType::Periodic &&
         boundary.scalarRight == ScalarBCType::Periodic;
}

bool scalarYPeriodic(const BoundaryConfig &boundary) {
  return boundary.scalarBottom == ScalarBCType::Periodic &&
         boundary.scalarTop == ScalarBCType::Periodic;
}

bool velocityXPeriodic(const BoundaryConfig &boundary) {
  return boundary.velocityLeft == VelocityBCType::Periodic &&
         boundary.velocityRight == VelocityBCType::Periodic;
}

bool velocityYPeriodic(const BoundaryConfig &boundary) {
  return boundary.velocityBottom == VelocityBCType::Periodic &&
         boundary.velocityTop == VelocityBCType::Periodic;
}

PetscInt wrapPeriodic(PetscInt index, PetscInt n) {
  PetscInt wrapped = index % n;
  if (wrapped < 0) {
    wrapped += n;
  }
  return wrapped;
}

PetscScalar readCellForMomentum(DM scalar_dm, const GridConfig &config,
                                const BoundaryConfig &boundary,
                                const PetscScalar *rho, PetscInt i,
                                PetscInt j) {
  if (scalarXPeriodic(boundary)) {
    i = wrapPeriodic(i, config.nx);
  }
  if (scalarYPeriodic(boundary)) {
    j = wrapPeriodic(j, config.ny);
  }
  return readCell(scalar_dm, rho, i, j);
}

PetscScalar readUForMomentum(DM velocity_dm, const GridConfig &config,
                             const BoundaryConfig &boundary,
                             const PetscScalar *velocity, PetscInt face_i,
                             PetscInt j) {
  if (velocityXPeriodic(boundary)) {
    face_i = wrapPeriodic(face_i, config.nx);
  }
  if (velocityYPeriodic(boundary)) {
    j = wrapPeriodic(j, config.ny);
  }
  return readU(velocity_dm, velocity, face_i, j);
}

PetscScalar readVForMomentum(DM velocity_dm, const GridConfig &config,
                             const BoundaryConfig &boundary,
                             const PetscScalar *velocity, PetscInt i,
                             PetscInt face_j) {
  if (velocityXPeriodic(boundary)) {
    i = wrapPeriodic(i, config.nx);
  }
  if (velocityYPeriodic(boundary)) {
    face_j = wrapPeriodic(face_j, config.ny);
  }
  return readV(velocity_dm, velocity, i, face_j);
}

PetscScalar densityAtUFace(DM scalar_dm, const GridConfig &config,
                           const BoundaryConfig &boundary,
                           const PetscScalar *rho, PetscInt face_i,
                           PetscInt j) {
  return 0.5 *
         (readCellForMomentum(scalar_dm, config, boundary, rho, face_i - 1, j) +
          readCellForMomentum(scalar_dm, config, boundary, rho, face_i, j));
}

PetscScalar densityAtVFace(DM scalar_dm, const GridConfig &config,
                           const BoundaryConfig &boundary,
                           const PetscScalar *rho, PetscInt i,
                           PetscInt face_j) {
  return 0.5 *
         (readCellForMomentum(scalar_dm, config, boundary, rho, i, face_j - 1) +
          readCellForMomentum(scalar_dm, config, boundary, rho, i, face_j));
}

PetscScalar densityAtCorner(DM scalar_dm, const GridConfig &config,
                            const BoundaryConfig &boundary,
                            const PetscScalar *rho, PetscInt corner_i,
                            PetscInt corner_j) {
  return 0.25 *
         (readCellForMomentum(scalar_dm, config, boundary, rho, corner_i - 1,
                              corner_j - 1) +
          readCellForMomentum(scalar_dm, config, boundary, rho, corner_i,
                              corner_j - 1) +
          readCellForMomentum(scalar_dm, config, boundary, rho, corner_i - 1,
                              corner_j) +
          readCellForMomentum(scalar_dm, config, boundary, rho, corner_i,
                              corner_j));
}

template <typename Reader>
double weno5FaceValue(double advecting_velocity, PetscInt left_index,
                      Reader reader) {
  if (advecting_velocity >= 0.0) {
    return weno5LeftFace(reader(left_index - 2), reader(left_index - 1),
                         reader(left_index), reader(left_index + 1),
                         reader(left_index + 2));
  }
  return weno5RightFace(reader(left_index - 1), reader(left_index),
                        reader(left_index + 1), reader(left_index + 2),
                        reader(left_index + 3));
}

template <typename Reader>
double quick1FaceValue(double advecting_velocity, PetscInt left_index,
                       Reader reader) {
  if (advecting_velocity >= 0.0) {
    return (-reader(left_index - 1) + 6.0 * reader(left_index) +
            3.0 * reader(left_index + 1)) /
           8.0;
  }
  return (3.0 * reader(left_index) + 6.0 * reader(left_index + 1) -
          reader(left_index + 2)) /
         8.0;
}

template <typename Reader>
double upwindFaceValue(MomentumConvectionScheme scheme,
                       double advecting_velocity, PetscInt left_index,
                       Reader reader) {
  switch (scheme) {
  case MomentumConvectionScheme::WENO5:
    return weno5FaceValue(advecting_velocity, left_index, reader);
  case MomentumConvectionScheme::QUICK1:
    return quick1FaceValue(advecting_velocity, left_index, reader);
  case MomentumConvectionScheme::Central:
    break;
  }
  throw std::invalid_argument("unknown upwind momentum convection scheme");
}

PetscScalar upwindNormalXFlux(DM scalar_dm, DM velocity_dm,
                              const GridConfig &config,
                              const BoundaryConfig &boundary,
                              const PetscScalar *rho,
                              const PetscScalar *velocity, PetscInt cell_i,
                              PetscInt j,
                              MomentumConvectionScheme scheme) {
  (void)scalar_dm;
  (void)rho;
  const double advecting_velocity =
      0.5 *
      static_cast<double>(
          PetscRealPart(readUForMomentum(velocity_dm, config, boundary,
                                         velocity, cell_i, j) +
                        readUForMomentum(velocity_dm, config, boundary,
                                         velocity, cell_i + 1, j)));
  if (advecting_velocity == 0.0) {
    return 0.0;
  }
  const double u_face = upwindFaceValue(
      scheme, advecting_velocity, cell_i, [&](PetscInt face_i) {
        return static_cast<double>(PetscRealPart(readUForMomentum(
            velocity_dm, config, boundary, velocity, face_i, j)));
      });
  return advecting_velocity * u_face;
}

PetscScalar upwindCrossYFluxForU(DM scalar_dm, DM velocity_dm,
                                 const GridConfig &config,
                                 const BoundaryConfig &boundary,
                                 const PetscScalar *rho,
                                 const PetscScalar *velocity,
                                 PetscInt corner_i, PetscInt corner_j,
                                 MomentumConvectionScheme scheme) {
  (void)scalar_dm;
  (void)rho;
  const double advecting_velocity =
      0.5 *
      static_cast<double>(
          PetscRealPart(readVForMomentum(velocity_dm, config, boundary,
                                         velocity, corner_i - 1, corner_j) +
                        readVForMomentum(velocity_dm, config, boundary,
                                         velocity, corner_i, corner_j)));
  if (advecting_velocity == 0.0) {
    return 0.0;
  }
  const PetscInt j_down = corner_j - 1;
  const double u_face = upwindFaceValue(
      scheme, advecting_velocity, j_down, [&](PetscInt row_j) {
        return static_cast<double>(PetscRealPart(readUForMomentum(
            velocity_dm, config, boundary, velocity, corner_i, row_j)));
      });
  return advecting_velocity * u_face;
}

PetscScalar upwindCrossXFluxForV(DM scalar_dm, DM velocity_dm,
                                 const GridConfig &config,
                                 const BoundaryConfig &boundary,
                                 const PetscScalar *rho,
                                 const PetscScalar *velocity,
                                 PetscInt corner_i, PetscInt corner_j,
                                 MomentumConvectionScheme scheme) {
  (void)scalar_dm;
  (void)rho;
  const double advecting_velocity =
      0.5 *
      static_cast<double>(
          PetscRealPart(readUForMomentum(velocity_dm, config, boundary,
                                         velocity, corner_i, corner_j - 1) +
                        readUForMomentum(velocity_dm, config, boundary,
                                         velocity, corner_i, corner_j)));
  if (advecting_velocity == 0.0) {
    return 0.0;
  }
  const PetscInt i_left = corner_i - 1;
  const double v_face = upwindFaceValue(
      scheme, advecting_velocity, i_left, [&](PetscInt column_i) {
        return static_cast<double>(PetscRealPart(readVForMomentum(
            velocity_dm, config, boundary, velocity, column_i, corner_j)));
      });
  return advecting_velocity * v_face;
}

PetscScalar upwindNormalYFlux(DM scalar_dm, DM velocity_dm,
                              const GridConfig &config,
                              const BoundaryConfig &boundary,
                              const PetscScalar *rho,
                              const PetscScalar *velocity, PetscInt i,
                              PetscInt cell_j,
                              MomentumConvectionScheme scheme) {
  (void)scalar_dm;
  (void)rho;
  const double advecting_velocity =
      0.5 *
      static_cast<double>(
          PetscRealPart(readVForMomentum(velocity_dm, config, boundary,
                                         velocity, i, cell_j) +
                        readVForMomentum(velocity_dm, config, boundary,
                                         velocity, i, cell_j + 1)));
  if (advecting_velocity == 0.0) {
    return 0.0;
  }
  const double v_face = upwindFaceValue(
      scheme, advecting_velocity, cell_j, [&](PetscInt face_j) {
        return static_cast<double>(PetscRealPart(readVForMomentum(
            velocity_dm, config, boundary, velocity, i, face_j)));
      });
  return advecting_velocity * v_face;
}

} // namespace

void applyUpwindMomentumConvection(const Grid &grid,
                                   const BoundaryConfig &boundary,
                                   Vec rhoCellLocal, Vec velocityLocal,
                                   Vec HLocal,
                                   MomentumConvectionScheme scheme) {
  checkSingleRank(grid.velocityDM());
  validateBoundaryConfig(grid, boundary);
  checkUpwindGhostWidth(grid, scheme);

  applyVelocityBoundary(grid, boundary, velocityLocal);
  fillScalarGhosts(grid, boundary, rhoCellLocal);
  zeroVelocityLayout(grid, HLocal);

  const GridConfig &config = grid.config();
  DM scalar_dm = grid.scalarDM();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *rho = nullptr;
  const PetscScalar *velocity = nullptr;
  PetscScalar *H = nullptr;
  checkPetsc(VecGetArrayRead(rhoCellLocal, &rho),
             "VecGetArrayRead(rhoCellLocal)");
  try {
    checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
               "VecGetArrayRead(velocityLocal)");
    checkPetsc(VecGetArray(HLocal, &H), "VecGetArray(HLocal)");

    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        if (isWallNormalU(boundary, config, face_i)) {
          writeU(velocity_dm, H, face_i, j, 0.0);
          continue;
        }
        const PetscScalar right = upwindNormalXFlux(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, face_i, j,
            scheme);
        const PetscScalar left = upwindNormalXFlux(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, face_i - 1,
            j, scheme);
        const PetscScalar top = upwindCrossYFluxForU(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, face_i,
            j + 1, scheme);
        const PetscScalar bottom = upwindCrossYFluxForU(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, face_i, j,
            scheme);
        PetscScalar value =
            (right - left) / config.dx + (top - bottom) / config.dy;
        value *= densityAtUFace(scalar_dm, config, boundary, rho, face_i, j);
        writeU(velocity_dm, H, face_i, j, value);
      }
    }

    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        if (isWallNormalV(boundary, config, face_j)) {
          writeV(velocity_dm, H, i, face_j, 0.0);
          continue;
        }
        const PetscScalar right = upwindCrossXFluxForV(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, i + 1,
            face_j, scheme);
        const PetscScalar left = upwindCrossXFluxForV(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, i, face_j,
            scheme);
        const PetscScalar top = upwindNormalYFlux(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, i, face_j,
            scheme);
        const PetscScalar bottom = upwindNormalYFlux(
            scalar_dm, velocity_dm, config, boundary, rho, velocity, i,
            face_j - 1, scheme);
        PetscScalar value =
            (right - left) / config.dx + (top - bottom) / config.dy;
        value *= densityAtVFace(scalar_dm, config, boundary, rho, i, face_j);
        writeV(velocity_dm, H, i, face_j, value);
      }
    }
  } catch (...) {
    if (H != nullptr) {
      VecRestoreArray(HLocal, &H);
    }
    if (velocity != nullptr) {
      VecRestoreArrayRead(velocityLocal, &velocity);
    }
    VecRestoreArrayRead(rhoCellLocal, &rho);
    throw;
  }

  checkPetsc(VecRestoreArray(HLocal, &H), "VecRestoreArray(HLocal)");
  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
  checkPetsc(VecRestoreArrayRead(rhoCellLocal, &rho),
             "VecRestoreArrayRead(rhoCellLocal)");
}

void applyNonConservativeMomentumConvection(const Grid &grid,
                                            const BoundaryConfig &boundary,
                                            Vec rhoCellLocal, Vec velocityLocal,
                                            Vec HLocal) {
  checkSingleRank(grid.velocityDM());
  validateBoundaryConfig(grid, boundary);

  applyVelocityBoundary(grid, boundary, velocityLocal);
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  computeDensityXFace(grid, rhoCellLocal, rhoX);
  computeDensityYFace(grid, rhoCellLocal, rhoY);
  zeroVelocityLayout(grid, HLocal);

  const GridConfig &config = grid.config();
  DM velocity_dm = grid.velocityDM();
  const PetscScalar *velocity = nullptr;
  const PetscScalar *rx = nullptr;
  const PetscScalar *ry = nullptr;
  PetscScalar *H = nullptr;
  checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
             "VecGetArrayRead(velocityLocal)");
  try {
    checkPetsc(VecGetArrayRead(rhoX, &rx), "VecGetArrayRead(rhoX)");
    checkPetsc(VecGetArrayRead(rhoY, &ry), "VecGetArrayRead(rhoY)");
    checkPetsc(VecGetArray(HLocal, &H), "VecGetArray(HLocal)");

    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        if (isWallNormalU(boundary, config, face_i)) {
          writeU(velocity_dm, H, face_i, j, 0.0);
          continue;
        }
        const PetscScalar u = readU(velocity_dm, velocity, face_i, j);
        const PetscScalar v =
            0.25 * (readV(velocity_dm, velocity, face_i - 1, j) +
                    readV(velocity_dm, velocity, face_i, j) +
                    readV(velocity_dm, velocity, face_i - 1, j + 1) +
                    readV(velocity_dm, velocity, face_i, j + 1));
        const PetscScalar du_dx =
            (readU(velocity_dm, velocity, face_i + 1, j) -
             readU(velocity_dm, velocity, face_i - 1, j)) /
            (2.0 * config.dx);
        const PetscScalar du_dy =
            (readU(velocity_dm, velocity, face_i, j + 1) -
             readU(velocity_dm, velocity, face_i, j - 1)) /
            (2.0 * config.dy);
        writeU(velocity_dm, H, face_i, j,
               readU(velocity_dm, rx, face_i, j) *
                   (u * du_dx + v * du_dy));
      }
    }

    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        if (isWallNormalV(boundary, config, face_j)) {
          writeV(velocity_dm, H, i, face_j, 0.0);
          continue;
        }
        const PetscScalar u =
            0.25 * (readU(velocity_dm, velocity, i, face_j - 1) +
                    readU(velocity_dm, velocity, i + 1, face_j - 1) +
                    readU(velocity_dm, velocity, i, face_j) +
                    readU(velocity_dm, velocity, i + 1, face_j));
        const PetscScalar v = readV(velocity_dm, velocity, i, face_j);
        const PetscScalar dv_dx =
            (readV(velocity_dm, velocity, i + 1, face_j) -
             readV(velocity_dm, velocity, i - 1, face_j)) /
            (2.0 * config.dx);
        const PetscScalar dv_dy =
            (readV(velocity_dm, velocity, i, face_j + 1) -
             readV(velocity_dm, velocity, i, face_j - 1)) /
            (2.0 * config.dy);
        writeV(velocity_dm, H, i, face_j,
               readV(velocity_dm, ry, i, face_j) *
                   (u * dv_dx + v * dv_dy));
      }
    }
  } catch (...) {
    if (H != nullptr) {
      VecRestoreArray(HLocal, &H);
    }
    if (ry != nullptr) {
      VecRestoreArrayRead(rhoY, &ry);
    }
    if (rx != nullptr) {
      VecRestoreArrayRead(rhoX, &rx);
    }
    VecRestoreArrayRead(velocityLocal, &velocity);
    VecDestroy(&rhoY);
    VecDestroy(&rhoX);
    throw;
  }

  checkPetsc(VecRestoreArray(HLocal, &H), "VecRestoreArray(HLocal)");
  checkPetsc(VecRestoreArrayRead(rhoY, &ry), "VecRestoreArrayRead(rhoY)");
  checkPetsc(VecRestoreArrayRead(rhoX, &rx), "VecRestoreArrayRead(rhoX)");
  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
  checkPetsc(VecDestroy(&rhoY), "VecDestroy(rhoY)");
  checkPetsc(VecDestroy(&rhoX), "VecDestroy(rhoX)");
}

void applyMomentumConvection(const Grid &grid, const BoundaryConfig &boundary,
                             Vec rhoCellLocal, Vec velocityLocal, Vec HLocal,
                             MomentumConvectionScheme scheme) {
  if (scheme == MomentumConvectionScheme::WENO5 ||
      scheme == MomentumConvectionScheme::QUICK1) {
    applyUpwindMomentumConvection(grid, boundary, rhoCellLocal, velocityLocal,
                                  HLocal, scheme);
    return;
  }
  if (scheme != MomentumConvectionScheme::Central) {
    throw std::invalid_argument("unknown momentum convection scheme");
  }

  applyNonConservativeMomentumConvection(grid, boundary, rhoCellLocal,
                                         velocityLocal, HLocal);
}

void computeAB2MomentumConvection(const Grid &grid,
                                  const BoundaryConfig &boundary, Vec HnLocal,
                                  Vec Hnm1Local, Vec Hab2Local) {
  checkSingleRank(grid.velocityDM());
  validateBoundaryConfig(grid, boundary);
  zeroVelocityLayout(grid, Hab2Local);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *hn = nullptr;
  const PetscScalar *hm = nullptr;
  PetscScalar *hab2 = nullptr;
  checkPetsc(VecGetArrayRead(HnLocal, &hn), "VecGetArrayRead(HnLocal)");
  try {
    checkPetsc(VecGetArrayRead(Hnm1Local, &hm), "VecGetArrayRead(Hnm1Local)");
    checkPetsc(VecGetArray(Hab2Local, &hab2), "VecGetArray(Hab2Local)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, hab2, face_i, j,
               1.5 * readU(dm, hn, face_i, j) -
                   0.5 * readU(dm, hm, face_i, j));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, hab2, i, face_j,
               1.5 * readV(dm, hn, i, face_j) -
                   0.5 * readV(dm, hm, i, face_j));
      }
    }
  } catch (...) {
    if (hab2 != nullptr) {
      VecRestoreArray(Hab2Local, &hab2);
    }
    if (hm != nullptr) {
      VecRestoreArrayRead(Hnm1Local, &hm);
    }
    VecRestoreArrayRead(HnLocal, &hn);
    throw;
  }
  checkPetsc(VecRestoreArray(Hab2Local, &hab2), "VecRestoreArray(Hab2Local)");
  checkPetsc(VecRestoreArrayRead(Hnm1Local, &hm), "VecRestoreArrayRead(Hnm1Local)");
  checkPetsc(VecRestoreArrayRead(HnLocal, &hn), "VecRestoreArrayRead(HnLocal)");
}

void computeAB2MomentumConvectionFromVelocities(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec unLocal, Vec unm1Local, Vec Hab2Local,
    MomentumConvectionScheme scheme) {
  computeAB2MomentumConvectionFromTimeLevels(
      grid, boundary, rhoCellLocal, unLocal, rhoCellLocal, unm1Local,
      Hab2Local, scheme);
}

void computeAB2MomentumConvectionFromTimeLevels(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoNCellLocal,
    Vec unLocal, Vec rhoNm1CellLocal, Vec unm1Local, Vec Hab2Local,
    MomentumConvectionScheme scheme) {
  checkSingleRank(grid.velocityDM());
  Vec Hn = grid.createVelocityLocal();
  Vec Hm = grid.createVelocityLocal();
  applyMomentumConvection(grid, boundary, rhoNCellLocal, unLocal, Hn, scheme);
  applyMomentumConvection(grid, boundary, rhoNm1CellLocal, unm1Local, Hm,
                          scheme);
  computeAB2MomentumConvection(grid, boundary, Hn, Hm, Hab2Local);
  checkPetsc(VecDestroy(&Hm), "VecDestroy(Hm)");
  checkPetsc(VecDestroy(&Hn), "VecDestroy(Hn)");
}

} // namespace ding2007
