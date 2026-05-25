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
    throw std::runtime_error("MPI_Comm_size failed during boundary validation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error(
        "Boundary infrastructure is currently single-core only");
  }
}

bool isVertical(BoundarySide side) {
  return side == BoundarySide::Left || side == BoundarySide::Right;
}

bool isPeriodicPair(ScalarBCType a, ScalarBCType b) {
  return a == ScalarBCType::Periodic && b == ScalarBCType::Periodic;
}

bool hasOnePeriodic(ScalarBCType a, ScalarBCType b) {
  return (a == ScalarBCType::Periodic) != (b == ScalarBCType::Periodic);
}

bool isPeriodicPair(VelocityBCType a, VelocityBCType b) {
  return a == VelocityBCType::Periodic && b == VelocityBCType::Periodic;
}

bool hasOnePeriodic(VelocityBCType a, VelocityBCType b) {
  return (a == VelocityBCType::Periodic) != (b == VelocityBCType::Periodic);
}

ScalarBCType scalarType(const BoundaryConfig &boundary, BoundarySide side) {
  switch (side) {
  case BoundarySide::Left:
    return boundary.scalarLeft;
  case BoundarySide::Right:
    return boundary.scalarRight;
  case BoundarySide::Bottom:
    return boundary.scalarBottom;
  case BoundarySide::Top:
    return boundary.scalarTop;
  }
  throw std::invalid_argument("Unknown scalar boundary side");
}

VelocityBCType velocityType(const BoundaryConfig &boundary, BoundarySide side) {
  switch (side) {
  case BoundarySide::Left:
    return boundary.velocityLeft;
  case BoundarySide::Right:
    return boundary.velocityRight;
  case BoundarySide::Bottom:
    return boundary.velocityBottom;
  case BoundarySide::Top:
    return boundary.velocityTop;
  }
  throw std::invalid_argument("Unknown velocity boundary side");
}

PetscScalar scalarDirichletValue(const BoundaryConfig &boundary,
                                 BoundarySide side) {
  switch (side) {
  case BoundarySide::Left:
    return boundary.scalarDirichletLeft;
  case BoundarySide::Right:
    return boundary.scalarDirichletRight;
  case BoundarySide::Bottom:
    return boundary.scalarDirichletBottom;
  case BoundarySide::Top:
    return boundary.scalarDirichletTop;
  }
  throw std::invalid_argument("Unknown scalar boundary side");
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

PetscScalar scalarGhostValue(ScalarBCType type, PetscScalar dirichlet_value,
                             PetscScalar interior_value) {
  switch (type) {
  case ScalarBCType::Periodic:
  case ScalarBCType::NeumannZero:
  case ScalarBCType::SymmetryEven:
    return interior_value;
  case ScalarBCType::Dirichlet:
    return 2.0 * dirichlet_value - interior_value;
  }
  throw std::invalid_argument("Unknown scalar boundary type");
}

void fillScalarXSide(DM dm, PetscScalar *values, PetscInt nx, PetscInt ny,
                     PetscInt nghost, const BoundaryConfig &boundary,
                     BoundarySide side) {
  const bool left = side == BoundarySide::Left;
  const ScalarBCType type = scalarType(boundary, side);
  const PetscScalar g = scalarDirichletValue(boundary, side);

  for (PetscInt layer = 0; layer < nghost; ++layer) {
    const PetscInt ghost_i = left ? -1 - layer : nx + layer;
    PetscInt interior_i = 0;
    if (type == ScalarBCType::Periodic) {
      interior_i = left ? nx - 1 - layer : layer;
    } else {
      interior_i = left ? layer : nx - 1 - layer;
    }

    for (PetscInt j = 0; j < ny; ++j) {
      const PetscScalar interior = readCell(dm, values, interior_i, j);
      writeCell(dm, values, ghost_i, j, scalarGhostValue(type, g, interior));
    }
  }
}

void fillScalarYSide(DM dm, PetscScalar *values, PetscInt nx, PetscInt ny,
                     PetscInt nghost, const BoundaryConfig &boundary,
                     BoundarySide side) {
  const bool bottom = side == BoundarySide::Bottom;
  const ScalarBCType type = scalarType(boundary, side);
  const PetscScalar g = scalarDirichletValue(boundary, side);

  for (PetscInt layer = 0; layer < nghost; ++layer) {
    const PetscInt ghost_j = bottom ? -1 - layer : ny + layer;
    PetscInt interior_j = 0;
    if (type == ScalarBCType::Periodic) {
      interior_j = bottom ? ny - 1 - layer : layer;
    } else {
      interior_j = bottom ? layer : ny - 1 - layer;
    }

    for (PetscInt i = -nghost; i < nx + nghost; ++i) {
      const PetscScalar interior = readCell(dm, values, i, interior_j);
      writeCell(dm, values, i, ghost_j, scalarGhostValue(type, g, interior));
    }
  }
}

bool noPenetration(VelocityBCType type) {
  return type == VelocityBCType::FreeSlipNoPenetration ||
         type == VelocityBCType::NoSlipNoPenetration ||
         type == VelocityBCType::SymmetryAxis;
}

PetscScalar tangentialGhostValue(VelocityBCType type,
                                 PetscScalar wall_tangential_velocity,
                                 PetscScalar interior_value) {
  switch (type) {
  case VelocityBCType::Periodic:
  case VelocityBCType::FreeSlipNoPenetration:
  case VelocityBCType::SymmetryAxis:
    return interior_value;
  case VelocityBCType::NoSlipNoPenetration:
    return 2.0 * wall_tangential_velocity - interior_value;
  }
  throw std::invalid_argument("Unknown velocity boundary type");
}

PetscScalar wallTangentialVelocity(const BoundaryConfig &boundary,
                                   BoundarySide side) {
  switch (side) {
  case BoundarySide::Left:
    return boundary.wallVelocityVLeft != 0.0 ? boundary.wallVelocityVLeft
                                             : boundary.wallVelocityV;
  case BoundarySide::Right:
    return boundary.wallVelocityVRight != 0.0 ? boundary.wallVelocityVRight
                                              : boundary.wallVelocityV;
  case BoundarySide::Bottom:
    return boundary.wallVelocityUBottom != 0.0 ? boundary.wallVelocityUBottom
                                               : boundary.wallVelocityU;
  case BoundarySide::Top:
    return boundary.wallVelocityUTop != 0.0 ? boundary.wallVelocityUTop
                                            : boundary.wallVelocityU;
  }
  throw std::invalid_argument("Unknown velocity boundary side");
}

void applyVelocityXSide(DM dm, PetscScalar *values, PetscInt nx, PetscInt ny,
                        PetscInt nghost, const BoundaryConfig &boundary,
                        BoundarySide side) {
  const bool left = side == BoundarySide::Left;
  const VelocityBCType type = velocityType(boundary, side);
  const PetscScalar wall_tangent = wallTangentialVelocity(boundary, side);

  if (type == VelocityBCType::Periodic) {
    for (PetscInt layer = 0; layer < nghost; ++layer) {
      const PetscInt left_u_ghost = -1 - layer;
      const PetscInt right_u_ghost = nx + 1 + layer;
      const PetscInt left_v_ghost = -1 - layer;
      const PetscInt right_v_ghost = nx + layer;
      for (PetscInt j = 0; j < ny; ++j) {
        writeU(dm, values, left_u_ghost, j, readU(dm, values, nx - 1 - layer, j));
        if (layer + 1 < nghost) {
          writeU(dm, values, right_u_ghost, j, readU(dm, values, 1 + layer, j));
        }
      }
      for (PetscInt face_j = 0; face_j <= ny; ++face_j) {
        writeV(dm, values, left_v_ghost, face_j,
               readV(dm, values, nx - 1 - layer, face_j));
        writeV(dm, values, right_v_ghost, face_j,
               readV(dm, values, layer, face_j));
      }
    }
    for (PetscInt j = 0; j < ny; ++j) {
      writeU(dm, values, nx, j, readU(dm, values, 0, j));
    }
    return;
  }

  const PetscInt wall_face = left ? 0 : nx;
  for (PetscInt j = 0; j < ny; ++j) {
    writeU(dm, values, wall_face, j, 0.0);
  }

  for (PetscInt layer = 0; layer < nghost; ++layer) {
    const PetscInt normal_ghost = left ? -1 - layer : nx + 1 + layer;
    const PetscInt normal_inside = left ? 1 + layer : nx - 1 - layer;
    const PetscInt tangent_ghost = left ? -1 - layer : nx + layer;
    const PetscInt tangent_inside = left ? layer : nx - 1 - layer;

    if (left || layer + 1 < nghost) {
      for (PetscInt j = 0; j < ny; ++j) {
        writeU(dm, values, normal_ghost, j,
               -readU(dm, values, normal_inside, j));
      }
    }
    for (PetscInt face_j = 0; face_j <= ny; ++face_j) {
      const PetscScalar interior = readV(dm, values, tangent_inside, face_j);
      writeV(dm, values, tangent_ghost, face_j,
             tangentialGhostValue(type, wall_tangent, interior));
    }
  }
}

void applyVelocityYSide(DM dm, PetscScalar *values, PetscInt nx, PetscInt ny,
                        PetscInt nghost, const BoundaryConfig &boundary,
                        BoundarySide side) {
  const bool bottom = side == BoundarySide::Bottom;
  const VelocityBCType type = velocityType(boundary, side);
  const PetscScalar wall_tangent = wallTangentialVelocity(boundary, side);

  if (type == VelocityBCType::Periodic) {
    for (PetscInt layer = 0; layer < nghost; ++layer) {
      const PetscInt bottom_v_ghost = -1 - layer;
      const PetscInt top_v_ghost = ny + 1 + layer;
      const PetscInt bottom_u_ghost = -1 - layer;
      const PetscInt top_u_ghost = ny + layer;
      for (PetscInt i = 0; i < nx; ++i) {
        writeV(dm, values, i, bottom_v_ghost,
               readV(dm, values, i, ny - 1 - layer));
        if (layer + 1 < nghost) {
          writeV(dm, values, i, top_v_ghost, readV(dm, values, i, 1 + layer));
        }
      }
      for (PetscInt face_i = 0; face_i <= nx; ++face_i) {
        writeU(dm, values, face_i, bottom_u_ghost,
               readU(dm, values, face_i, ny - 1 - layer));
        writeU(dm, values, face_i, top_u_ghost,
               readU(dm, values, face_i, layer));
      }
    }
    for (PetscInt i = 0; i < nx; ++i) {
      writeV(dm, values, i, ny, readV(dm, values, i, 0));
    }
    return;
  }

  const PetscInt wall_face = bottom ? 0 : ny;
  for (PetscInt i = 0; i < nx; ++i) {
    writeV(dm, values, i, wall_face, 0.0);
  }

  for (PetscInt layer = 0; layer < nghost; ++layer) {
    const PetscInt normal_ghost = bottom ? -1 - layer : ny + 1 + layer;
    const PetscInt normal_inside = bottom ? 1 + layer : ny - 1 - layer;
    const PetscInt tangent_ghost = bottom ? -1 - layer : ny + layer;
    const PetscInt tangent_inside = bottom ? layer : ny - 1 - layer;

    if (bottom || layer + 1 < nghost) {
      for (PetscInt i = 0; i < nx; ++i) {
        writeV(dm, values, i, normal_ghost,
               -readV(dm, values, i, normal_inside));
      }
    }
    for (PetscInt face_i = 0; face_i <= nx; ++face_i) {
      const PetscScalar interior = readU(dm, values, face_i, tangent_inside);
      writeU(dm, values, face_i, tangent_ghost,
             tangentialGhostValue(type, wall_tangent, interior));
    }
  }
}

} // namespace

void validateBoundaryConfig(const Grid &grid, const BoundaryConfig &boundary) {
  checkSingleRank(grid.scalarDM());

  const GridConfig &config = grid.config();
  if (config.nghost < 3) {
    throw std::runtime_error(
        "PETSc error: boundary infrastructure requires nghost >= 3 for WENO5");
  }

  if (hasOnePeriodic(boundary.scalarLeft, boundary.scalarRight)) {
    throw std::invalid_argument(
        "Scalar x-periodic boundaries must be specified as a left/right pair");
  }
  if (hasOnePeriodic(boundary.scalarBottom, boundary.scalarTop)) {
    throw std::invalid_argument(
        "Scalar y-periodic boundaries must be specified as a bottom/top pair");
  }
  if (hasOnePeriodic(boundary.velocityLeft, boundary.velocityRight)) {
    throw std::invalid_argument(
        "Velocity x-periodic boundaries must be specified as a left/right pair");
  }
  if (hasOnePeriodic(boundary.velocityBottom, boundary.velocityTop)) {
    throw std::invalid_argument(
        "Velocity y-periodic boundaries must be specified as a bottom/top pair");
  }

  PetscInt scalar_element_dof = 0;
  checkPetsc(DMStagGetLocationDOF(grid.scalarDM(), DMSTAG_ELEMENT,
                                  &scalar_element_dof),
             "DMStagGetLocationDOF(scalar element)");
  if (scalar_element_dof != 1) {
    throw std::invalid_argument("Scalar boundary fill requires one element dof");
  }

  PetscInt velocity_edge_dof = 0;
  checkPetsc(DMStagGetLocationDOF(grid.velocityDM(), DMSTAG_LEFT,
                                  &velocity_edge_dof),
             "DMStagGetLocationDOF(velocity edge)");
  if (velocity_edge_dof != 1) {
    throw std::invalid_argument("Velocity boundary fill requires one edge dof");
  }
}

void fillScalarGhosts(const Grid &grid, const BoundaryConfig &boundary,
                      Vec scalarLocal) {
  validateBoundaryConfig(grid, boundary);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(scalarLocal, &values), "VecGetArray(scalarLocal)");

  try {
    fillScalarXSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                    BoundarySide::Left);
    fillScalarXSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                    BoundarySide::Right);
    fillScalarYSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                    BoundarySide::Bottom);
    fillScalarYSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                    BoundarySide::Top);
  } catch (...) {
    VecRestoreArray(scalarLocal, &values);
    throw;
  }

  checkPetsc(VecRestoreArray(scalarLocal, &values),
             "VecRestoreArray(scalarLocal)");
}

void fillPhaseGhostsForWENO(const Grid &grid, const BoundaryConfig &boundary,
                            Vec CLocal) {
  if (grid.config().nghost < 3) {
    throw std::runtime_error(
        "PETSc error: fillPhaseGhostsForWENO requires at least 3 ghost cells");
  }
  fillScalarGhosts(grid, boundary, CLocal);
}

void fillChemicalPotentialGhosts(const Grid &grid,
                                 const BoundaryConfig &boundary, Vec muLocal) {
  BoundaryConfig mu_boundary = boundary;
  mu_boundary.scalarLeft =
      boundary.scalarLeft == ScalarBCType::Periodic ? ScalarBCType::Periodic
                                                    : ScalarBCType::NeumannZero;
  mu_boundary.scalarRight =
      boundary.scalarRight == ScalarBCType::Periodic ? ScalarBCType::Periodic
                                                     : ScalarBCType::NeumannZero;
  mu_boundary.scalarBottom =
      boundary.scalarBottom == ScalarBCType::Periodic ? ScalarBCType::Periodic
                                                      : ScalarBCType::NeumannZero;
  mu_boundary.scalarTop =
      boundary.scalarTop == ScalarBCType::Periodic ? ScalarBCType::Periodic
                                                   : ScalarBCType::NeumannZero;
  fillScalarGhosts(grid, mu_boundary, muLocal);
}

void applyVelocityBoundary(const Grid &grid, const BoundaryConfig &boundary,
                           Vec velocityLocal) {
  validateBoundaryConfig(grid, boundary);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(velocityLocal, &values), "VecGetArray(velocityLocal)");

  try {
    applyVelocityXSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                       BoundarySide::Left);
    applyVelocityXSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                       BoundarySide::Right);
    applyVelocityYSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                       BoundarySide::Bottom);
    applyVelocityYSide(dm, values, config.nx, config.ny, config.nghost, boundary,
                       BoundarySide::Top);
  } catch (...) {
    VecRestoreArray(velocityLocal, &values);
    throw;
  }

  checkPetsc(VecRestoreArray(velocityLocal, &values),
             "VecRestoreArray(velocityLocal)");
}

void imposeNoPenetrationPhaseFlux(const Grid &grid,
                                  const BoundaryConfig &boundary, Vec fluxX,
                                  Vec fluxY) {
  validateBoundaryConfig(grid, boundary);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  PetscScalar *fx = nullptr;
  PetscScalar *fy = nullptr;
  checkPetsc(VecGetArray(fluxX, &fx), "VecGetArray(fluxX)");
  try {
    checkPetsc(VecGetArray(fluxY, &fy), "VecGetArray(fluxY)");
  } catch (...) {
    VecRestoreArray(fluxX, &fx);
    throw;
  }

  try {
    if (noPenetration(boundary.velocityLeft)) {
      for (PetscInt j = 0; j < config.ny; ++j) {
        writeU(dm, fx, 0, j, 0.0);
      }
    }
    if (noPenetration(boundary.velocityRight)) {
      for (PetscInt j = 0; j < config.ny; ++j) {
        writeU(dm, fx, config.nx, j, 0.0);
      }
    }
    if (noPenetration(boundary.velocityBottom)) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, fy, i, 0, 0.0);
      }
    }
    if (noPenetration(boundary.velocityTop)) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, fy, i, config.ny, 0.0);
      }
    }
  } catch (...) {
    VecRestoreArray(fluxY, &fy);
    VecRestoreArray(fluxX, &fx);
    throw;
  }

  checkPetsc(VecRestoreArray(fluxY, &fy), "VecRestoreArray(fluxY)");
  checkPetsc(VecRestoreArray(fluxX, &fx), "VecRestoreArray(fluxX)");
}

PetscScalar noPenetrationPhaseNormalFlux(BoundarySide,
                                         PetscScalar,
                                         PetscScalar) {
  return 0.0;
}

} // namespace ding2007
