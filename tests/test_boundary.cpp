#include "Boundary.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool nearlyEqual(PetscScalar a, PetscScalar b) {
  return std::abs(PetscRealPart(a - b)) < 1.0e-14;
}

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed");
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

PetscScalar readAt(DM dm, Vec vec, PetscInt i, PetscInt j,
                   DMStagStencilLocation location) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(vec, &values), "VecGetArrayRead");
  const PetscScalar value = values[localIndex(dm, i, j, location)];
  checkPetsc(VecRestoreArrayRead(vec, &values), "VecRestoreArrayRead");
  return value;
}

void writeAt(DM dm, Vec vec, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray");
  values[localIndex(dm, i, j, location)] = value;
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray");
}

PetscScalar readCell(DM dm, Vec vec, PetscInt i, PetscInt j) {
  return readAt(dm, vec, i, j, DMSTAG_ELEMENT);
}

PetscScalar readU(DM dm, Vec vec, PetscInt face_i, PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, vec, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, vec, face_i - 1, j, DMSTAG_RIGHT);
}

void writeU(DM dm, Vec vec, PetscInt face_i, PetscInt j, PetscScalar value) {
  if (face_i == 0) {
    writeAt(dm, vec, 0, j, DMSTAG_LEFT, value);
    return;
  }
  writeAt(dm, vec, face_i - 1, j, DMSTAG_RIGHT, value);
}

PetscScalar readV(DM dm, Vec vec, PetscInt i, PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, vec, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, vec, i, face_j - 1, DMSTAG_UP);
}

void writeV(DM dm, Vec vec, PetscInt i, PetscInt face_j, PetscScalar value) {
  if (face_j == 0) {
    writeAt(dm, vec, i, 0, DMSTAG_DOWN, value);
    return;
  }
  writeAt(dm, vec, i, face_j - 1, DMSTAG_UP, value);
}

ding2007::Grid makeGrid() {
  ding2007::GridConfig config;
  config.nx = 6;
  config.ny = 5;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.x_boundary = ding2007::BoundaryType::ZeroNormalGradient;
  config.y_boundary = ding2007::BoundaryType::ZeroNormalGradient;
  return ding2007::Grid(config);
}

void fillScalarInterior(const ding2007::Grid &grid, Vec vec) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(vec, &values), "VecGetArray");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      values[localIndex(dm, i, j, DMSTAG_ELEMENT)] =
          static_cast<PetscScalar>(100.0 + 10.0 * j + i);
    }
  }
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray");
}

void fillVelocityInterior(const ding2007::Grid &grid, Vec vec) {
  DM dm = grid.velocityDM();
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(dm, vec, face_i, j,
             static_cast<PetscScalar>(1000.0 + 10.0 * j + face_i));
    }
  }
  for (PetscInt face_j = 1; face_j < grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(dm, vec, i, face_j,
             static_cast<PetscScalar>(2000.0 + 10.0 * face_j + i));
    }
  }
}

ding2007::BoundaryConfig scalarConfig(ding2007::ScalarBCType type,
                                      PetscScalar g = 0.0) {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = type;
  boundary.scalarRight = type;
  boundary.scalarBottom = type;
  boundary.scalarTop = type;
  boundary.scalarDirichletLeft = g;
  boundary.scalarDirichletRight = g;
  boundary.scalarDirichletBottom = g;
  boundary.scalarDirichletTop = g;
  boundary.velocityLeft = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityRight = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  return boundary;
}

ding2007::BoundaryConfig velocityConfig(ding2007::VelocityBCType type) {
  ding2007::BoundaryConfig boundary = scalarConfig(ding2007::ScalarBCType::NeumannZero);
  boundary.velocityLeft = type;
  boundary.velocityRight = type;
  boundary.velocityBottom = type;
  boundary.velocityTop = type;
  return boundary;
}

void expect(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class F>
void expectThrows(F &&function, const char *message) {
  try {
    function();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(message);
}

void testWenoGhostWidthFailure() {
  expectThrows(
      [] {
        ding2007::GridConfig config;
        config.nx = 6;
        config.ny = 5;
        config.nghost = 2;
        ding2007::Grid grid(config);
        Vec scalar = grid.createScalarLocal();
        ding2007::fillPhaseGhostsForWENO(
            grid, scalarConfig(ding2007::ScalarBCType::NeumannZero), scalar);
        VecDestroy(&scalar);
      },
      "nghost < 3 did not fail clearly for WENO phase ghosts");
}

void testInconsistentPeriodicValidation() {
  ding2007::Grid grid = makeGrid();

  ding2007::BoundaryConfig scalar_x = scalarConfig(ding2007::ScalarBCType::NeumannZero);
  scalar_x.scalarLeft = ding2007::ScalarBCType::Periodic;
  scalar_x.scalarRight = ding2007::ScalarBCType::NeumannZero;
  expectThrows([&] { ding2007::validateBoundaryConfig(grid, scalar_x); },
               "inconsistent scalar x-periodic pair was accepted");

  ding2007::BoundaryConfig scalar_y = scalarConfig(ding2007::ScalarBCType::NeumannZero);
  scalar_y.scalarBottom = ding2007::ScalarBCType::Periodic;
  scalar_y.scalarTop = ding2007::ScalarBCType::NeumannZero;
  expectThrows([&] { ding2007::validateBoundaryConfig(grid, scalar_y); },
               "inconsistent scalar y-periodic pair was accepted");

  ding2007::BoundaryConfig velocity_x =
      velocityConfig(ding2007::VelocityBCType::FreeSlipNoPenetration);
  velocity_x.velocityLeft = ding2007::VelocityBCType::Periodic;
  velocity_x.velocityRight = ding2007::VelocityBCType::FreeSlipNoPenetration;
  expectThrows([&] { ding2007::validateBoundaryConfig(grid, velocity_x); },
               "inconsistent velocity x-periodic pair was accepted");

  ding2007::BoundaryConfig velocity_y =
      velocityConfig(ding2007::VelocityBCType::FreeSlipNoPenetration);
  velocity_y.velocityBottom = ding2007::VelocityBCType::Periodic;
  velocity_y.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  expectThrows([&] { ding2007::validateBoundaryConfig(grid, velocity_y); },
               "inconsistent velocity y-periodic pair was accepted");
}

void testConstantScalar() {
  ding2007::Grid grid = makeGrid();
  const PetscScalar constant = 3.25;
  const ding2007::ScalarBCType types[] = {
      ding2007::ScalarBCType::Periodic,
      ding2007::ScalarBCType::NeumannZero,
      ding2007::ScalarBCType::Dirichlet,
      ding2007::ScalarBCType::SymmetryEven};

  for (ding2007::ScalarBCType type : types) {
    Vec scalar = grid.createScalarLocal();
    checkPetsc(VecSet(scalar, constant), "VecSet");
    ding2007::fillScalarGhosts(grid, scalarConfig(type, constant), scalar);
    for (PetscInt j = -grid.config().nghost;
         j < grid.config().ny + grid.config().nghost; ++j) {
      for (PetscInt i = -grid.config().nghost;
           i < grid.config().nx + grid.config().nghost; ++i) {
        if (!nearlyEqual(readCell(grid.scalarDM(), scalar, i, j), constant)) {
          VecDestroy(&scalar);
          throw std::runtime_error("constant scalar ghost fill changed value");
        }
      }
    }
    VecDestroy(&scalar);
  }
}

void testPeriodicScalar() {
  ding2007::Grid grid = makeGrid();
  Vec scalar = grid.createScalarLocal();
  checkPetsc(VecSet(scalar, -1.0), "VecSet");
  fillScalarInterior(grid, scalar);
  ding2007::fillScalarGhosts(grid, scalarConfig(ding2007::ScalarBCType::Periodic),
                             scalar);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -1, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 1, j)),
           "periodic scalar left layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -2, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 2, j)),
           "periodic scalar left layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -3, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 3, j)),
           "periodic scalar left layer 3 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx, j),
                       readCell(grid.scalarDM(), scalar, 0, j)),
           "periodic scalar right layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 1, j),
                       readCell(grid.scalarDM(), scalar, 1, j)),
           "periodic scalar right layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 2, j),
                       readCell(grid.scalarDM(), scalar, 2, j)),
           "periodic scalar right layer 3 failed");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -1),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 1)),
           "periodic scalar bottom layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -2),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 2)),
           "periodic scalar bottom layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -3),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 3)),
           "periodic scalar bottom layer 3 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny),
                       readCell(grid.scalarDM(), scalar, i, 0)),
           "periodic scalar top layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny + 1),
                       readCell(grid.scalarDM(), scalar, i, 1)),
           "periodic scalar top layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny + 2),
                       readCell(grid.scalarDM(), scalar, i, 2)),
           "periodic scalar top layer 3 failed");
  }
  VecDestroy(&scalar);
}

void testScalarGhostCornersInitialized() {
  ding2007::Grid grid = makeGrid();
  Vec scalar = grid.createScalarLocal();
  checkPetsc(VecSet(scalar, -999.0), "VecSet");
  fillScalarInterior(grid, scalar);
  ding2007::fillScalarGhosts(grid,
                             scalarConfig(ding2007::ScalarBCType::NeumannZero),
                             scalar);

  for (PetscInt j_layer = 1; j_layer <= grid.config().nghost; ++j_layer) {
    for (PetscInt i_layer = 1; i_layer <= grid.config().nghost; ++i_layer) {
      const PetscInt il = -i_layer;
      const PetscInt ir = grid.config().nx - 1 + i_layer;
      const PetscInt jb = -j_layer;
      const PetscInt jt = grid.config().ny - 1 + j_layer;

      expect(!nearlyEqual(readCell(grid.scalarDM(), scalar, il, jb), -999.0),
             "bottom-left scalar ghost corner left undefined");
      expect(!nearlyEqual(readCell(grid.scalarDM(), scalar, ir, jb), -999.0),
             "bottom-right scalar ghost corner left undefined");
      expect(!nearlyEqual(readCell(grid.scalarDM(), scalar, il, jt), -999.0),
             "top-left scalar ghost corner left undefined");
      expect(!nearlyEqual(readCell(grid.scalarDM(), scalar, ir, jt), -999.0),
             "top-right scalar ghost corner left undefined");
    }
  }

  expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -1, -1),
                     readCell(grid.scalarDM(), scalar, 0, 0)),
         "bottom-left scalar ghost corner reflection is wrong");
  expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx,
                             grid.config().ny),
                     readCell(grid.scalarDM(), scalar, grid.config().nx - 1,
                              grid.config().ny - 1)),
         "top-right scalar ghost corner reflection is wrong");

  VecDestroy(&scalar);
}

PetscInt periodicWrapped(PetscInt index, PetscInt n) {
  PetscInt wrapped = index % n;
  if (wrapped < 0) {
    wrapped += n;
  }
  return wrapped;
}

void testPeriodicScalarGhostCornersInitialized() {
  ding2007::Grid grid = makeGrid();
  Vec scalar = grid.createScalarLocal();
  checkPetsc(VecSet(scalar, -999.0), "VecSet");
  fillScalarInterior(grid, scalar);
  ding2007::fillScalarGhosts(grid, scalarConfig(ding2007::ScalarBCType::Periodic),
                             scalar);

  for (PetscInt j = -grid.config().nghost;
       j < grid.config().ny + grid.config().nghost; ++j) {
    for (PetscInt i = -grid.config().nghost;
         i < grid.config().nx + grid.config().nghost; ++i) {
      if (i >= 0 && i < grid.config().nx && j >= 0 && j < grid.config().ny) {
        continue;
      }
      const PetscInt source_i = periodicWrapped(i, grid.config().nx);
      const PetscInt source_j = periodicWrapped(j, grid.config().ny);
      expect(!nearlyEqual(readCell(grid.scalarDM(), scalar, i, j), -999.0),
             "periodic scalar ghost value left undefined");
      expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, j),
                         readCell(grid.scalarDM(), scalar, source_i, source_j)),
             "periodic scalar ghost corner/wrap value is wrong");
    }
  }

  VecDestroy(&scalar);
}

void checkEvenScalar(ding2007::ScalarBCType type, const char *label) {
  ding2007::Grid grid = makeGrid();
  Vec scalar = grid.createScalarLocal();
  checkPetsc(VecSet(scalar, -1.0), "VecSet");
  fillScalarInterior(grid, scalar);
  ding2007::fillPhaseGhostsForWENO(grid, scalarConfig(type), scalar);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -1, j),
                       readCell(grid.scalarDM(), scalar, 0, j)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -2, j),
                       readCell(grid.scalarDM(), scalar, 1, j)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -3, j),
                       readCell(grid.scalarDM(), scalar, 2, j)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 1, j)),
           label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 1, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 2, j)),
           label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 2, j),
                       readCell(grid.scalarDM(), scalar, grid.config().nx - 3, j)),
           label);
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -1),
                       readCell(grid.scalarDM(), scalar, i, 0)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -2),
                       readCell(grid.scalarDM(), scalar, i, 1)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -3),
                       readCell(grid.scalarDM(), scalar, i, 2)), label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 1)),
           label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny + 1),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 2)),
           label);
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, grid.config().ny + 2),
                       readCell(grid.scalarDM(), scalar, i, grid.config().ny - 3)),
           label);
  }
  VecDestroy(&scalar);
}

void testDirichletScalar() {
  ding2007::Grid grid = makeGrid();
  Vec scalar = grid.createScalarLocal();
  checkPetsc(VecSet(scalar, -1.0), "VecSet");
  fillScalarInterior(grid, scalar);

  ding2007::BoundaryConfig boundary = scalarConfig(ding2007::ScalarBCType::Dirichlet);
  boundary.scalarDirichletLeft = 2.0;
  boundary.scalarDirichletRight = -1.0;
  boundary.scalarDirichletBottom = 4.0;
  boundary.scalarDirichletTop = 5.0;
  ding2007::fillScalarGhosts(grid, boundary, scalar);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -1, j),
                       4.0 - readCell(grid.scalarDM(), scalar, 0, j)),
           "Dirichlet left layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -2, j),
                       4.0 - readCell(grid.scalarDM(), scalar, 1, j)),
           "Dirichlet left layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, -3, j),
                       4.0 - readCell(grid.scalarDM(), scalar, 2, j)),
           "Dirichlet left layer 3 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx, j),
                       -2.0 -
                           readCell(grid.scalarDM(), scalar, grid.config().nx - 1, j)),
           "Dirichlet right layer 1 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 1, j),
                       -2.0 -
                           readCell(grid.scalarDM(), scalar, grid.config().nx - 2, j)),
           "Dirichlet right layer 2 failed");
    expect(nearlyEqual(readCell(grid.scalarDM(), scalar, grid.config().nx + 2, j),
                       -2.0 -
                           readCell(grid.scalarDM(), scalar, grid.config().nx - 3, j)),
           "Dirichlet right layer 3 failed");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    for (PetscInt layer = 0; layer < grid.config().nghost; ++layer) {
      expect(nearlyEqual(readCell(grid.scalarDM(), scalar, i, -1 - layer),
                         8.0 - readCell(grid.scalarDM(), scalar, i, layer)),
             "Dirichlet bottom layer failed");
      expect(nearlyEqual(
                 readCell(grid.scalarDM(), scalar, i, grid.config().ny + layer),
                 10.0 -
                     readCell(grid.scalarDM(), scalar, i,
                              grid.config().ny - 1 - layer)),
             "Dirichlet top layer failed");
    }
  }
  VecDestroy(&scalar);
}

void testChemicalPotentialNeumann() {
  ding2007::Grid grid = makeGrid();
  Vec mu = grid.createScalarLocal();
  checkPetsc(VecSet(mu, -1.0), "VecSet");
  fillScalarInterior(grid, mu);
  ding2007::BoundaryConfig boundary = scalarConfig(ding2007::ScalarBCType::Dirichlet);
  boundary.scalarDirichletLeft = 7.0;
  boundary.scalarDirichletRight = -4.0;
  boundary.scalarDirichletBottom = 3.0;
  boundary.scalarDirichletTop = -8.0;
  ding2007::fillChemicalPotentialGhosts(grid, boundary, mu);
  expect(nearlyEqual(readCell(grid.scalarDM(), mu, -1, 0),
                     readCell(grid.scalarDM(), mu, 0, 0)),
         "chemical potential left no-flux ghost failed");
  expect(nearlyEqual(readCell(grid.scalarDM(), mu, grid.config().nx, 0),
                     readCell(grid.scalarDM(), mu, grid.config().nx - 1, 0)),
         "chemical potential right no-flux ghost failed");
  expect(nearlyEqual(readCell(grid.scalarDM(), mu, 0, -1),
                     readCell(grid.scalarDM(), mu, 0, 0)),
         "chemical potential bottom no-flux ghost failed");
  expect(nearlyEqual(readCell(grid.scalarDM(), mu, 0, grid.config().ny),
                     readCell(grid.scalarDM(), mu, 0, grid.config().ny - 1)),
         "chemical potential top no-flux ghost failed");
  VecDestroy(&mu);
}

void testVelocityPeriodic() {
  ding2007::Grid grid = makeGrid();
  Vec velocity = grid.createVelocityLocal();
  fillVelocityInterior(grid, velocity);
  ding2007::BoundaryConfig boundary = velocityConfig(ding2007::VelocityBCType::Periodic);
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.scalarBottom = ding2007::ScalarBCType::Periodic;
  boundary.scalarTop = ding2007::ScalarBCType::Periodic;
  ding2007::applyVelocityBoundary(grid, boundary, velocity);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, -1, j),
                       readU(grid.velocityDM(), velocity, grid.config().nx - 1, j)),
           "periodic u left ghost failed");
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, grid.config().nx, j),
                       readU(grid.velocityDM(), velocity, 0, j)),
           "periodic u endpoint failed");
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, grid.config().nx + 1, j),
                       readU(grid.velocityDM(), velocity, 1, j)),
           "periodic u right ghost failed");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, -1),
                       readV(grid.velocityDM(), velocity, i, grid.config().ny - 1)),
           "periodic v bottom ghost failed");
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, grid.config().ny),
                       readV(grid.velocityDM(), velocity, i, 0)),
           "periodic v endpoint failed");
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, grid.config().ny + 1),
                       readV(grid.velocityDM(), velocity, i, 1)),
           "periodic v top ghost failed");
  }
  VecDestroy(&velocity);
}

void checkVelocityWall(ding2007::VelocityBCType type, bool tangential_even,
                       const char *label) {
  ding2007::Grid grid = makeGrid();
  Vec velocity = grid.createVelocityLocal();
  fillVelocityInterior(grid, velocity);
  ding2007::applyVelocityBoundary(grid, velocityConfig(type), velocity);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, 0, j), 0.0), label);
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, grid.config().nx, j),
                       0.0),
           label);
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, -1, j),
                       -readU(grid.velocityDM(), velocity, 1, j)),
           label);
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, grid.config().nx + 1, j),
                       -readU(grid.velocityDM(), velocity, grid.config().nx - 1, j)),
           label);
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    const PetscScalar sign = tangential_even ? 1.0 : -1.0;
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, -1, face_j),
                       sign * readV(grid.velocityDM(), velocity, 0, face_j)),
           label);
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, grid.config().nx, face_j),
                       sign *
                           readV(grid.velocityDM(), velocity, grid.config().nx - 1,
                                 face_j)),
           label);
  }

  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, 0), 0.0), label);
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, grid.config().ny),
                       0.0),
           label);
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, -1),
                       -readV(grid.velocityDM(), velocity, i, 1)),
           label);
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, grid.config().ny + 1),
                       -readV(grid.velocityDM(), velocity, i, grid.config().ny - 1)),
           label);
  }
  for (PetscInt face_i = 1; face_i < grid.config().nx; ++face_i) {
    const PetscScalar sign = tangential_even ? 1.0 : -1.0;
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, face_i, -1),
                       sign * readU(grid.velocityDM(), velocity, face_i, 0)),
           label);
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, face_i, grid.config().ny),
                       sign *
                           readU(grid.velocityDM(), velocity, face_i,
                                 grid.config().ny - 1)),
           label);
  }

  VecDestroy(&velocity);
}

void testMovingCouetteWallGhosts() {
  ding2007::Grid grid = makeGrid();
  Vec velocity = grid.createVelocityLocal();
  fillVelocityInterior(grid, velocity);
  ding2007::BoundaryConfig boundary =
      velocityConfig(ding2007::VelocityBCType::FreeSlipNoPenetration);
  boundary.velocityBottom = ding2007::VelocityBCType::NoSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::NoSlipNoPenetration;
  boundary.wallVelocityUBottom = -0.5;
  boundary.wallVelocityUTop = 0.5;

  ding2007::applyVelocityBoundary(grid, boundary, velocity);

  for (PetscInt face_i = 1; face_i < grid.config().nx; ++face_i) {
    expect(nearlyEqual(readU(grid.velocityDM(), velocity, face_i, -1),
                       -1.0 - readU(grid.velocityDM(), velocity, face_i, 0)),
           "moving bottom wall u ghost failed");
    expect(nearlyEqual(
               readU(grid.velocityDM(), velocity, face_i, grid.config().ny),
               1.0 - readU(grid.velocityDM(), velocity, face_i,
                            grid.config().ny - 1)),
           "moving top wall u ghost failed");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, 0), 0.0),
           "moving bottom wall normal velocity failed");
    expect(nearlyEqual(readV(grid.velocityDM(), velocity, i, grid.config().ny),
                       0.0),
           "moving top wall normal velocity failed");
  }

  VecDestroy(&velocity);
}

void testWallPhaseFlux() {
  ding2007::Grid grid = makeGrid();
  Vec fluxX = grid.createVelocityLocal();
  Vec fluxY = grid.createVelocityLocal();
  checkPetsc(VecSet(fluxX, 9.0), "VecSet");
  checkPetsc(VecSet(fluxY, 8.0), "VecSet");

  ding2007::BoundaryConfig boundary =
      velocityConfig(ding2007::VelocityBCType::FreeSlipNoPenetration);
  ding2007::imposeNoPenetrationPhaseFlux(grid, boundary, fluxX, fluxY);

  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    expect(nearlyEqual(readU(grid.velocityDM(), fluxX, 0, j), 0.0),
           "left wall phase flux is not zero");
    expect(nearlyEqual(readU(grid.velocityDM(), fluxX, grid.config().nx, j), 0.0),
           "right wall phase flux is not zero");
  }
  for (PetscInt i = 0; i < grid.config().nx; ++i) {
    expect(nearlyEqual(readV(grid.velocityDM(), fluxY, i, 0), 0.0),
           "bottom wall phase flux is not zero");
    expect(nearlyEqual(readV(grid.velocityDM(), fluxY, i, grid.config().ny), 0.0),
           "top wall phase flux is not zero");
  }
  expect(nearlyEqual(ding2007::noPenetrationPhaseNormalFlux(
                         ding2007::BoundarySide::Left, 3.0, 0.5),
                     0.0),
         "scalar no-penetration flux helper failed");

  VecDestroy(&fluxY);
  VecDestroy(&fluxX);
}

void runTests() {
  int mpi_size = 0;
  if (MPI_Comm_size(PETSC_COMM_WORLD, &mpi_size) != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_size failed");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("test_boundary must be run with exactly one MPI rank");
  }

  testWenoGhostWidthFailure();
  testInconsistentPeriodicValidation();
  testConstantScalar();
  testPeriodicScalar();
  testScalarGhostCornersInitialized();
  testPeriodicScalarGhostCornersInitialized();
  checkEvenScalar(ding2007::ScalarBCType::NeumannZero,
                  "ScalarNeumannZero even reflection failed");
  testDirichletScalar();
  checkEvenScalar(ding2007::ScalarBCType::SymmetryEven,
                  "SymmetryEven scalar reflection failed");
  testChemicalPotentialNeumann();
  testVelocityPeriodic();
  checkVelocityWall(ding2007::VelocityBCType::FreeSlipNoPenetration, true,
                    "free-slip/no-penetration velocity failed");
  checkVelocityWall(ding2007::VelocityBCType::NoSlipNoPenetration, false,
                    "no-slip/no-penetration velocity failed");
  checkVelocityWall(ding2007::VelocityBCType::SymmetryAxis, true,
                    "symmetry-axis velocity failed");
  testMovingCouetteWallGhosts();
  testWallPhaseFlux();
}

} // namespace

int main(int argc, char **argv) {
  PetscErrorCode ierr = PetscInitialize(&argc, &argv, nullptr, nullptr);
  if (ierr != PETSC_SUCCESS) {
    return static_cast<int>(ierr);
  }

  int status = 0;
  try {
    runTests();
  } catch (const std::exception &ex) {
    std::cerr << "test_boundary exception: " << ex.what() << '\n';
    status = 1;
  }

  ierr = PetscFinalize();
  if (status != 0) {
    return status;
  }
  return static_cast<int>(ierr);
}
