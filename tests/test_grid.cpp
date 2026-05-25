#include "Grid.hpp"

#include <cmath>
#include <exception>
#include <iostream>

namespace {

int fail(const char *message) {
  std::cerr << "test_grid failure: " << message << '\n';
  return 1;
}

bool nearlyEqual(PetscReal a, PetscReal b) {
  return std::abs(a - b) < 1.0e-14;
}

bool locationDofEquals(DM dm, DMStagStencilLocation location, PetscInt expected) {
  PetscInt dof = -1;
  if (DMStagGetLocationDOF(dm, location, &dof) != PETSC_SUCCESS) {
    return false;
  }
  return dof == expected;
}

} // namespace

int main(int argc, char **argv) {
  PetscErrorCode ierr = PetscInitialize(&argc, &argv, nullptr, nullptr);
  if (ierr != PETSC_SUCCESS) {
    return static_cast<int>(ierr);
  }

  try {
    int mpi_size = 0;
    if (MPI_Comm_size(PETSC_COMM_WORLD, &mpi_size) != MPI_SUCCESS) {
      PetscFinalize();
      return fail("MPI_Comm_size failed");
    }
    if (mpi_size != 1) {
      PetscFinalize();
      return fail("test_grid must be run with exactly one MPI rank");
    }

    ding2007::GridConfig config;
    config.nx = 12;
    config.ny = 8;
    config.Lx = 3.0;
    config.Ly = 2.0;

    ding2007::Grid grid(config);
    const ding2007::GridConfig &actual = grid.config();

    if (actual.nx != 12 || actual.ny != 8) {
      PetscFinalize();
      return fail("stored grid dimensions are wrong");
    }
    if (!nearlyEqual(actual.dx, 0.25) || !nearlyEqual(actual.dy, 0.25)) {
      PetscFinalize();
      return fail("computed grid spacing is wrong");
    }
    if (actual.nghost < 3) {
      PetscFinalize();
      return fail("ghost width is less than WENO5 requirement");
    }

    if (!locationDofEquals(grid.scalarDM(), DMSTAG_ELEMENT, 1) ||
        !locationDofEquals(grid.scalarDM(), DMSTAG_LEFT, 0) ||
        !locationDofEquals(grid.scalarDM(), DMSTAG_RIGHT, 0) ||
        !locationDofEquals(grid.scalarDM(), DMSTAG_DOWN, 0) ||
        !locationDofEquals(grid.scalarDM(), DMSTAG_UP, 0) ||
        !locationDofEquals(grid.scalarDM(), DMSTAG_DOWN_LEFT, 0)) {
      PetscFinalize();
      return fail("scalar DM is not cell-centered-only");
    }

    if (!locationDofEquals(grid.velocityDM(), DMSTAG_ELEMENT, 0) ||
        !locationDofEquals(grid.velocityDM(), DMSTAG_LEFT, 1) ||
        !locationDofEquals(grid.velocityDM(), DMSTAG_RIGHT, 1) ||
        !locationDofEquals(grid.velocityDM(), DMSTAG_DOWN, 1) ||
        !locationDofEquals(grid.velocityDM(), DMSTAG_UP, 1) ||
        !locationDofEquals(grid.velocityDM(), DMSTAG_DOWN_LEFT, 0)) {
      PetscFinalize();
      return fail("velocity DM is not face-centered-only");
    }

    Vec scalar_global = grid.createScalarGlobal();
    Vec scalar_local = grid.createScalarLocal();
    Vec velocity_global = grid.createVelocityGlobal();
    Vec velocity_local = grid.createVelocityLocal();

    if (!scalar_global || !scalar_local || !velocity_global || !velocity_local) {
      PetscFinalize();
      return fail("one or more Vec handles were null");
    }

    VecDestroy(&velocity_local);
    VecDestroy(&velocity_global);
    VecDestroy(&scalar_local);
    VecDestroy(&scalar_global);
  } catch (const std::exception &ex) {
    std::cerr << "test_grid exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
