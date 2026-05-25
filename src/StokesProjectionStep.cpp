#include "StokesProjectionStep.hpp"

#include "MaterialProperties.hpp"
#include "Operators.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ding2007 {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedSeconds(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double>(stop - start).count();
}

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
    throw std::runtime_error("MPI_Comm_size failed during Stokes-projection step");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Stokes-projection step is currently single-core only");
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

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i, PetscInt j) {
  return readAt(dm, values, i, j, DMSTAG_ELEMENT);
}

PetscScalar readU(DM dm, const PetscScalar *values, PetscInt face_i,
                  PetscInt j) {
  if (face_i == 0) {
    return readAt(dm, values, 0, j, DMSTAG_LEFT);
  }
  return readAt(dm, values, face_i - 1, j, DMSTAG_RIGHT);
}

PetscScalar readV(DM dm, const PetscScalar *values, PetscInt i,
                  PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, values, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, values, i, face_j - 1, DMSTAG_UP);
}

} // namespace

StokesProjectionStepInfo solveStokesProjectionStep(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec forceMidLocal, Vec bodyForceLocal,
    double dt, double Re, Vec uStarLocal, Vec pressureLocal, Vec unp1Local) {
  checkSingleRank(grid.velocityDM());
  validateBoundaryConfig(grid, boundary);
  if (dt <= 0.0 || Re == 0.0) {
    throw std::invalid_argument(
        "Stokes-projection step requires dt > 0 and nonzero Re");
  }

  applyVelocityBoundary(grid, boundary, unLocal);

  StokesProjectionStepInfo info;
  auto start = Clock::now();
  info.momentum =
      solveStokesPredictor(grid, boundary, rhoCellLocal, etaCellLocal, unLocal,
                           forceMidLocal, bodyForceLocal, dt, Re, uStarLocal,
                           pressureLocal);
  auto stop = Clock::now();
  info.momentumSeconds = elapsedSeconds(start, stop);
  applyVelocityBoundary(grid, boundary, uStarLocal);
  start = Clock::now();
  info.divergenceBeforeProjection = computeMaxDivergence(grid, uStarLocal);
  stop = Clock::now();
  info.divergenceBeforeSeconds = elapsedSeconds(start, stop);

  start = Clock::now();
  info.projection =
      projectVelocity(grid, boundary, uStarLocal, rhoCellLocal, dt,
                      pressureLocal, unp1Local);
  stop = Clock::now();
  info.projectionSeconds = elapsedSeconds(start, stop);
  applyVelocityBoundary(grid, boundary, unp1Local);
  start = Clock::now();
  info.divergenceAfterProjection = computeMaxDivergence(grid, unp1Local);
  stop = Clock::now();
  info.divergenceAfterSeconds = elapsedSeconds(start, stop);
  return info;
}

StokesProjectionStepInfo solveFullMomentumProjectionStep(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec unLocal, Vec unm1Local, Vec forceMidLocal,
    Vec bodyForceLocal, double dt, double Re, Vec uStarLocal,
    Vec pressureLocal, Vec unp1Local,
    MomentumConvectionScheme momentumConvectionScheme) {
  return solveFullMomentumProjectionStepWithConvectionDensity(
      grid, boundary, rhoCellLocal, etaCellLocal, rhoCellLocal, unLocal,
      rhoCellLocal, unm1Local, forceMidLocal, bodyForceLocal, dt, Re,
      uStarLocal, pressureLocal, unp1Local, momentumConvectionScheme);
}

StokesProjectionStepInfo solveFullMomentumProjectionStepWithConvectionDensity(
    const Grid &grid, const BoundaryConfig &boundary, Vec rhoCellLocal,
    Vec etaCellLocal, Vec rhoNCellLocal, Vec unLocal, Vec rhoNm1CellLocal,
    Vec unm1Local, Vec forceMidLocal, Vec bodyForceLocal, double dt, double Re,
    Vec uStarLocal, Vec pressureLocal, Vec unp1Local,
    MomentumConvectionScheme momentumConvectionScheme) {
  checkSingleRank(grid.velocityDM());
  validateBoundaryConfig(grid, boundary);
  if (dt <= 0.0 || Re == 0.0) {
    throw std::invalid_argument(
        "Full momentum projection step requires dt > 0 and nonzero Re");
  }

  applyVelocityBoundary(grid, boundary, unLocal);
  applyVelocityBoundary(grid, boundary, unm1Local);

  StokesProjectionStepInfo info;
  auto start = Clock::now();
  info.momentum = solveFullMomentumPredictorWithConvectionDensity(
      grid, boundary, rhoCellLocal, etaCellLocal, rhoNCellLocal, unLocal,
      rhoNm1CellLocal, unm1Local, forceMidLocal, bodyForceLocal, dt, Re,
      uStarLocal, pressureLocal, momentumConvectionScheme);
  auto stop = Clock::now();
  info.momentumSeconds = elapsedSeconds(start, stop);
  applyVelocityBoundary(grid, boundary, uStarLocal);
  start = Clock::now();
  info.divergenceBeforeProjection = computeMaxDivergence(grid, uStarLocal);
  stop = Clock::now();
  info.divergenceBeforeSeconds = elapsedSeconds(start, stop);

  start = Clock::now();
  info.projection =
      projectVelocity(grid, boundary, uStarLocal, rhoCellLocal, dt,
                      pressureLocal, unp1Local);
  stop = Clock::now();
  info.projectionSeconds = elapsedSeconds(start, stop);
  applyVelocityBoundary(grid, boundary, unp1Local);
  start = Clock::now();
  info.divergenceAfterProjection = computeMaxDivergence(grid, unp1Local);
  stop = Clock::now();
  info.divergenceAfterSeconds = elapsedSeconds(start, stop);
  return info;
}

PetscReal computeKineticEnergy(const Grid &grid, Vec rhoCellLocal,
                               Vec velocityLocal) {
  checkSingleRank(grid.velocityDM());
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  computeDensityXFace(grid, rhoCellLocal, rhoX);
  computeDensityYFace(grid, rhoCellLocal, rhoY);

  const GridConfig &config = grid.config();
  DM velocity_dm = grid.velocityDM();
  const PetscReal volume = config.dx * config.dy;
  const PetscScalar *rx = nullptr;
  const PetscScalar *ry = nullptr;
  const PetscScalar *velocity = nullptr;
  PetscReal energy = 0.0;

  checkPetsc(VecGetArrayRead(rhoX, &rx), "VecGetArrayRead(rhoX)");
  try {
    checkPetsc(VecGetArrayRead(rhoY, &ry), "VecGetArrayRead(rhoY)");
    checkPetsc(VecGetArrayRead(velocityLocal, &velocity),
               "VecGetArrayRead(velocityLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i < config.nx; ++face_i) {
        const PetscReal u =
            PetscRealPart(readU(velocity_dm, velocity, face_i, j));
        const PetscReal rho =
            PetscRealPart(readU(velocity_dm, rx, face_i, j));
        energy += 0.5 * rho * u * u * volume;
      }
    }
    for (PetscInt face_j = 0; face_j < config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscReal v =
            PetscRealPart(readV(velocity_dm, velocity, i, face_j));
        const PetscReal rho =
            PetscRealPart(readV(velocity_dm, ry, i, face_j));
        energy += 0.5 * rho * v * v * volume;
      }
    }
  } catch (...) {
    if (velocity != nullptr) {
      VecRestoreArrayRead(velocityLocal, &velocity);
    }
    if (ry != nullptr) {
      VecRestoreArrayRead(rhoY, &ry);
    }
    VecRestoreArrayRead(rhoX, &rx);
    VecDestroy(&rhoY);
    VecDestroy(&rhoX);
    throw;
  }

  checkPetsc(VecRestoreArrayRead(velocityLocal, &velocity),
             "VecRestoreArrayRead(velocityLocal)");
  checkPetsc(VecRestoreArrayRead(rhoY, &ry), "VecRestoreArrayRead(rhoY)");
  checkPetsc(VecRestoreArrayRead(rhoX, &rx), "VecRestoreArrayRead(rhoX)");
  checkPetsc(VecDestroy(&rhoY), "VecDestroy(rhoY)");
  checkPetsc(VecDestroy(&rhoX), "VecDestroy(rhoX)");
  return energy;
}

PetscReal computeMaxDivergence(const Grid &grid, Vec velocityLocal) {
  checkSingleRank(grid.velocityDM());
  Vec div = grid.createScalarLocal();
  divergenceFaceToCell(grid, velocityLocal, div);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  PetscReal max_div = 0.0;
  checkPetsc(VecGetArrayRead(div, &values), "VecGetArrayRead(div)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        max_div =
            std::max(max_div, std::abs(PetscRealPart(readCell(dm, values, i, j))));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(div, &values);
    VecDestroy(&div);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(div, &values), "VecRestoreArrayRead(div)");
  checkPetsc(VecDestroy(&div), "VecDestroy(div)");
  return max_div;
}

} // namespace ding2007
