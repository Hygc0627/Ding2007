#include "TimeStepControl.hpp"

#include <algorithm>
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
    throw std::runtime_error("MPI_Comm_size failed during timestep control");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Timestep control is currently single-core only");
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

void validatePositive(double value, const char *name) {
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(std::string(name) + " must be positive and finite");
  }
}

TimeStepDiagnostics fillDiagnostics(const Grid &grid, Vec velocityLocal,
                                    double dt, double dtAdv, double dtCh) {
  TimeStepDiagnostics diag;
  diag.dt_current = dt;
  diag.dt_adv = dtAdv;
  diag.dt_ch = dtCh;
  diag.velocity = computeMaxVelocity(grid, velocityLocal);
  diag.cfl_x = diag.velocity.max_abs_u * dt / grid.config().dx;
  diag.cfl_y = diag.velocity.max_abs_v * dt / grid.config().dy;
  diag.cfl_sum = diag.cfl_x + diag.cfl_y;
  return diag;
}

} // namespace

VelocityBounds computeMaxVelocity(const Grid &grid, Vec velocityLocal) {
  checkSingleRank(grid.velocityDM());
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *values = nullptr;
  VelocityBounds bounds;

  checkPetsc(VecGetArrayRead(velocityLocal, &values),
             "VecGetArrayRead(velocityLocal)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        bounds.max_abs_u =
            std::max(bounds.max_abs_u,
                     std::abs(PetscRealPart(readU(dm, values, face_i, j))));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        bounds.max_abs_v =
            std::max(bounds.max_abs_v,
                     std::abs(PetscRealPart(readV(dm, values, i, face_j))));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(velocityLocal, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(velocityLocal, &values),
             "VecRestoreArrayRead(velocityLocal)");

  bounds.max_speed =
      std::sqrt(bounds.max_abs_u * bounds.max_abs_u +
                bounds.max_abs_v * bounds.max_abs_v);
  return bounds;
}

double computeConvectiveDt(const Grid &grid, Vec velocityLocal, double cfl,
                           double dtMax) {
  validatePositive(cfl, "cfl");
  validatePositive(dtMax, "dtMax");
  const VelocityBounds bounds = computeMaxVelocity(grid, velocityLocal);
  const double rate =
      bounds.max_abs_u / grid.config().dx + bounds.max_abs_v / grid.config().dy;
  if (rate <= 0.0) {
    return dtMax;
  }
  return cfl / rate;
}

double computeCHExplicitResidualDt(double Pe, double h, double chCfl) {
  validatePositive(Pe, "Pe");
  validatePositive(h, "h");
  validatePositive(chCfl, "chCfl");
  return chCfl * Pe * h * h;
}

TimeStepDiagnostics computeStableDt(const Grid &grid, Vec velocityLocal,
                                    const TimeStepLimits &limits) {
  validatePositive(limits.dt_user, "dt_user");
  validatePositive(limits.dt_max, "dt_max");
  validatePositive(limits.dt_min, "dt_min");
  validatePositive(limits.dt_previous, "dt_previous");
  validatePositive(limits.dt_growth, "dt_growth");
  validatePositive(limits.cfl, "cfl");
  validatePositive(limits.ch_cfl, "ch_cfl");
  validatePositive(limits.Pe, "Pe");
  if (limits.dt_min > limits.dt_max) {
    throw std::invalid_argument("dt_min must be <= dt_max");
  }

  const double h = std::min(grid.config().dx, grid.config().dy);
  const double dtAdv =
      computeConvectiveDt(grid, velocityLocal, limits.cfl, limits.dt_max);
  const double dtCh =
      computeCHExplicitResidualDt(limits.Pe, h, limits.ch_cfl);
  double dt = std::min({limits.dt_user, dtAdv, dtCh, limits.dt_max});
  dt = std::min(dt, limits.dt_previous * limits.dt_growth);
  dt = std::max(dt, limits.dt_min);
  return fillDiagnostics(grid, velocityLocal, dt, dtAdv, dtCh);
}

TimeStepDiagnostics computeFixedDtDiagnostics(const Grid &grid,
                                              Vec velocityLocal, double dt,
                                              double cfl, double Pe,
                                              double chCfl) {
  validatePositive(dt, "dt");
  validatePositive(cfl, "cfl");
  const double h = std::min(grid.config().dx, grid.config().dy);
  const double dtAdv = computeConvectiveDt(grid, velocityLocal, cfl, dt);
  const double dtCh = computeCHExplicitResidualDt(Pe, h, chCfl);
  return fillDiagnostics(grid, velocityLocal, dt, dtAdv, dtCh);
}

} // namespace ding2007
