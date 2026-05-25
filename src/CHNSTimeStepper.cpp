#include "CHNSTimeStepper.hpp"

#include "Boundary.hpp"
#include "MaterialProperties.hpp"
#include "ProfilePreservation.hpp"
#include "StokesProjectionStep.hpp"
#include "SurfaceTension.hpp"

#include <chrono>
#include <algorithm>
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
    throw std::runtime_error("MPI_Comm_size failed during CHNS time step");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("CHNS time stepper is currently single-core only");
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

void requireState(const CHNSState &state) {
  if (!state.C_nm1 || !state.C_n || !state.C_np1 || !state.u_nm1 ||
      !state.u_n || !state.u_star || !state.u_np1 || !state.pressure ||
      !state.C_mid || !state.rho_mid || !state.eta_mid || !state.mu_mid ||
      !state.force_mid || !state.body_force) {
    throw std::invalid_argument("CHNSState is not fully initialized");
  }
}

void destroyVec(Vec &vec) {
  if (vec != nullptr) {
    checkPetsc(VecDestroy(&vec), "VecDestroy");
    vec = nullptr;
  }
}

class ScopedVec {
public:
  explicit ScopedVec(Vec vec_in) : vec_(vec_in) {}
  ScopedVec(const ScopedVec &) = delete;
  ScopedVec &operator=(const ScopedVec &) = delete;
  ~ScopedVec() {
    if (vec_ != nullptr) {
      VecDestroy(&vec_);
    }
  }
  operator Vec() const { return vec_; }

private:
  Vec vec_ = nullptr;
};

void zeroVelocityLayout(const Grid &grid, Vec vec) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(vec, 0.0), "VecSet(velocity)");
  checkPetsc(VecGetArray(vec, &values), "VecGetArray(velocity)");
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
  checkPetsc(VecRestoreArray(vec, &values), "VecRestoreArray(velocity)");
}

void setDensityWeightedBodyForce(const Grid &grid, Vec rhoCellLocal,
                                 double acceleration_u,
                                 double acceleration_v,
                                 Vec bodyForceLocal) {
  Vec rhoX = grid.createVelocityLocal();
  Vec rhoY = grid.createVelocityLocal();
  computeDensityXFace(grid, rhoCellLocal, rhoX);
  computeDensityYFace(grid, rhoCellLocal, rhoY);
  zeroVelocityLayout(grid, bodyForceLocal);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *rx = nullptr;
  const PetscScalar *ry = nullptr;
  PetscScalar *body = nullptr;
  checkPetsc(VecGetArrayRead(rhoX, &rx), "VecGetArrayRead(rhoX body)");
  try {
    checkPetsc(VecGetArrayRead(rhoY, &ry), "VecGetArrayRead(rhoY body)");
    checkPetsc(VecGetArray(bodyForceLocal, &body),
               "VecGetArray(bodyForceLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, body, face_i, j,
               acceleration_u * readU(dm, rx, face_i, j));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, body, i, face_j,
               acceleration_v * readV(dm, ry, i, face_j));
      }
    }
  } catch (...) {
    if (body != nullptr) {
      VecRestoreArray(bodyForceLocal, &body);
    }
    if (ry != nullptr) {
      VecRestoreArrayRead(rhoY, &ry);
    }
    VecRestoreArrayRead(rhoX, &rx);
    VecDestroy(&rhoY);
    VecDestroy(&rhoX);
    throw;
  }
  checkPetsc(VecRestoreArray(bodyForceLocal, &body),
             "VecRestoreArray(bodyForceLocal)");
  checkPetsc(VecRestoreArrayRead(rhoY, &ry), "VecRestoreArrayRead(rhoY body)");
  checkPetsc(VecRestoreArrayRead(rhoX, &rx), "VecRestoreArrayRead(rhoX body)");
  checkPetsc(VecDestroy(&rhoY), "VecDestroy(rhoY body)");
  checkPetsc(VecDestroy(&rhoX), "VecDestroy(rhoX body)");
}

void minMaxCell(const Grid &grid, Vec cellLocal, double &min_value,
                double &max_value) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(cellLocal, &values), "VecGetArrayRead(cellLocal)");
  min_value = 0.0;
  max_value = 0.0;
  bool first = true;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double value = PetscRealPart(readCell(dm, values, i, j));
        if (first) {
          min_value = value;
          max_value = value;
          first = false;
        } else {
          min_value = std::min(min_value, value);
          max_value = std::max(max_value, value);
        }
      }
    }
  } catch (...) {
    VecRestoreArrayRead(cellLocal, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(cellLocal, &values),
             "VecRestoreArrayRead(cellLocal)");
}

} // namespace

void initializeCHNSState(const Grid &grid, CHNSState &state) {
  checkSingleRank(grid.scalarDM());
  destroyCHNSState(state);
  state.C_nm1 = grid.createScalarLocal();
  state.C_n = grid.createScalarLocal();
  state.C_np1 = grid.createScalarLocal();
  state.u_nm1 = grid.createVelocityLocal();
  state.u_n = grid.createVelocityLocal();
  state.u_star = grid.createVelocityLocal();
  state.u_np1 = grid.createVelocityLocal();
  state.pressure = grid.createScalarLocal();
  state.C_mid = grid.createScalarLocal();
  state.rho_mid = grid.createScalarLocal();
  state.eta_mid = grid.createScalarLocal();
  state.mu_mid = grid.createScalarLocal();
  state.force_mid = grid.createVelocityLocal();
  state.body_force = grid.createVelocityLocal();
  checkPetsc(VecSet(state.pressure, 0.0), "VecSet(pressure)");
  setZeroBodyForce(grid, state.body_force);
}

void destroyCHNSState(CHNSState &state) {
  destroyVec(state.C_nm1);
  destroyVec(state.C_n);
  destroyVec(state.C_np1);
  destroyVec(state.u_nm1);
  destroyVec(state.u_n);
  destroyVec(state.u_star);
  destroyVec(state.u_np1);
  destroyVec(state.pressure);
  destroyVec(state.C_mid);
  destroyVec(state.rho_mid);
  destroyVec(state.eta_mid);
  destroyVec(state.mu_mid);
  destroyVec(state.force_mid);
  destroyVec(state.body_force);
}

void stepCHNS(const Grid &grid, const BoundaryConfig &boundary,
              const CHNSParams &params, CHNSState &state,
              CHNSDiagnostics &diag) {
  checkSingleRank(grid.scalarDM());
  validateBoundaryConfig(grid, boundary);
  requireState(state);
  if (params.dt <= 0.0 || params.Re == 0.0 || params.Pe == 0.0) {
    throw std::invalid_argument("CHNS step requires dt > 0, Re != 0, and Pe != 0");
  }

  diag = CHNSDiagnostics{};
  const auto step_start = Clock::now();
  auto section_start = step_start;
  diag.mass_C_before = computeMass(grid, state.C_n);
  auto section_stop = Clock::now();
  diag.timing_initial_diagnostics_seconds =
      elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  ScopedVec C_n_work(grid.createScalarLocal());
  ScopedVec C_nm1_work(grid.createScalarLocal());
  ScopedVec u_n_work(grid.createVelocityLocal());
  ScopedVec u_nm1_work(grid.createVelocityLocal());
  checkPetsc(VecCopy(state.C_n, C_n_work), "VecCopy(C_n_work)");
  checkPetsc(VecCopy(state.C_nm1, C_nm1_work), "VecCopy(C_nm1_work)");
  checkPetsc(VecCopy(state.u_n, u_n_work), "VecCopy(u_n_work)");
  checkPetsc(VecCopy(state.u_nm1, u_nm1_work), "VecCopy(u_nm1_work)");
  section_stop = Clock::now();
  diag.timing_work_copy_seconds = elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  CHSolveInfo ch_info;
  if (params.firstStep) {
    ch_info = solveCHStartupStep(grid, boundary, C_n_work, u_n_work,
                                 params.dt, params.Pe, params.Cn,
                                 state.C_np1);
  } else {
    ch_info = solveCHStep(grid, boundary, C_n_work, C_nm1_work, u_n_work,
                          u_nm1_work, params.dt, params.Pe, params.Cn,
                          state.C_np1);
  }
  diag.ch_ksp_reason = ch_info.reason;
  diag.ch_iterations = ch_info.iterations;
  diag.ch_residual = ch_info.residual_norm;
  section_stop = Clock::now();
  diag.timing_ch_seconds = elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  if (params.enableProfilePreservation) {
    const double h = std::min(grid.config().dx, grid.config().dy);
    ProfilePreservationParams profile_params;
    profile_params.Cn = params.Cn;
    profile_params.pseudoTimeStep =
        params.profilePreservationDtauFactor * h;
    profile_params.tolerance = params.profilePreservationTolerance;
    profile_params.maxIterations = params.profilePreservationMaxIterations;
    profile_params.zeta = params.profilePreservationZeta;
    const ProfilePreservationInfo profile_info =
        preserveInterfaceProfile(grid, boundary, profile_params, state.C_np1);
    diag.profile_preservation_iterations = profile_info.iterations;
    diag.profile_preservation_residual = profile_info.residual;
    diag.mass_C_after_profile = profile_info.massAfter;
    checkPetsc(VecCopy(state.C_np1, state.C_mid),
               "VecCopy(profile-preserved C_np1 to C_mid)");
  } else {
    computeMidC(grid, state.C_n, state.C_np1, state.C_mid);
    diag.mass_C_after_profile = computeMass(grid, state.C_np1);
  }
  computeDensityCell(grid, state.C_mid, params.rhoRatio, state.rho_mid);
  computeViscosityCell(grid, state.C_mid, params.muRatio, state.eta_mid);
  ScopedVec rho_n(grid.createScalarLocal());
  ScopedVec rho_nm1(grid.createScalarLocal());
  computeDensityCell(grid, C_n_work, params.rhoRatio, rho_n);
  computeDensityCell(grid, C_nm1_work, params.rhoRatio, rho_nm1);
  computeChemicalPotentialForSurfaceTension(grid, boundary, state.C_mid,
                                            params.Cn, state.mu_mid);
  section_stop = Clock::now();
  diag.timing_phase_material_seconds =
      elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  if (params.enableSurfaceTension) {
    if (params.enableProfilePreservation) {
      computeSurfaceTensionForce(grid, boundary, state.C_mid, state.mu_mid,
                                 state.force_mid);
    } else if (params.surfaceTensionTimeCentering ==
               SurfaceTensionTimeCentering::EndpointAverage) {
      computeMidSurfaceTensionForce(grid, boundary, C_n_work, state.C_np1,
                                    params.Cn, state.C_mid, state.mu_mid,
                                    state.force_mid);
    } else if (params.surfaceTensionTimeCentering ==
               SurfaceTensionTimeCentering::MidpointPhase) {
      computeMidpointPhaseSurfaceTensionForce(
          grid, boundary, C_n_work, state.C_np1, params.Cn, state.C_mid,
          state.mu_mid, state.force_mid);
    } else {
      throw std::invalid_argument("unknown surface tension time-centering mode");
    }
    checkPetsc(VecScale(state.force_mid, params.surfaceTensionScale),
               "VecScale(surface tension force)");
  } else {
    zeroVelocityLayout(grid, state.force_mid);
  }
  section_stop = Clock::now();
  diag.timing_surface_tension_seconds =
      elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  if (!params.enableBodyForce) {
    setZeroBodyForce(grid, state.body_force);
  } else {
    if (params.bodyForceFr <= 0.0) {
      throw std::invalid_argument("Body-force Fr must be positive");
    }
    setDensityWeightedBodyForce(grid, state.rho_mid,
                                params.bodyForceU / params.bodyForceFr,
                                params.bodyForceV / params.bodyForceFr,
                                state.body_force);
  }
  section_stop = Clock::now();
  diag.timing_body_force_seconds = elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  diag.kinetic_energy_before =
      computeKineticEnergy(grid, state.rho_mid, state.u_n);
  section_stop = Clock::now();
  diag.timing_kinetic_before_seconds =
      elapsedSeconds(section_start, section_stop);
  section_start = Clock::now();
  StokesProjectionStepInfo step_info =
      solveFullMomentumProjectionStepWithConvectionDensity(
          grid, boundary, state.rho_mid, state.eta_mid, rho_n, u_n_work,
          rho_nm1, u_nm1_work, state.force_mid, state.body_force, params.dt,
          params.Re, state.u_star, state.pressure, state.u_np1,
          params.momentumConvectionScheme);
  section_stop = Clock::now();
  diag.momentum_ksp_reason = step_info.momentum.reason;
  diag.momentum_iterations = step_info.momentum.iterations;
  diag.momentum_residual = step_info.momentum.residualNorm;
  diag.projection_ksp_reason = step_info.projection.reason;
  diag.projection_iterations = step_info.projection.iterations;
  diag.projection_residual = step_info.projection.residualNorm;
  diag.max_div_u_before_projection = step_info.divergenceBeforeProjection;
  diag.max_div_u_after_projection = step_info.divergenceAfterProjection;
  diag.timing_momentum_seconds = step_info.momentumSeconds;
  diag.timing_divergence_before_seconds =
      step_info.divergenceBeforeSeconds;
  diag.timing_projection_seconds = step_info.projectionSeconds;
  diag.timing_divergence_after_seconds =
      step_info.divergenceAfterSeconds;
  const double coupled_seconds = elapsedSeconds(section_start, section_stop);
  const double reported_coupled_seconds =
      diag.timing_momentum_seconds + diag.timing_divergence_before_seconds +
      diag.timing_projection_seconds + diag.timing_divergence_after_seconds;
  if (reported_coupled_seconds < coupled_seconds) {
    diag.timing_projection_seconds +=
        coupled_seconds - reported_coupled_seconds;
  }
  section_start = Clock::now();
  diag.kinetic_energy_after =
      computeKineticEnergy(grid, state.rho_mid, state.u_np1);
  section_stop = Clock::now();
  diag.timing_kinetic_after_seconds =
      elapsedSeconds(section_start, section_stop);

  section_start = Clock::now();
  diag.mass_C_after = computeMass(grid, state.C_np1);
  diag.mass_error = diag.mass_C_after - diag.mass_C_before;
  minMaxCell(grid, state.C_np1, diag.min_C, diag.max_C);
  section_stop = Clock::now();
  diag.timing_final_diagnostics_seconds =
      elapsedSeconds(section_start, section_stop);
  diag.timing_total_seconds = elapsedSeconds(step_start, section_stop);
}

void rotateCHNSState(const Grid &grid, CHNSState &state) {
  checkSingleRank(grid.scalarDM());
  requireState(state);
  checkPetsc(VecCopy(state.C_n, state.C_nm1), "VecCopy(C_n,C_nm1)");
  checkPetsc(VecCopy(state.C_np1, state.C_n), "VecCopy(C_np1,C_n)");
  checkPetsc(VecCopy(state.u_n, state.u_nm1), "VecCopy(u_n,u_nm1)");
  checkPetsc(VecCopy(state.u_np1, state.u_n), "VecCopy(u_np1,u_n)");
}

void setZeroBodyForce(const Grid &grid, Vec bodyForceLocal) {
  checkSingleRank(grid.velocityDM());
  zeroVelocityLayout(grid, bodyForceLocal);
}

void initializeVelocityHistoryForStartup(const Grid &grid, CHNSState &state) {
  checkSingleRank(grid.velocityDM());
  requireState(state);
  checkPetsc(VecCopy(state.u_n, state.u_nm1), "VecCopy(u_n,u_nm1)");
}

} // namespace ding2007
