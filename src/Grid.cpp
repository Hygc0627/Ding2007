#include "Grid.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace ding2007 {
namespace {

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                             std::to_string(ierr));
  }
}

DMBoundaryType toPetscBoundary(BoundaryType boundary) {
  return boundary == BoundaryType::Periodic ? DM_BOUNDARY_PERIODIC
                                            : DM_BOUNDARY_GHOSTED;
}

void validateConfig(const GridConfig &config) {
  if (config.nx <= 0 || config.ny <= 0) {
    throw std::invalid_argument("Grid dimensions nx and ny must be positive");
  }
  if (config.Lx <= 0.0 || config.Ly <= 0.0) {
    throw std::invalid_argument("Domain lengths Lx and Ly must be positive");
  }
  if (config.nghost < 3) {
    throw std::invalid_argument("Grid ghost width must be at least 3 for WENO5");
  }
}

void assertSingleRank(MPI_Comm comm) {
  int mpi_size = 0;
  const int ierr = MPI_Comm_size(comm, &mpi_size);
  if (ierr != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_size failed while constructing Grid");
  }
  if (mpi_size != 1) {
    throw std::runtime_error(
        "Grid is currently single-core only; run with exactly one MPI rank");
  }
}

void destroyDM(DM &dm) noexcept {
  if (dm != nullptr) {
    DMDestroy(&dm);
    dm = nullptr;
  }
}

} // namespace

Grid::Grid(const GridConfig &config, MPI_Comm comm) : config_(config), comm_(comm) {
  assertSingleRank(comm_);
  validateConfig(config_);

  config_.dx = config_.Lx / static_cast<PetscReal>(config_.nx);
  config_.dy = config_.Ly / static_cast<PetscReal>(config_.ny);

  const DMBoundaryType bx = toPetscBoundary(config_.x_boundary);
  const DMBoundaryType by = toPetscBoundary(config_.y_boundary);

  // Scalar placement: C, p, mu_c, rho, and eta live at cell centers.
  checkPetsc(DMStagCreate2d(comm_, bx, by, config_.nx, config_.ny, 1, 1, 0, 0,
                            1, DMSTAG_STENCIL_BOX, config_.nghost, nullptr,
                            nullptr, &scalar_dm_),
             "DMStagCreate2d(scalar)");
  checkPetsc(DMSetUp(scalar_dm_), "DMSetUp(scalar)");

  // Velocity placement: u lives on x-faces and v lives on y-faces.
  checkPetsc(DMStagCreate2d(comm_, bx, by, config_.nx, config_.ny, 1, 1, 0, 1,
                            0, DMSTAG_STENCIL_BOX, config_.nghost, nullptr,
                            nullptr, &velocity_dm_),
             "DMStagCreate2d(velocity)");
  checkPetsc(DMSetUp(velocity_dm_), "DMSetUp(velocity)");
}

Grid::~Grid() {
  destroyDM(velocity_dm_);
  destroyDM(scalar_dm_);
}

Grid::Grid(Grid &&other) noexcept
    : config_(other.config_), comm_(other.comm_), scalar_dm_(other.scalar_dm_),
      velocity_dm_(other.velocity_dm_) {
  other.comm_ = MPI_COMM_NULL;
  other.scalar_dm_ = nullptr;
  other.velocity_dm_ = nullptr;
}

Grid &Grid::operator=(Grid &&other) noexcept {
  if (this != &other) {
    destroyDM(velocity_dm_);
    destroyDM(scalar_dm_);
    config_ = other.config_;
    comm_ = other.comm_;
    scalar_dm_ = other.scalar_dm_;
    velocity_dm_ = other.velocity_dm_;
    other.comm_ = MPI_COMM_NULL;
    other.scalar_dm_ = nullptr;
    other.velocity_dm_ = nullptr;
  }
  return *this;
}

Vec Grid::createScalarGlobal() const {
  Vec vec = nullptr;
  checkPetsc(DMCreateGlobalVector(scalar_dm_, &vec), "DMCreateGlobalVector(scalar)");
  return vec;
}

Vec Grid::createScalarLocal() const {
  Vec vec = nullptr;
  checkPetsc(DMCreateLocalVector(scalar_dm_, &vec), "DMCreateLocalVector(scalar)");
  return vec;
}

Vec Grid::createVelocityGlobal() const {
  Vec vec = nullptr;
  checkPetsc(DMCreateGlobalVector(velocity_dm_, &vec),
             "DMCreateGlobalVector(velocity)");
  return vec;
}

Vec Grid::createVelocityLocal() const {
  Vec vec = nullptr;
  checkPetsc(DMCreateLocalVector(velocity_dm_, &vec),
             "DMCreateLocalVector(velocity)");
  return vec;
}

} // namespace ding2007

