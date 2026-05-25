#pragma once

#include <petscdmstag.h>
#include <petscvec.h>

namespace ding2007 {

enum class BoundaryType {
  Periodic,
  ZeroNormalGradient,
  Dirichlet,
  FreeSlipWall,
  NoSlipWall
};

struct GridConfig {
  PetscInt nx = 16;
  PetscInt ny = 16;
  PetscReal Lx = 1.0;
  PetscReal Ly = 1.0;
  PetscReal dx = 1.0 / 16.0;
  PetscReal dy = 1.0 / 16.0;
  PetscInt nghost = 3;
  BoundaryType x_boundary = BoundaryType::Periodic;
  BoundaryType y_boundary = BoundaryType::Periodic;
};

class Grid {
public:
  // Ding 2007 variable placement:
  // - C, p, mu_c, rho, and eta use scalarDM() at DMSTAG_ELEMENT centers.
  // - u and v use velocityDM() on DMStag edge locations: u on x-faces,
  //   v on y-faces.
  explicit Grid(const GridConfig &config, MPI_Comm comm = PETSC_COMM_WORLD);
  ~Grid();

  Grid(const Grid &) = delete;
  Grid &operator=(const Grid &) = delete;

  Grid(Grid &&other) noexcept;
  Grid &operator=(Grid &&other) noexcept;

  const GridConfig &config() const noexcept { return config_; }
  DM scalarDM() const noexcept { return scalar_dm_; }
  DM velocityDM() const noexcept { return velocity_dm_; }

  Vec createScalarGlobal() const;
  Vec createScalarLocal() const;
  Vec createVelocityGlobal() const;
  Vec createVelocityLocal() const;

private:
  GridConfig config_{};
  MPI_Comm comm_ = MPI_COMM_NULL;
  DM scalar_dm_ = nullptr;
  DM velocity_dm_ = nullptr;
};

} // namespace ding2007
