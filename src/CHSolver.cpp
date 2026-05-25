#include "CHSolver.hpp"

#include "CHResidual.hpp"
#include "Operators.hpp"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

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
    throw std::runtime_error("MPI_Comm_size failed during CH solve operation");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("CH solver is currently single-core only");
  }
}

bool isSupportedCHBoundary(ScalarBCType type) {
  return type == ScalarBCType::Periodic || type == ScalarBCType::NeumannZero;
}

enum class CHFFTBoundaryMode {
  Periodic,
  Neumann,
  XPeriodicYNeumann,
};

void validateCHBoundary(const Grid &grid, const BoundaryConfig &boundary) {
  validateBoundaryConfig(grid, boundary);
  if (!isSupportedCHBoundary(boundary.scalarLeft) ||
      !isSupportedCHBoundary(boundary.scalarRight) ||
      !isSupportedCHBoundary(boundary.scalarBottom) ||
      !isSupportedCHBoundary(boundary.scalarTop)) {
    throw std::invalid_argument(
        "CH solver supports only Periodic and NeumannZero scalar boundaries");
  }
}

CHFFTBoundaryMode fftBoundaryMode(const BoundaryConfig &boundary) {
  const bool all_periodic =
      boundary.scalarLeft == ScalarBCType::Periodic &&
      boundary.scalarRight == ScalarBCType::Periodic &&
      boundary.scalarBottom == ScalarBCType::Periodic &&
      boundary.scalarTop == ScalarBCType::Periodic;
  if (all_periodic) {
    return CHFFTBoundaryMode::Periodic;
  }

  const bool all_neumann =
      boundary.scalarLeft == ScalarBCType::NeumannZero &&
      boundary.scalarRight == ScalarBCType::NeumannZero &&
      boundary.scalarBottom == ScalarBCType::NeumannZero &&
      boundary.scalarTop == ScalarBCType::NeumannZero;
  if (all_neumann) {
    return CHFFTBoundaryMode::Neumann;
  }

  const bool x_periodic_y_neumann =
      boundary.scalarLeft == ScalarBCType::Periodic &&
      boundary.scalarRight == ScalarBCType::Periodic &&
      boundary.scalarBottom == ScalarBCType::NeumannZero &&
      boundary.scalarTop == ScalarBCType::NeumannZero;
  if (x_periodic_y_neumann) {
    return CHFFTBoundaryMode::XPeriodicYNeumann;
  }

  throw std::invalid_argument(
      "FFT CH solver currently supports all-periodic, all-Neumann, or x-periodic/y-Neumann scalar boundaries");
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

PetscInt rowId(const GridConfig &config, PetscInt i, PetscInt j) {
  return j * config.nx + i;
}

double laplacianEigenvaluePeriodic(PetscInt kx, PetscInt ky,
                                   const GridConfig &config) {
  const double sx = std::sin(3.141592653589793238462643383279502884 *
                             static_cast<double>(kx) /
                             static_cast<double>(config.nx));
  const double sy = std::sin(3.141592653589793238462643383279502884 *
                             static_cast<double>(ky) /
                             static_cast<double>(config.ny));
  return -4.0 * sx * sx / (config.dx * config.dx) -
         4.0 * sy * sy / (config.dy * config.dy);
}

double laplacianEigenvalueNeumann(PetscInt kx, PetscInt ky,
                                  const GridConfig &config) {
  const double sx = std::sin(0.5 * 3.141592653589793238462643383279502884 *
                             static_cast<double>(kx) /
                             static_cast<double>(config.nx));
  const double sy = std::sin(0.5 * 3.141592653589793238462643383279502884 *
                             static_cast<double>(ky) /
                             static_cast<double>(config.ny));
  return -4.0 * sx * sx / (config.dx * config.dx) -
         4.0 * sy * sy / (config.dy * config.dy);
}

double chDenominator(double mass_coeff, double Pe, double Cn,
                     double laplacian_eigenvalue) {
  const double lap_coeff = -defaultCHSplitA1 / Pe;
  const double bih_coeff = (Cn * Cn / 8.0) / Pe;
  return mass_coeff + lap_coeff * laplacian_eigenvalue +
         bih_coeff * laplacian_eigenvalue * laplacian_eigenvalue;
}

void solveCHFFTPeriodic(const Grid &grid, double mass_coeff, double Pe,
                        double Cn, Vec rhsLocal, Vec solutionLocal) {
  const GridConfig &config = grid.config();
  const PetscInt nx = config.nx;
  const PetscInt ny = config.ny;
  const PetscInt n_complex_x = nx / 2 + 1;
  std::vector<double> real(static_cast<std::size_t>(nx) *
                           static_cast<std::size_t>(ny));
  std::vector<fftw_complex> spectrum(static_cast<std::size_t>(n_complex_x) *
                                     static_cast<std::size_t>(ny));

  DM dm = grid.scalarDM();
  const PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(rhsLocal, &rhs), "VecGetArrayRead(CH FFT rhs)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        real[static_cast<std::size_t>(rowId(config, i, j))] =
            PetscRealPart(readCell(dm, rhs, i, j));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(rhsLocal, &rhs);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(rhsLocal, &rhs),
             "VecRestoreArrayRead(CH FFT rhs)");

  fftw_plan forward =
      fftw_plan_dft_r2c_2d(static_cast<int>(ny), static_cast<int>(nx),
                           real.data(), spectrum.data(), FFTW_ESTIMATE);
  fftw_plan inverse =
      fftw_plan_dft_c2r_2d(static_cast<int>(ny), static_cast<int>(nx),
                           spectrum.data(), real.data(), FFTW_ESTIMATE);
  if (forward == nullptr || inverse == nullptr) {
    if (forward != nullptr) {
      fftw_destroy_plan(forward);
    }
    if (inverse != nullptr) {
      fftw_destroy_plan(inverse);
    }
    throw std::runtime_error("FFTW failed to create periodic CH plans");
  }

  fftw_execute(forward);
  for (PetscInt j = 0; j < ny; ++j) {
    const PetscInt ky = j <= ny / 2 ? j : ny - j;
    for (PetscInt i = 0; i < n_complex_x; ++i) {
      const double lambda = laplacianEigenvaluePeriodic(i, ky, config);
      const double denom = chDenominator(mass_coeff, Pe, Cn, lambda);
      fftw_complex &value =
          spectrum[static_cast<std::size_t>(j) *
                       static_cast<std::size_t>(n_complex_x) +
                   static_cast<std::size_t>(i)];
      value[0] /= denom;
      value[1] /= denom;
    }
  }
  fftw_execute(inverse);
  fftw_destroy_plan(inverse);
  fftw_destroy_plan(forward);

  const double scale = 1.0 / static_cast<double>(nx * ny);
  PetscScalar *solution = nullptr;
  checkPetsc(VecGetArray(solutionLocal, &solution),
             "VecGetArray(CH FFT solution)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        writeCell(dm, solution, i, j,
                  real[static_cast<std::size_t>(rowId(config, i, j))] * scale);
      }
    }
  } catch (...) {
    VecRestoreArray(solutionLocal, &solution);
    throw;
  }
  checkPetsc(VecRestoreArray(solutionLocal, &solution),
             "VecRestoreArray(CH FFT solution)");
}

void solveCHFFTNeumann(const Grid &grid, double mass_coeff, double Pe,
                       double Cn, Vec rhsLocal, Vec solutionLocal) {
  const GridConfig &config = grid.config();
  const PetscInt nx = config.nx;
  const PetscInt ny = config.ny;
  std::vector<double> values(static_cast<std::size_t>(nx) *
                             static_cast<std::size_t>(ny));
  std::vector<double> coefficients(values.size());

  DM dm = grid.scalarDM();
  const PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(rhsLocal, &rhs), "VecGetArrayRead(CH DCT rhs)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        values[static_cast<std::size_t>(rowId(config, i, j))] =
            PetscRealPart(readCell(dm, rhs, i, j));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(rhsLocal, &rhs);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(rhsLocal, &rhs),
             "VecRestoreArrayRead(CH DCT rhs)");

  fftw_plan forward = fftw_plan_r2r_2d(
      static_cast<int>(ny), static_cast<int>(nx), values.data(),
      coefficients.data(), FFTW_REDFT10, FFTW_REDFT10, FFTW_ESTIMATE);
  fftw_plan inverse = fftw_plan_r2r_2d(
      static_cast<int>(ny), static_cast<int>(nx), coefficients.data(),
      values.data(), FFTW_REDFT01, FFTW_REDFT01, FFTW_ESTIMATE);
  if (forward == nullptr || inverse == nullptr) {
    if (forward != nullptr) {
      fftw_destroy_plan(forward);
    }
    if (inverse != nullptr) {
      fftw_destroy_plan(inverse);
    }
    throw std::runtime_error("FFTW failed to create Neumann CH plans");
  }

  fftw_execute(forward);
  for (PetscInt j = 0; j < ny; ++j) {
    for (PetscInt i = 0; i < nx; ++i) {
      const double lambda = laplacianEigenvalueNeumann(i, j, config);
      const double denom = chDenominator(mass_coeff, Pe, Cn, lambda);
      coefficients[static_cast<std::size_t>(rowId(config, i, j))] /= denom;
    }
  }
  fftw_execute(inverse);
  fftw_destroy_plan(inverse);
  fftw_destroy_plan(forward);

  const double scale = 1.0 / (4.0 * static_cast<double>(nx * ny));
  PetscScalar *solution = nullptr;
  checkPetsc(VecGetArray(solutionLocal, &solution),
             "VecGetArray(CH DCT solution)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        writeCell(dm, solution, i, j,
                  values[static_cast<std::size_t>(rowId(config, i, j))] *
                      scale);
      }
    }
  } catch (...) {
    VecRestoreArray(solutionLocal, &solution);
    throw;
  }
  checkPetsc(VecRestoreArray(solutionLocal, &solution),
             "VecRestoreArray(CH DCT solution)");
}

void solveCHFFTXPeriodicYNeumann(const Grid &grid, double mass_coeff, double Pe,
                                 double Cn, Vec rhsLocal,
                                 Vec solutionLocal) {
  const GridConfig &config = grid.config();
  const PetscInt nx = config.nx;
  const PetscInt ny = config.ny;
  const PetscInt n_complex_x = nx / 2 + 1;
  std::vector<double> real(static_cast<std::size_t>(nx) *
                           static_cast<std::size_t>(ny));
  std::vector<fftw_complex> spectrum(static_cast<std::size_t>(n_complex_x) *
                                     static_cast<std::size_t>(ny));

  DM dm = grid.scalarDM();
  const PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(rhsLocal, &rhs),
             "VecGetArrayRead(CH mixed FFT rhs)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        real[static_cast<std::size_t>(rowId(config, i, j))] =
            PetscRealPart(readCell(dm, rhs, i, j));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(rhsLocal, &rhs);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(rhsLocal, &rhs),
             "VecRestoreArrayRead(CH mixed FFT rhs)");

  int dct_n[] = {static_cast<int>(ny)};
  int fft_nx[] = {static_cast<int>(nx)};
  fftw_r2r_kind dct_kind[] = {FFTW_REDFT10};
  fftw_r2r_kind idct_kind[] = {FFTW_REDFT01};
  fftw_plan forward_y = fftw_plan_many_r2r(
      1, dct_n, static_cast<int>(nx), real.data(), nullptr,
      static_cast<int>(nx), 1, real.data(), nullptr, static_cast<int>(nx), 1,
      dct_kind, FFTW_ESTIMATE);
  fftw_plan inverse_y = fftw_plan_many_r2r(
      1, dct_n, static_cast<int>(nx), real.data(), nullptr,
      static_cast<int>(nx), 1, real.data(), nullptr, static_cast<int>(nx), 1,
      idct_kind, FFTW_ESTIMATE);
  fftw_plan forward_x = fftw_plan_many_dft_r2c(
      1, fft_nx, static_cast<int>(ny), real.data(), nullptr, 1, static_cast<int>(nx),
      spectrum.data(), nullptr, 1, static_cast<int>(n_complex_x),
      FFTW_ESTIMATE);
  fftw_plan inverse_x = fftw_plan_many_dft_c2r(
      1, fft_nx, static_cast<int>(ny), spectrum.data(), nullptr, 1,
      static_cast<int>(n_complex_x), real.data(), nullptr, 1,
      static_cast<int>(nx), FFTW_ESTIMATE);
  if (forward_y == nullptr || inverse_y == nullptr || forward_x == nullptr ||
      inverse_x == nullptr) {
    if (forward_y != nullptr) {
      fftw_destroy_plan(forward_y);
    }
    if (inverse_y != nullptr) {
      fftw_destroy_plan(inverse_y);
    }
    if (forward_x != nullptr) {
      fftw_destroy_plan(forward_x);
    }
    if (inverse_x != nullptr) {
      fftw_destroy_plan(inverse_x);
    }
    throw std::runtime_error("FFTW failed to create mixed-boundary CH plans");
  }

  fftw_execute(forward_y);
  fftw_execute(forward_x);
  for (PetscInt j = 0; j < ny; ++j) {
    for (PetscInt i = 0; i < n_complex_x; ++i) {
      const double lambda =
          laplacianEigenvaluePeriodic(i, 0, config) +
          laplacianEigenvalueNeumann(0, j, config);
      const double denom = chDenominator(mass_coeff, Pe, Cn, lambda);
      fftw_complex &value =
          spectrum[static_cast<std::size_t>(j) *
                       static_cast<std::size_t>(n_complex_x) +
                   static_cast<std::size_t>(i)];
      value[0] /= denom;
      value[1] /= denom;
    }
  }
  fftw_execute(inverse_x);
  fftw_execute(inverse_y);
  fftw_destroy_plan(inverse_x);
  fftw_destroy_plan(forward_x);
  fftw_destroy_plan(inverse_y);
  fftw_destroy_plan(forward_y);

  const double scale = 1.0 / (2.0 * static_cast<double>(nx * ny));
  PetscScalar *solution = nullptr;
  checkPetsc(VecGetArray(solutionLocal, &solution),
             "VecGetArray(CH mixed FFT solution)");
  try {
    for (PetscInt j = 0; j < ny; ++j) {
      for (PetscInt i = 0; i < nx; ++i) {
        writeCell(dm, solution, i, j,
                  real[static_cast<std::size_t>(rowId(config, i, j))] *
                      scale);
      }
    }
  } catch (...) {
    VecRestoreArray(solutionLocal, &solution);
    throw;
  }
  checkPetsc(VecRestoreArray(solutionLocal, &solution),
             "VecRestoreArray(CH mixed FFT solution)");
}

CHSolveInfo solveCHLinearSystemFFT(const Grid &grid,
                                   const BoundaryConfig &boundary,
                                   double mass_coeff, double Pe, double Cn,
                                   Vec rhsLocal, Vec solutionLocal) {
  switch (fftBoundaryMode(boundary)) {
  case CHFFTBoundaryMode::Periodic:
    solveCHFFTPeriodic(grid, mass_coeff, Pe, Cn, rhsLocal, solutionLocal);
    break;
  case CHFFTBoundaryMode::Neumann:
    solveCHFFTNeumann(grid, mass_coeff, Pe, Cn, rhsLocal, solutionLocal);
    break;
  case CHFFTBoundaryMode::XPeriodicYNeumann:
    solveCHFFTXPeriodicYNeumann(grid, mass_coeff, Pe, Cn, rhsLocal,
                                solutionLocal);
    break;
  }

  CHSolveInfo info;
  info.reason = KSP_CONVERGED_ATOL;
  info.iterations = 1;
  info.residual_norm = 0.0;
  return info;
}

Vec createSeqCellVec(const Grid &grid) {
  Vec vec = nullptr;
  checkPetsc(VecCreateSeq(PETSC_COMM_SELF, grid.config().nx * grid.config().ny,
                          &vec),
             "VecCreateSeq");
  return vec;
}

void localToSeq(const Grid &grid, Vec local, Vec seq) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *local_values = nullptr;
  PetscScalar *seq_values = nullptr;
  checkPetsc(VecGetArrayRead(local, &local_values), "VecGetArrayRead(local)");
  try {
    checkPetsc(VecGetArray(seq, &seq_values), "VecGetArray(seq)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        seq_values[rowId(config, i, j)] = readCell(dm, local_values, i, j);
      }
    }
  } catch (...) {
    if (seq_values != nullptr) {
      VecRestoreArray(seq, &seq_values);
    }
    VecRestoreArrayRead(local, &local_values);
    throw;
  }
  checkPetsc(VecRestoreArray(seq, &seq_values), "VecRestoreArray(seq)");
  checkPetsc(VecRestoreArrayRead(local, &local_values),
             "VecRestoreArrayRead(local)");
}

void seqToLocal(const Grid &grid, Vec seq, Vec local) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *seq_values = nullptr;
  PetscScalar *local_values = nullptr;
  checkPetsc(VecGetArrayRead(seq, &seq_values), "VecGetArrayRead(seq)");
  try {
    checkPetsc(VecGetArray(local, &local_values), "VecGetArray(local)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, local_values, i, j, seq_values[rowId(config, i, j)]);
      }
    }
  } catch (...) {
    if (local_values != nullptr) {
      VecRestoreArray(local, &local_values);
    }
    VecRestoreArrayRead(seq, &seq_values);
    throw;
  }
  checkPetsc(VecRestoreArray(local, &local_values), "VecRestoreArray(local)");
  checkPetsc(VecRestoreArrayRead(seq, &seq_values), "VecRestoreArrayRead(seq)");
}

PetscInt mapScalarCoordinate(PetscInt index, PetscInt n, ScalarBCType lower,
                             ScalarBCType upper) {
  if (index >= 0 && index < n) {
    return index;
  }
  if (lower == ScalarBCType::Periodic && upper == ScalarBCType::Periodic) {
    PetscInt wrapped = index % n;
    if (wrapped < 0) {
      wrapped += n;
    }
    return wrapped;
  }
  if (index < 0) {
    return -1 - index;
  }
  return 2 * n - 1 - index;
}

void addMappedEntry(const GridConfig &config, const BoundaryConfig &boundary,
                    Mat A, PetscInt row, PetscInt i, PetscInt j,
                    PetscScalar value) {
  const PetscInt mapped_i =
      mapScalarCoordinate(i, config.nx, boundary.scalarLeft, boundary.scalarRight);
  const PetscInt mapped_j = mapScalarCoordinate(
      j, config.ny, boundary.scalarBottom, boundary.scalarTop);
  checkPetsc(MatSetValue(A, row, rowId(config, mapped_i, mapped_j), value,
                         ADD_VALUES),
             "MatSetValue(CH stencil)");
}

void addLaplacianStencil(const GridConfig &config,
                         const BoundaryConfig &boundary, Mat A, PetscInt row,
                         PetscInt i, PetscInt j, PetscScalar scale) {
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);
  addMappedEntry(config, boundary, A, row, i, j,
                 scale * (-2.0 * inv_dx2 - 2.0 * inv_dy2));
  addMappedEntry(config, boundary, A, row, i + 1, j, scale * inv_dx2);
  addMappedEntry(config, boundary, A, row, i - 1, j, scale * inv_dx2);
  addMappedEntry(config, boundary, A, row, i, j + 1, scale * inv_dy2);
  addMappedEntry(config, boundary, A, row, i, j - 1, scale * inv_dy2);
}

void addBiharmonicStencil(const GridConfig &config,
                          const BoundaryConfig &boundary, Mat A, PetscInt row,
                          PetscInt i, PetscInt j, PetscScalar scale) {
  const PetscReal inv_dx2 = 1.0 / (config.dx * config.dx);
  const PetscReal inv_dy2 = 1.0 / (config.dy * config.dy);
  const PetscReal inv_dx4 = inv_dx2 * inv_dx2;
  const PetscReal inv_dy4 = inv_dy2 * inv_dy2;
  const PetscReal cross = inv_dx2 * inv_dy2;

  addMappedEntry(config, boundary, A, row, i + 2, j, scale * inv_dx4);
  addMappedEntry(config, boundary, A, row, i + 1, j, scale * -4.0 * inv_dx4);
  addMappedEntry(config, boundary, A, row, i, j, scale * 6.0 * inv_dx4);
  addMappedEntry(config, boundary, A, row, i - 1, j, scale * -4.0 * inv_dx4);
  addMappedEntry(config, boundary, A, row, i - 2, j, scale * inv_dx4);

  addMappedEntry(config, boundary, A, row, i, j + 2, scale * inv_dy4);
  addMappedEntry(config, boundary, A, row, i, j + 1, scale * -4.0 * inv_dy4);
  addMappedEntry(config, boundary, A, row, i, j, scale * 6.0 * inv_dy4);
  addMappedEntry(config, boundary, A, row, i, j - 1, scale * -4.0 * inv_dy4);
  addMappedEntry(config, boundary, A, row, i, j - 2, scale * inv_dy4);

  addMappedEntry(config, boundary, A, row, i + 1, j + 1, scale * 2.0 * cross);
  addMappedEntry(config, boundary, A, row, i + 1, j, scale * -4.0 * cross);
  addMappedEntry(config, boundary, A, row, i + 1, j - 1, scale * 2.0 * cross);
  addMappedEntry(config, boundary, A, row, i, j + 1, scale * -4.0 * cross);
  addMappedEntry(config, boundary, A, row, i, j, scale * 8.0 * cross);
  addMappedEntry(config, boundary, A, row, i, j - 1, scale * -4.0 * cross);
  addMappedEntry(config, boundary, A, row, i - 1, j + 1, scale * 2.0 * cross);
  addMappedEntry(config, boundary, A, row, i - 1, j, scale * -4.0 * cross);
  addMappedEntry(config, boundary, A, row, i - 1, j - 1, scale * 2.0 * cross);
}

void assembleCHLinearMatrix(const Grid &grid, const BoundaryConfig &boundary,
                            double mass_coeff, double Pe, double Cn,
                            Mat A_ch) {
  const GridConfig &config = grid.config();
  const double lap_coeff = -defaultCHSplitA1 / Pe;
  const double bih_coeff = (Cn * Cn / 8.0) / Pe;

  checkPetsc(MatZeroEntries(A_ch), "MatZeroEntries(A_ch)");
  for (PetscInt j = 0; j < config.ny; ++j) {
    for (PetscInt i = 0; i < config.nx; ++i) {
      const PetscInt row = rowId(config, i, j);
      checkPetsc(MatSetValue(A_ch, row, row, mass_coeff, ADD_VALUES),
                 "MatSetValue(CH mass)");
      addLaplacianStencil(config, boundary, A_ch, row, i, j, lap_coeff);
      addBiharmonicStencil(config, boundary, A_ch, row, i, j, bih_coeff);
    }
  }

  checkPetsc(MatAssemblyBegin(A_ch, MAT_FINAL_ASSEMBLY),
             "MatAssemblyBegin(A_ch)");
  checkPetsc(MatAssemblyEnd(A_ch, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd(A_ch)");
}

CHSolveInfo solveLinearSystem(const Grid &grid, Mat A, Vec rhsLocal,
                              Vec solutionLocal) {
  Vec rhs = createSeqCellVec(grid);
  Vec solution = createSeqCellVec(grid);
  localToSeq(grid, rhsLocal, rhs);

  KSP ksp = nullptr;
  checkPetsc(KSPCreate(PETSC_COMM_SELF, &ksp), "KSPCreate");
  checkPetsc(KSPSetOptionsPrefix(ksp, "ch_"), "KSPSetOptionsPrefix");
  checkPetsc(KSPSetOperators(ksp, A, A), "KSPSetOperators");
  checkPetsc(KSPSetType(ksp, KSPCG), "KSPSetType(KSPCG)");
  PC pc = nullptr;
  checkPetsc(KSPGetPC(ksp, &pc), "KSPGetPC");
  checkPetsc(PCSetType(pc, PCGAMG), "PCSetType(PCGAMG)");
  checkPetsc(KSPSetTolerances(ksp, 0.0, 1.0e-8, PETSC_DEFAULT,
                              PETSC_DEFAULT),
             "KSPSetTolerances");
  checkPetsc(KSPSetFromOptions(ksp), "KSPSetFromOptions");
  checkPetsc(KSPSolve(ksp, rhs, solution), "KSPSolve");

  CHSolveInfo info;
  checkPetsc(KSPGetConvergedReason(ksp, &info.reason), "KSPGetConvergedReason");
  checkPetsc(KSPGetIterationNumber(ksp, &info.iterations),
             "KSPGetIterationNumber");
  checkPetsc(KSPGetResidualNorm(ksp, &info.residual_norm),
             "KSPGetResidualNorm");
  if (info.reason < 0) {
    KSPDestroy(&ksp);
    VecDestroy(&solution);
    VecDestroy(&rhs);
    throw std::runtime_error("CH KSP solve did not converge");
  }

  seqToLocal(grid, solution, solutionLocal);
  KSPDestroy(&ksp);
  VecDestroy(&solution);
  VecDestroy(&rhs);
  return info;
}

struct CHSolverCache {
  PetscInt nx = -1;
  PetscInt ny = -1;
  PetscReal dx = -1.0;
  PetscReal dy = -1.0;
  double dt = -1.0;
  double Pe = 0.0;
  double Cn = -1.0;
  bool startup = false;
  ScalarBCType left = ScalarBCType::Periodic;
  ScalarBCType right = ScalarBCType::Periodic;
  ScalarBCType bottom = ScalarBCType::Periodic;
  ScalarBCType top = ScalarBCType::Periodic;
  Mat A = nullptr;
  KSP ksp = nullptr;
  Vec rhsLocal = nullptr;
  Vec rhs = nullptr;
  Vec solution = nullptr;
};

CHSolverCache &chSolverCache() {
  static CHSolverCache cache;
  return cache;
}

bool sameReal(double a, double b) {
  return std::abs(a - b) <= 1.0e-14 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

bool cacheMatches(const CHSolverCache &cache, const Grid &grid,
                  const BoundaryConfig &boundary, double dt, double Pe,
                  double Cn, bool startup) {
  const GridConfig &config = grid.config();
  return cache.A != nullptr && cache.ksp != nullptr &&
         cache.rhsLocal != nullptr && cache.rhs != nullptr &&
         cache.solution != nullptr && cache.nx == config.nx &&
         cache.ny == config.ny && sameReal(cache.dx, config.dx) &&
         sameReal(cache.dy, config.dy) && sameReal(cache.dt, dt) &&
         sameReal(cache.Pe, Pe) && sameReal(cache.Cn, Cn) &&
         cache.startup == startup && cache.left == boundary.scalarLeft &&
         cache.right == boundary.scalarRight &&
         cache.bottom == boundary.scalarBottom && cache.top == boundary.scalarTop;
}

void clearCHSolverCache(CHSolverCache &cache) {
  if (cache.ksp != nullptr) {
    checkPetsc(KSPDestroy(&cache.ksp), "KSPDestroy(CH cache)");
  }
  if (cache.A != nullptr) {
    checkPetsc(MatDestroy(&cache.A), "MatDestroy(CH cache)");
  }
  if (cache.rhsLocal != nullptr) {
    checkPetsc(VecDestroy(&cache.rhsLocal), "VecDestroy(CH local rhs cache)");
  }
  if (cache.rhs != nullptr) {
    checkPetsc(VecDestroy(&cache.rhs), "VecDestroy(CH rhs cache)");
  }
  if (cache.solution != nullptr) {
    checkPetsc(VecDestroy(&cache.solution), "VecDestroy(CH solution cache)");
  }
  cache = CHSolverCache{};
}

CHSolverCache &ensureCHSolverCache(const Grid &grid,
                                   const BoundaryConfig &boundary, double dt,
                                   double Pe, double Cn, bool startup) {
  CHSolverCache &cache = chSolverCache();
  if (cacheMatches(cache, grid, boundary, dt, Pe, Cn, startup)) {
    return cache;
  }

  clearCHSolverCache(cache);
  const GridConfig &config = grid.config();
  const PetscInt n = config.nx * config.ny;
  cache.nx = config.nx;
  cache.ny = config.ny;
  cache.dx = config.dx;
  cache.dy = config.dy;
  cache.dt = dt;
  cache.Pe = Pe;
  cache.Cn = Cn;
  cache.startup = startup;
  cache.left = boundary.scalarLeft;
  cache.right = boundary.scalarRight;
  cache.bottom = boundary.scalarBottom;
  cache.top = boundary.scalarTop;

  checkPetsc(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 13, nullptr, &cache.A),
             "MatCreateSeqAIJ(CH cache)");
  checkPetsc(MatSetOption(cache.A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE),
             "MatSetOption(CH cache new nonzero allocation)");
  if (startup) {
    assembleCHStartupMatrix(grid, boundary, dt, Pe, Cn, cache.A);
  } else {
    assembleCHMatrix(grid, boundary, dt, Pe, Cn, cache.A);
  }

  cache.rhsLocal = grid.createScalarLocal();
  cache.rhs = createSeqCellVec(grid);
  cache.solution = createSeqCellVec(grid);
  checkPetsc(KSPCreate(PETSC_COMM_SELF, &cache.ksp), "KSPCreate(CH cache)");
  checkPetsc(KSPSetOptionsPrefix(cache.ksp, "ch_"),
             "KSPSetOptionsPrefix(CH cache)");
  checkPetsc(KSPSetOperators(cache.ksp, cache.A, cache.A),
             "KSPSetOperators(CH cache)");
  checkPetsc(KSPSetType(cache.ksp, KSPCG), "KSPSetType(KSPCG CH cache)");
  PC pc = nullptr;
  checkPetsc(KSPGetPC(cache.ksp, &pc), "KSPGetPC(CH cache)");
  checkPetsc(PCSetType(pc, PCGAMG), "PCSetType(PCGAMG CH cache)");
  checkPetsc(KSPSetTolerances(cache.ksp, 0.0, 1.0e-8, PETSC_DEFAULT,
                              PETSC_DEFAULT),
             "KSPSetTolerances(CH cache)");
  checkPetsc(KSPSetFromOptions(cache.ksp), "KSPSetFromOptions(CH cache)");
  return cache;
}

CHSolveInfo solveCachedLinearSystem(const Grid &grid,
                                    const BoundaryConfig &boundary, double dt,
                                    double Pe, double Cn, bool startup,
                                    Vec rhsLocal, Vec solutionLocal) {
  CHSolverCache &cache =
      ensureCHSolverCache(grid, boundary, dt, Pe, Cn, startup);
  localToSeq(grid, rhsLocal, cache.rhs);
  checkPetsc(KSPSolve(cache.ksp, cache.rhs, cache.solution),
             "KSPSolve(CH cache)");

  CHSolveInfo info;
  checkPetsc(KSPGetConvergedReason(cache.ksp, &info.reason),
             "KSPGetConvergedReason(CH cache)");
  checkPetsc(KSPGetIterationNumber(cache.ksp, &info.iterations),
             "KSPGetIterationNumber(CH cache)");
  checkPetsc(KSPGetResidualNorm(cache.ksp, &info.residual_norm),
             "KSPGetResidualNorm(CH cache)");
  if (info.reason < 0) {
    throw std::runtime_error("CH KSP solve did not converge");
  }

  seqToLocal(grid, cache.solution, solutionLocal);
  return info;
}

} // namespace

void assembleCHMatrix(const Grid &grid, const BoundaryConfig &boundary,
                      double dt, double Pe, double Cn, Mat A_ch) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument("assembleCHMatrix requires dt > 0 and Pe != 0");
  }
  assembleCHLinearMatrix(grid, boundary, 3.0 / (2.0 * dt), Pe, Cn, A_ch);
}

void assembleCHStartupMatrix(const Grid &grid, const BoundaryConfig &boundary,
                             double dt, double Pe, double Cn, Mat A_start) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument(
        "assembleCHStartupMatrix requires dt > 0 and Pe != 0");
  }
  assembleCHLinearMatrix(grid, boundary, 1.0 / dt, Pe, Cn, A_start);
}

void computeCHRHS(const Grid &grid, const BoundaryConfig &boundary, Vec C_n,
                  Vec C_nm1, Vec u_n, Vec u_nm1, double dt, double Pe,
                  double Cn, Vec rhsLocal) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument("computeCHRHS requires dt > 0 and Pe != 0");
  }

  Vec A_n = grid.createScalarLocal();
  Vec A_nm1 = grid.createScalarLocal();
  computeCHExplicitResidual(grid, boundary, C_n, u_n, Pe, Cn, A_n);
  computeCHExplicitResidual(grid, boundary, C_nm1, u_nm1, Pe, Cn, A_nm1);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *c_n = nullptr;
  const PetscScalar *c_nm1 = nullptr;
  const PetscScalar *a_n = nullptr;
  const PetscScalar *a_nm1 = nullptr;
  PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(C_n, &c_n), "VecGetArrayRead(C_n)");
  try {
    checkPetsc(VecGetArrayRead(C_nm1, &c_nm1), "VecGetArrayRead(C_nm1)");
    checkPetsc(VecGetArrayRead(A_n, &a_n), "VecGetArrayRead(A_n)");
    checkPetsc(VecGetArrayRead(A_nm1, &a_nm1), "VecGetArrayRead(A_nm1)");
    checkPetsc(VecGetArray(rhsLocal, &rhs), "VecGetArray(rhsLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const PetscScalar value =
            (2.0 * readCell(dm, c_n, i, j) -
             0.5 * readCell(dm, c_nm1, i, j)) /
                dt +
            2.0 * readCell(dm, a_n, i, j) - readCell(dm, a_nm1, i, j);
        writeCell(dm, rhs, i, j, value);
      }
    }
  } catch (...) {
    if (rhs != nullptr) {
      VecRestoreArray(rhsLocal, &rhs);
    }
    if (a_nm1 != nullptr) {
      VecRestoreArrayRead(A_nm1, &a_nm1);
    }
    if (a_n != nullptr) {
      VecRestoreArrayRead(A_n, &a_n);
    }
    if (c_nm1 != nullptr) {
      VecRestoreArrayRead(C_nm1, &c_nm1);
    }
    VecRestoreArrayRead(C_n, &c_n);
    VecDestroy(&A_nm1);
    VecDestroy(&A_n);
    throw;
  }
  checkPetsc(VecRestoreArray(rhsLocal, &rhs), "VecRestoreArray(rhsLocal)");
  checkPetsc(VecRestoreArrayRead(A_nm1, &a_nm1), "VecRestoreArrayRead(A_nm1)");
  checkPetsc(VecRestoreArrayRead(A_n, &a_n), "VecRestoreArrayRead(A_n)");
  checkPetsc(VecRestoreArrayRead(C_nm1, &c_nm1), "VecRestoreArrayRead(C_nm1)");
  checkPetsc(VecRestoreArrayRead(C_n, &c_n), "VecRestoreArrayRead(C_n)");
  VecDestroy(&A_nm1);
  VecDestroy(&A_n);
}

void computeCHStartupRHS(const Grid &grid, const BoundaryConfig &boundary,
                         Vec C0, Vec u0, double dt, double Pe, double Cn,
                         Vec rhsLocal) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument(
        "computeCHStartupRHS requires dt > 0 and Pe != 0");
  }

  Vec A0 = grid.createScalarLocal();
  computeCHExplicitResidual(grid, boundary, C0, u0, Pe, Cn, A0);

  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *c0 = nullptr;
  const PetscScalar *a0 = nullptr;
  PetscScalar *rhs = nullptr;
  checkPetsc(VecGetArrayRead(C0, &c0), "VecGetArrayRead(C0)");
  try {
    checkPetsc(VecGetArrayRead(A0, &a0), "VecGetArrayRead(A0)");
    checkPetsc(VecGetArray(rhsLocal, &rhs), "VecGetArray(rhsLocal)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, rhs, i, j,
                  readCell(dm, c0, i, j) / dt + readCell(dm, a0, i, j));
      }
    }
  } catch (...) {
    if (rhs != nullptr) {
      VecRestoreArray(rhsLocal, &rhs);
    }
    if (a0 != nullptr) {
      VecRestoreArrayRead(A0, &a0);
    }
    VecRestoreArrayRead(C0, &c0);
    VecDestroy(&A0);
    throw;
  }
  checkPetsc(VecRestoreArray(rhsLocal, &rhs), "VecRestoreArray(rhsLocal)");
  checkPetsc(VecRestoreArrayRead(A0, &a0), "VecRestoreArrayRead(A0)");
  checkPetsc(VecRestoreArrayRead(C0, &c0), "VecRestoreArrayRead(C0)");
  VecDestroy(&A0);
}

CHSolveInfo solveCHStep(const Grid &grid, const BoundaryConfig &boundary,
                        Vec C_n, Vec C_nm1, Vec u_n, Vec u_nm1, double dt,
                        double Pe, double Cn, Vec C_np1) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument("solveCHStep requires dt > 0 and Pe != 0");
  }

  Vec rhsLocal = grid.createScalarLocal();
  try {
    computeCHRHS(grid, boundary, C_n, C_nm1, u_n, u_nm1, dt, Pe, Cn,
                 rhsLocal);
    const CHSolveInfo info = solveCHLinearSystemFFT(
        grid, boundary, 3.0 / (2.0 * dt), Pe, Cn, rhsLocal, C_np1);
    VecDestroy(&rhsLocal);
    return info;
  } catch (...) {
    VecDestroy(&rhsLocal);
    throw;
  }
}

CHSolveInfo solveCHStartupStep(const Grid &grid, const BoundaryConfig &boundary,
                               Vec C0, Vec u0, double dt, double Pe,
                               double Cn, Vec C1) {
  checkSingleRank(grid.scalarDM());
  validateCHBoundary(grid, boundary);
  if (dt <= 0.0 || Pe == 0.0) {
    throw std::invalid_argument(
        "solveCHStartupStep requires dt > 0 and Pe != 0");
  }

  Vec rhsLocal = grid.createScalarLocal();
  try {
    computeCHStartupRHS(grid, boundary, C0, u0, dt, Pe, Cn, rhsLocal);
    const CHSolveInfo info = solveCHLinearSystemFFT(
        grid, boundary, 1.0 / dt, Pe, Cn, rhsLocal, C1);
    VecDestroy(&rhsLocal);
    return info;
  } catch (...) {
    VecDestroy(&rhsLocal);
    throw;
  }
}

double computeMass(const Grid &grid, Vec CLocal) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(CLocal, &values), "VecGetArrayRead(CLocal)");
  double mass = 0.0;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        mass += PetscRealPart(readCell(dm, values, i, j)) * config.dx *
                config.dy;
      }
    }
  } catch (...) {
    VecRestoreArrayRead(CLocal, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(CLocal, &values),
             "VecRestoreArrayRead(CLocal)");
  return mass;
}

void initializeFirstStepHistory(const Grid &grid, Vec C0, Vec C_nm1) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *src = nullptr;
  PetscScalar *dst = nullptr;
  checkPetsc(VecGetArrayRead(C0, &src), "VecGetArrayRead(C0)");
  try {
    checkPetsc(VecGetArray(C_nm1, &dst), "VecGetArray(C_nm1)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, dst, i, j, readCell(dm, src, i, j));
      }
    }
  } catch (...) {
    if (dst != nullptr) {
      VecRestoreArray(C_nm1, &dst);
    }
    VecRestoreArrayRead(C0, &src);
    throw;
  }
  checkPetsc(VecRestoreArray(C_nm1, &dst), "VecRestoreArray(C_nm1)");
  checkPetsc(VecRestoreArrayRead(C0, &src), "VecRestoreArrayRead(C0)");
}

} // namespace ding2007
