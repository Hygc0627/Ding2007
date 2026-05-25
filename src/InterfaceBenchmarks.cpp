#include "InterfaceBenchmarks.hpp"

#include "Operators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ding2007 {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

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
    throw std::runtime_error("MPI_Comm_size failed during interface benchmark");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Interface benchmarks are currently single-core only");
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

void writeCell(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
               PetscScalar value) {
  writeAt(dm, values, i, j, DMSTAG_ELEMENT, value);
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

void copyCellValues(const Grid &grid, Vec src, Vec dst) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *src_values = nullptr;
  PetscScalar *dst_values = nullptr;
  checkPetsc(VecGetArrayRead(src, &src_values), "VecGetArrayRead(src)");
  try {
    checkPetsc(VecGetArray(dst, &dst_values), "VecGetArray(dst)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, dst_values, i, j, readCell(dm, src_values, i, j));
      }
    }
  } catch (...) {
    if (dst_values != nullptr) {
      VecRestoreArray(dst, &dst_values);
    }
    VecRestoreArrayRead(src, &src_values);
    throw;
  }
  checkPetsc(VecRestoreArray(dst, &dst_values), "VecRestoreArray(dst)");
  checkPetsc(VecRestoreArrayRead(src, &src_values), "VecRestoreArrayRead(src)");
}

double minCell(const Grid &grid, Vec C) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(C)");
  double result = std::numeric_limits<double>::infinity();
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        result = std::min(result, PetscRealPart(readCell(dm, values, i, j)));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(C)");
  return result;
}

double maxCell(const Grid &grid, Vec C) {
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(C)");
  double result = -std::numeric_limits<double>::infinity();
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        result = std::max(result, PetscRealPart(readCell(dm, values, i, j)));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(C)");
  return result;
}

} // namespace

void initializeTanhCircle(const Grid &grid, Vec C, double cx, double cy,
                          double radius, double Cn, bool insideIsOne) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
        const double profile =
            0.5 + 0.5 * std::tanh((radius - r) / (2.0 * std::sqrt(2.0) * Cn));
        writeCell(dm, values, i, j, insideIsOne ? profile : 1.0 - profile);
      }
    }
  } catch (...) {
    VecRestoreArray(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void initializeTanhStripe(const Grid &grid, Vec C, double y0, double Cn,
                          bool belowIsOne) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      const double signed_distance = belowIsOne ? y0 - y : y - y0;
      const double profile =
          0.5 + 0.5 * std::tanh(signed_distance / (2.0 * std::sqrt(2.0) * Cn));
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeCell(dm, values, i, j, profile);
      }
    }
  } catch (...) {
    VecRestoreArray(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void initializeTanhPerturbedStripe(const Grid &grid, Vec C, double y0,
                                   double amplitude, double wavenumber,
                                   double Cn, bool aboveIsOne) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        const double interface_y =
            y0 + amplitude * std::cos(2.0 * pi * wavenumber * x / config.Lx);
        const double signed_distance = aboveIsOne ? y - interface_y
                                                  : interface_y - y;
        const double profile =
            0.5 + 0.5 * std::tanh(signed_distance /
                                  (2.0 * std::sqrt(2.0) * Cn));
        writeCell(dm, values, i, j, profile);
      }
    }
  } catch (...) {
    VecRestoreArray(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void setConstantVelocity(const Grid &grid, Vec velocity, double U, double V) {
  checkSingleRank(grid.velocityDM());
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, values, face_i, j, U);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        writeV(dm, values, i, face_j, V);
      }
    }
  } catch (...) {
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

void setSolidBodyRotationVelocity(const Grid &grid, Vec velocity, double cx,
                                  double cy, double omega) {
  checkSingleRank(grid.velocityDM());
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        writeU(dm, values, face_i, j, -omega * (y - cy));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        writeV(dm, values, i, face_j, omega * (x - cx));
      }
    }
  } catch (...) {
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

void setVortexInBoxVelocity(const Grid &grid, Vec velocity, double t,
                            double T) {
  checkSingleRank(grid.velocityDM());
  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const double factor = std::cos(pi * t / T);
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const double x = static_cast<double>(face_i) * config.dx;
        writeU(dm, values, face_i, j,
               std::pow(std::sin(pi * x), 2) * std::sin(2.0 * pi * y) *
                   factor);
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const double y = static_cast<double>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        writeV(dm, values, i, face_j,
               -std::pow(std::sin(pi * y), 2) * std::sin(2.0 * pi * x) *
                   factor);
      }
    }
  } catch (...) {
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

double computeBenchmarkMass(const Grid &grid, Vec C) { return computeMass(grid, C); }

CenterOfMass computeCenterOfMass(const Grid &grid, Vec C) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(C)");
  double weighted_x = 0.0;
  double weighted_y = 0.0;
  double mass = 0.0;
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        const double c = PetscRealPart(readCell(dm, values, i, j));
        const double weight = c * config.dx * config.dy;
        weighted_x += x * weight;
        weighted_y += y * weight;
        mass += weight;
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(C)");
  if (mass == 0.0) {
    return {};
  }
  return {weighted_x / mass, weighted_y / mass};
}

double computeL2Difference(const Grid &grid, Vec A, Vec B) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  DM dm = grid.scalarDM();
  const PetscScalar *a = nullptr;
  const PetscScalar *b = nullptr;
  checkPetsc(VecGetArrayRead(A, &a), "VecGetArrayRead(A)");
  double sum = 0.0;
  try {
    checkPetsc(VecGetArrayRead(B, &b), "VecGetArrayRead(B)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double diff =
            PetscRealPart(readCell(dm, a, i, j) - readCell(dm, b, i, j));
        sum += diff * diff * config.dx * config.dy;
      }
    }
  } catch (...) {
    if (b != nullptr) {
      VecRestoreArrayRead(B, &b);
    }
    VecRestoreArrayRead(A, &a);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(B, &b), "VecRestoreArrayRead(B)");
  checkPetsc(VecRestoreArrayRead(A, &a), "VecRestoreArrayRead(A)");
  return std::sqrt(sum);
}

InterfaceMetric estimateInterfaceThicknessOrGradientMetric(const Grid &grid,
                                                           Vec C) {
  checkSingleRank(grid.scalarDM());
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  gradientCellToXFace(grid, C, gradx);
  gradientCellToYFace(grid, C, grady);

  const GridConfig &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *gx = nullptr;
  const PetscScalar *gy = nullptr;
  double max_grad = 0.0;
  checkPetsc(VecGetArrayRead(gradx, &gx), "VecGetArrayRead(gradx)");
  try {
    checkPetsc(VecGetArrayRead(grady, &gy), "VecGetArrayRead(grady)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        max_grad = std::max(
            max_grad,
            std::abs(PetscRealPart(face_i == 0
                                       ? readAt(dm, gx, 0, j, DMSTAG_LEFT)
                                       : readAt(dm, gx, face_i - 1, j,
                                                DMSTAG_RIGHT))));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        max_grad = std::max(
            max_grad,
            std::abs(PetscRealPart(face_j == 0
                                       ? readAt(dm, gy, i, 0, DMSTAG_DOWN)
                                       : readAt(dm, gy, i, face_j - 1,
                                                DMSTAG_UP))));
      }
    }
  } catch (...) {
    if (gy != nullptr) {
      VecRestoreArrayRead(grady, &gy);
    }
    VecRestoreArrayRead(gradx, &gx);
    VecDestroy(&grady);
    VecDestroy(&gradx);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(grady, &gy), "VecRestoreArrayRead(grady)");
  checkPetsc(VecRestoreArrayRead(gradx, &gx), "VecRestoreArrayRead(gradx)");
  VecDestroy(&grady);
  VecDestroy(&gradx);
  return {max_grad, max_grad > 0.0 ? 1.0 / max_grad : 0.0};
}

CHRunDiagnostics runCHOnlySteps(const Grid &grid,
                                const BoundaryConfig &boundary, Vec C,
                                Vec velocity, double dt, double Pe, double Cn,
                                int steps) {
  std::vector<Vec> velocities(static_cast<std::size_t>(std::max(steps, 0)),
                              velocity);
  return runCHOnlySteps(grid, boundary, C, dt, Pe, Cn, velocities);
}

CHRunDiagnostics runCHOnlySteps(const Grid &grid, const BoundaryConfig &boundary,
                                Vec C, double dt, double Pe, double Cn,
                                const std::vector<Vec> &velocity_history) {
  checkSingleRank(grid.scalarDM());
  CHRunDiagnostics diagnostics;
  diagnostics.initial_mass = computeMass(grid, C);
  if (velocity_history.empty()) {
    diagnostics.final_mass = diagnostics.initial_mass;
    diagnostics.min_C = minCell(grid, C);
    diagnostics.max_C = maxCell(grid, C);
    return diagnostics;
  }

  Vec C_nm1 = grid.createScalarLocal();
  Vec C_n = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  copyCellValues(grid, C, C_n);

  diagnostics.last_solve = solveCHStartupStep(
      grid, boundary, C_n, velocity_history.front(), dt, Pe, Cn, C_np1);
  copyCellValues(grid, C_n, C_nm1);
  copyCellValues(grid, C_np1, C_n);

  for (std::size_t step = 1; step < velocity_history.size(); ++step) {
    diagnostics.last_solve =
        solveCHStep(grid, boundary, C_n, C_nm1, velocity_history[step],
                    velocity_history[step - 1], dt, Pe, Cn, C_np1);
    copyCellValues(grid, C_n, C_nm1);
    copyCellValues(grid, C_np1, C_n);
  }

  copyCellValues(grid, C_n, C);
  diagnostics.final_mass = computeMass(grid, C);
  diagnostics.mass_error = diagnostics.final_mass - diagnostics.initial_mass;
  diagnostics.min_C = minCell(grid, C);
  diagnostics.max_C = maxCell(grid, C);

  VecDestroy(&C_np1);
  VecDestroy(&C_n);
  VecDestroy(&C_nm1);
  return diagnostics;
}

} // namespace ding2007
