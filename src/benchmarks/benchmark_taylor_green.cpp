#include "Boundary.hpp"
#include "Grid.hpp"
#include "StokesProjectionStep.hpp"

#include <petscsys.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double two_pi = 2.0 * pi;

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                             std::to_string(ierr));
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

int getIntOption(const char *name, int default_value) {
  PetscInt value = default_value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetInt(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetInt");
  return static_cast<int>(value);
}

double getRealOption(const char *name, double default_value) {
  PetscReal value = default_value;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetReal(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetReal");
  return static_cast<double>(value);
}

bool getBoolOption(const char *name, bool default_value) {
  PetscBool value = default_value ? PETSC_TRUE : PETSC_FALSE;
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetBool(nullptr, nullptr, name, &value, &set),
             "PetscOptionsGetBool");
  return value == PETSC_TRUE;
}

std::string getStringOption(const char *name, const std::string &default_value) {
  char buffer[512];
  PetscBool set = PETSC_FALSE;
  checkPetsc(PetscOptionsGetString(nullptr, nullptr, name, buffer,
                                   sizeof(buffer), &set),
             "PetscOptionsGetString");
  return set == PETSC_TRUE ? std::string(buffer) : default_value;
}

ding2007::BoundaryConfig periodicBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.scalarBottom = ding2007::ScalarBCType::Periodic;
  boundary.scalarTop = ding2007::ScalarBCType::Periodic;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  boundary.velocityBottom = ding2007::VelocityBCType::Periodic;
  boundary.velocityTop = ding2007::VelocityBCType::Periodic;
  return boundary;
}

void fillCellConstant(const ding2007::Grid &grid, Vec field, double value) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(field, &values), "VecGetArray(cell constant)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(dm, values, i, j, value);
      }
    }
  } catch (...) {
    VecRestoreArray(field, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(field, &values), "VecRestoreArray(cell constant)");
}

double decay(double t, double Re) {
  return std::exp(-8.0 * pi * pi * t / Re);
}

double exactU(double x, double y, double t, double Re) {
  return std::sin(two_pi * x) * std::cos(two_pi * y) * decay(t, Re);
}

double exactV(double x, double y, double t, double Re) {
  return -std::cos(two_pi * x) * std::sin(two_pi * y) * decay(t, Re);
}

void fillTaylorGreenVelocity(const ding2007::Grid &grid, Vec velocity,
                             double t, double Re) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  try {
    const auto &config = grid.config();
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const double x = static_cast<double>(face_i) * config.dx;
        writeU(dm, values, face_i, j, exactU(x, y, t, Re));
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const double y = static_cast<double>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        writeV(dm, values, i, face_j, exactV(x, y, t, Re));
      }
    }
  } catch (...) {
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

void zeroVelocity(const ding2007::Grid &grid, Vec velocity) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(zero velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(zero velocity)");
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
    VecRestoreArray(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(zero velocity)");
}

struct VelocityError {
  double l2 = 0.0;
  double relative_l2 = 0.0;
  double linf = 0.0;
};

struct TaylorGreenRunResult {
  int steps = 0;
  double actual_final_time = 0.0;
  VelocityError error;
  double max_divergence = 0.0;
  ding2007::StokesProjectionStepInfo last_info;
};

VelocityError computeVelocityError(const ding2007::Grid &grid, Vec velocity,
                                   double t, double Re) {
  const auto &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *values = nullptr;
  double error_sum = 0.0;
  double exact_sum = 0.0;
  double measure = 0.0;
  double linf = 0.0;
  checkPetsc(VecGetArrayRead(velocity, &values), "VecGetArrayRead(error)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const double x = static_cast<double>(face_i) * config.dx;
        const double exact = exactU(x, y, t, Re);
        const double error = PetscRealPart(readU(dm, values, face_i, j)) - exact;
        error_sum += error * error;
        exact_sum += exact * exact;
        linf = std::max(linf, std::abs(error));
        measure += 1.0;
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      const double y = static_cast<double>(face_j) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        const double exact = exactV(x, y, t, Re);
        const double error = PetscRealPart(readV(dm, values, i, face_j)) - exact;
        error_sum += error * error;
        exact_sum += exact * exact;
        linf = std::max(linf, std::abs(error));
        measure += 1.0;
      }
    }
  } catch (...) {
    VecRestoreArrayRead(velocity, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(velocity, &values), "VecRestoreArrayRead(error)");
  return {std::sqrt(error_sum / measure), std::sqrt(error_sum / exact_sum),
          linf};
}

VelocityError computeVelocityDifference(const ding2007::Grid &grid, Vec lhs,
                                        Vec rhs) {
  const auto &config = grid.config();
  DM dm = grid.velocityDM();
  const PetscScalar *lhs_values = nullptr;
  const PetscScalar *rhs_values = nullptr;
  double error_sum = 0.0;
  double reference_sum = 0.0;
  double measure = 0.0;
  double linf = 0.0;
  checkPetsc(VecGetArrayRead(lhs, &lhs_values),
             "VecGetArrayRead(lhs velocity)");
  try {
    checkPetsc(VecGetArrayRead(rhs, &rhs_values),
               "VecGetArrayRead(rhs velocity)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i <= config.nx; ++face_i) {
        const double reference =
            PetscRealPart(readU(dm, rhs_values, face_i, j));
        const double error =
            PetscRealPart(readU(dm, lhs_values, face_i, j)) - reference;
        error_sum += error * error;
        reference_sum += reference * reference;
        linf = std::max(linf, std::abs(error));
        measure += 1.0;
      }
    }
    for (PetscInt face_j = 0; face_j <= config.ny; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double reference =
            PetscRealPart(readV(dm, rhs_values, i, face_j));
        const double error =
            PetscRealPart(readV(dm, lhs_values, i, face_j)) - reference;
        error_sum += error * error;
        reference_sum += reference * reference;
        linf = std::max(linf, std::abs(error));
        measure += 1.0;
      }
    }
  } catch (...) {
    if (rhs_values != nullptr) {
      VecRestoreArrayRead(rhs, &rhs_values);
    }
    VecRestoreArrayRead(lhs, &lhs_values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(rhs, &rhs_values),
             "VecRestoreArrayRead(rhs velocity)");
  checkPetsc(VecRestoreArrayRead(lhs, &lhs_values),
             "VecRestoreArrayRead(lhs velocity)");
  const double relative =
      reference_sum > 0.0 ? std::sqrt(error_sum / reference_sum) : 0.0;
  return {std::sqrt(error_sum / measure), relative, linf};
}

void copyVelocity(const ding2007::Grid &grid, Vec src, Vec dst,
                  const char *operation) {
  (void)grid;
  checkPetsc(VecCopy(src, dst), operation);
}

TaylorGreenRunResult runTaylorGreenSimulation(const ding2007::Grid &grid,
                                              const ding2007::BoundaryConfig &boundary,
                                              double dt, double final_time,
                                              double Re,
                                              Vec final_velocity) {
  const int steps =
      std::max(1, static_cast<int>(std::llround(final_time / dt)));
  const double actual_final_time = steps * dt;

  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec u_nm1 = grid.createVelocityLocal();
  Vec u_n = grid.createVelocityLocal();
  Vec u_star = grid.createVelocityLocal();
  Vec u_np1 = grid.createVelocityLocal();
  Vec pressure = grid.createScalarLocal();
  Vec force = grid.createVelocityLocal();
  Vec body = grid.createVelocityLocal();

  TaylorGreenRunResult result;
  result.steps = steps;
  result.actual_final_time = actual_final_time;

  try {
    fillCellConstant(grid, rho, 1.0);
    fillCellConstant(grid, eta, 1.0);
    fillTaylorGreenVelocity(grid, u_nm1, -dt, Re);
    fillTaylorGreenVelocity(grid, u_n, 0.0, Re);
    zeroVelocity(grid, force);
    zeroVelocity(grid, body);
    checkPetsc(VecSet(pressure, 0.0), "VecSet(pressure)");

    double time = 0.0;
    for (int step = 0; step < steps; ++step) {
      result.last_info = ding2007::solveFullMomentumProjectionStep(
          grid, boundary, rho, eta, u_n, u_nm1, force, body, dt, Re, u_star,
          pressure, u_np1);
      copyVelocity(grid, u_n, u_nm1, "VecCopy(u_n,u_nm1)");
      copyVelocity(grid, u_np1, u_n, "VecCopy(u_np1,u_n)");
      time += dt;
    }

    result.error = computeVelocityError(grid, u_n, time, Re);
    result.max_divergence = ding2007::computeMaxDivergence(grid, u_n);
    if (final_velocity != nullptr) {
      copyVelocity(grid, u_n, final_velocity, "VecCopy(final velocity)");
    }
  } catch (...) {
    VecDestroy(&body);
    VecDestroy(&force);
    VecDestroy(&pressure);
    VecDestroy(&u_np1);
    VecDestroy(&u_star);
    VecDestroy(&u_n);
    VecDestroy(&u_nm1);
    VecDestroy(&eta);
    VecDestroy(&rho);
    throw;
  }

  VecDestroy(&body);
  VecDestroy(&force);
  VecDestroy(&pressure);
  VecDestroy(&u_np1);
  VecDestroy(&u_star);
  VecDestroy(&u_n);
  VecDestroy(&u_nm1);
  VecDestroy(&eta);
  VecDestroy(&rho);
  return result;
}

double orderFromErrors(double coarse_error, double fine_error) {
  if (coarse_error <= 0.0 || fine_error <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::log(coarse_error / fine_error) / std::log(2.0);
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
      throw std::runtime_error("MPI_Comm_size failed");
    }
    if (mpi_size != 1) {
      throw std::runtime_error("Taylor-Green benchmark is single-core only");
    }

    const int n = getIntOption("-N", 16);
    const double dt = getRealOption("-dt", 1.0e-3);
    const double final_time = getRealOption("-T", 1.0e-2);
    const double Re = getRealOption("-Re", 100.0);
    const std::string output =
        getStringOption("-output",
                        "artifacts/benchmarks/taylor_green/taylor_green.csv");
    const std::string mode = getStringOption("-mode", "single");
    const int levels = getIntOption("-levels", 4);
    const bool append = getBoolOption("-append", false);
    if (n <= 0 || dt <= 0.0 || final_time <= 0.0 || Re <= 0.0) {
      throw std::invalid_argument("N, dt, T, and Re must be positive");
    }

    ding2007::GridConfig config;
    config.nx = n;
    config.ny = n;
    config.Lx = 1.0;
    config.Ly = 1.0;
    config.nghost = 3;
    config.x_boundary = ding2007::BoundaryType::Periodic;
    config.y_boundary = ding2007::BoundaryType::Periodic;
    ding2007::Grid grid(config, PETSC_COMM_WORLD);
    const auto boundary = periodicBoundary();

    const std::filesystem::path output_path(output);
    if (output_path.has_parent_path()) {
      std::filesystem::create_directories(output_path.parent_path());
    }
    const bool write_header = !append || !std::filesystem::exists(output_path);
    std::ofstream out(output, append ? std::ios::app : std::ios::out);
    if (!out) {
      throw std::runtime_error("failed to open " + output);
    }
    out << std::setprecision(17);

    if (mode == "single") {
      const TaylorGreenRunResult result =
          runTaylorGreenSimulation(grid, boundary, dt, final_time, Re, nullptr);
      if (write_header) {
        out << "N,dt,T,actual_T,steps,Re,velocity_l2,velocity_relative_l2,"
               "velocity_linf,max_divergence,momentum_iterations,"
               "momentum_residual,projection_iterations,projection_residual\n";
      }
      out << n << ',' << dt << ',' << final_time << ','
          << result.actual_final_time << ',' << result.steps << ',' << Re << ','
          << result.error.l2 << ',' << result.error.relative_l2 << ','
          << result.error.linf << ',' << result.max_divergence << ','
          << result.last_info.momentum.iterations << ','
          << result.last_info.momentum.residualNorm << ','
          << result.last_info.projection.iterations << ','
          << result.last_info.projection.residualNorm << '\n';

      std::cout << std::setprecision(10)
                << "Taylor-Green N=" << n << " dt=" << dt
                << " T=" << result.actual_final_time << " Re=" << Re
                << " rel_l2=" << result.error.relative_l2
                << " linf=" << result.error.linf
                << " max_div=" << result.max_divergence << '\n'
                << "  wrote " << output << '\n';
    } else if (mode == "self_convergence") {
      if (levels < 3) {
        throw std::invalid_argument(
            "self_convergence mode requires -levels >= 3");
      }
      if (write_header) {
        out << "N,T,Re,level,dt_coarse,dt_fine,actual_T_coarse,"
               "actual_T_fine,steps_coarse,steps_fine,difference_l2,"
               "difference_relative_l2,difference_linf,order_l2,"
               "order_relative_l2,order_linf,coarse_exact_relative_l2,"
               "fine_exact_relative_l2,coarse_max_divergence,"
               "fine_max_divergence\n";
      }

      std::vector<double> dts;
      std::vector<Vec> final_velocities;
      std::vector<TaylorGreenRunResult> results;
      dts.reserve(static_cast<std::size_t>(levels));
      final_velocities.reserve(static_cast<std::size_t>(levels));
      results.reserve(static_cast<std::size_t>(levels));

      try {
        for (int level = 0; level < levels; ++level) {
          dts.push_back(dt / std::pow(2.0, level));
          Vec final_velocity = grid.createVelocityLocal();
          final_velocities.push_back(final_velocity);
          results.push_back(runTaylorGreenSimulation(
              grid, boundary, dts.back(), final_time, Re, final_velocity));
          std::cout << std::setprecision(10)
                    << "Taylor-Green self run level=" << level << " N=" << n
                    << " dt=" << dts.back()
                    << " T=" << results.back().actual_final_time
                    << " rel_l2=" << results.back().error.relative_l2 << '\n';
        }

        double previous_l2 = std::numeric_limits<double>::quiet_NaN();
        double previous_relative_l2 =
            std::numeric_limits<double>::quiet_NaN();
        double previous_linf = std::numeric_limits<double>::quiet_NaN();
        for (int level = 0; level < levels - 1; ++level) {
          const VelocityError difference = computeVelocityDifference(
              grid, final_velocities[static_cast<std::size_t>(level)],
              final_velocities[static_cast<std::size_t>(level + 1)]);
          const double order_l2 =
              level == 0 ? std::numeric_limits<double>::quiet_NaN()
                         : orderFromErrors(previous_l2, difference.l2);
          const double order_relative_l2 =
              level == 0
                  ? std::numeric_limits<double>::quiet_NaN()
                  : orderFromErrors(previous_relative_l2,
                                    difference.relative_l2);
          const double order_linf =
              level == 0 ? std::numeric_limits<double>::quiet_NaN()
                         : orderFromErrors(previous_linf, difference.linf);

          const auto &coarse = results[static_cast<std::size_t>(level)];
          const auto &fine = results[static_cast<std::size_t>(level + 1)];
          out << n << ',' << final_time << ',' << Re << ',' << level << ','
              << dts[static_cast<std::size_t>(level)] << ','
              << dts[static_cast<std::size_t>(level + 1)] << ','
              << coarse.actual_final_time << ',' << fine.actual_final_time
              << ',' << coarse.steps << ',' << fine.steps << ','
              << difference.l2 << ',' << difference.relative_l2 << ','
              << difference.linf << ',' << order_l2 << ','
              << order_relative_l2 << ',' << order_linf << ','
              << coarse.error.relative_l2 << ',' << fine.error.relative_l2
              << ',' << coarse.max_divergence << ',' << fine.max_divergence
              << '\n';

          previous_l2 = difference.l2;
          previous_relative_l2 = difference.relative_l2;
          previous_linf = difference.linf;
        }

        for (Vec &vec : final_velocities) {
          VecDestroy(&vec);
        }
      } catch (...) {
        for (Vec &vec : final_velocities) {
          VecDestroy(&vec);
        }
        throw;
      }

      std::cout << "  wrote " << output << '\n';
    } else {
      throw std::invalid_argument("unknown -mode '" + mode +
                                  "'; expected single or self_convergence");
    }
  } catch (const std::exception &ex) {
    std::cerr << "benchmark_taylor_green failure: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
