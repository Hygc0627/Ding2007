#include "Boundary.hpp"
#include "Grid.hpp"
#include "InterfaceBenchmarks.hpp"
#include "SurfaceTension.hpp"

#include <petscsys.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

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

double sech4(double x) {
  const double c = std::cosh(x);
  return 1.0 / (c * c * c * c);
}

struct Bin {
  double sum_fr = 0.0;
  double sum_abs_fr = 0.0;
  int count = 0;
};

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
      throw std::runtime_error(
          "benchmark_static_droplet_surface_tension is single-core only");
    }

    const int n = getIntOption("-N", 256);
    const double radius = getRealOption("-radius", 0.2);
    const double Cn = getRealOption("-Cn", 0.01);
    const double cx = getRealOption("-cx", 0.5);
    const double cy = getRealOption("-cy", 0.5);
    const int nbins = getIntOption("-bins", 220);
    const std::string output_dir =
        getStringOption("-output_dir",
                        "artifacts/benchmarks/static_droplet_surface_tension");
    if (n <= 0 || radius <= 0.0 || Cn <= 0.0 || nbins <= 0) {
      throw std::invalid_argument("N, radius, Cn, and bins must be positive");
    }

    ding2007::GridConfig config;
    config.nx = n;
    config.ny = n;
    config.Lx = 1.0;
    config.Ly = 1.0;
    config.x_boundary = ding2007::BoundaryType::Periodic;
    config.y_boundary = ding2007::BoundaryType::Periodic;
    config.nghost = 3;
    ding2007::Grid grid(config, PETSC_COMM_WORLD);
    const auto boundary = periodicBoundary();

    Vec C = grid.createScalarLocal();
    Vec mu = grid.createScalarLocal();
    Vec force = grid.createVelocityLocal();
    ding2007::initializeTanhCircle(grid, C, cx, cy, radius, Cn, true);
    ding2007::computeChemicalPotentialForSurfaceTension(grid, boundary, C, Cn,
                                                        mu);
    ding2007::computeSurfaceTensionForce(grid, boundary, C, mu, force);

    const double rmax = 0.5;
    const double dr = rmax / static_cast<double>(nbins);
    std::vector<Bin> bins(static_cast<std::size_t>(nbins));

    double rms_normal = 0.0;
    double rms_tangential = 0.0;
    double max_abs_force = 0.0;
    double max_bulk_force = 0.0;
    int band_count = 0;

    const PetscScalar *f = nullptr;
    checkPetsc(VecGetArrayRead(force, &f), "VecGetArrayRead(force)");
    try {
      DM dm = grid.velocityDM();
      for (PetscInt j = 0; j < grid.config().ny; ++j) {
        const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
        for (PetscInt i = 0; i < grid.config().nx; ++i) {
          const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
          const double dx = x - cx;
          const double dy = y - cy;
          const double r = std::hypot(dx, dy);
          if (r <= 1.0e-14 || r >= rmax) {
            continue;
          }

          const double fx =
              0.5 * PetscRealPart(readU(dm, f, i, j) +
                                  readU(dm, f, i + 1, j));
          const double fy =
              0.5 * PetscRealPart(readV(dm, f, i, j) +
                                  readV(dm, f, i, j + 1));
          const double fr = (fx * dx + fy * dy) / r;
          const double ft = (-fx * dy + fy * dx) / r;
          const double mag = std::hypot(fx, fy);
          max_abs_force = std::max(max_abs_force, mag);
          if (std::abs(r - radius) > 6.0 * Cn) {
            max_bulk_force = std::max(max_bulk_force, mag);
          }
          if (std::abs(r - radius) <= 4.0 * Cn) {
            rms_normal += fr * fr;
            rms_tangential += ft * ft;
            ++band_count;
          }

          const int bin = std::min(nbins - 1, static_cast<int>(r / dr));
          bins[static_cast<std::size_t>(bin)].sum_fr += fr;
          bins[static_cast<std::size_t>(bin)].sum_abs_fr += std::abs(fr);
          bins[static_cast<std::size_t>(bin)].count += 1;
        }
      }
    } catch (...) {
      VecRestoreArrayRead(force, &f);
      throw;
    }
    checkPetsc(VecRestoreArrayRead(force, &f), "VecRestoreArrayRead(force)");

    double integral_fr = 0.0;
    double shape_num = 0.0;
    double shape_den = 0.0;
    double peak_radius = 0.0;
    double peak_abs_fr = 0.0;
    for (int b = 0; b < nbins; ++b) {
      if (bins[static_cast<std::size_t>(b)].count == 0) {
        continue;
      }
      const double r = (static_cast<double>(b) + 0.5) * dr;
      const double avg_fr =
          bins[static_cast<std::size_t>(b)].sum_fr /
          static_cast<double>(bins[static_cast<std::size_t>(b)].count);
      integral_fr += avg_fr * dr;
      if (std::abs(avg_fr) > peak_abs_fr) {
        peak_abs_fr = std::abs(avg_fr);
        peak_radius = r;
      }
      if (std::abs(r - radius) <= 5.0 * Cn) {
        const double s = r - radius;
        const double expected_fr =
            -(1.0 / (32.0 * radius)) *
            sech4(s / (2.0 * std::sqrt(2.0) * Cn));
        const double diff = avg_fr - expected_fr;
        shape_num += diff * diff;
        shape_den += expected_fr * expected_fr;
      }
    }

    const double sigma = std::sqrt(2.0) * Cn / 12.0;
    const double expected_jump = sigma / radius;
    const double measured_jump = -integral_fr;
    const double jump_rel_error =
        std::abs(measured_jump - expected_jump) / expected_jump;
    const double shape_l2_rel = std::sqrt(shape_num / shape_den);
    const double tangential_ratio =
        band_count > 0 ? std::sqrt(rms_tangential / rms_normal) : 0.0;
    const double bulk_ratio =
        max_abs_force > 0.0 ? max_bulk_force / max_abs_force : 0.0;

    std::filesystem::create_directories(output_dir);
    const std::string profile_path =
        (std::filesystem::path(output_dir) /
         ("profile_N" + std::to_string(n) + ".csv"))
            .string();
    std::ofstream profile(profile_path);
    if (!profile) {
      throw std::runtime_error("failed to open " + profile_path);
    }
    profile << std::setprecision(17);
    profile << "r,avg_fr,avg_abs_fr,expected_fr,count\n";
    for (int b = 0; b < nbins; ++b) {
      const double r = (static_cast<double>(b) + 0.5) * dr;
      double avg_fr = 0.0;
      double avg_abs_fr = 0.0;
      const int count = bins[static_cast<std::size_t>(b)].count;
      if (count > 0) {
        avg_fr = bins[static_cast<std::size_t>(b)].sum_fr /
                 static_cast<double>(count);
        avg_abs_fr = bins[static_cast<std::size_t>(b)].sum_abs_fr /
                     static_cast<double>(count);
      }
      const double expected_fr =
          -(1.0 / (32.0 * radius)) *
          sech4((r - radius) / (2.0 * std::sqrt(2.0) * Cn));
      profile << r << ',' << avg_fr << ',' << avg_abs_fr << ','
              << expected_fr << ',' << count << '\n';
    }

    const std::string diameter_path =
        (std::filesystem::path(output_dir) /
         ("diameter_profile_N" + std::to_string(n) + ".csv"))
            .string();
    std::ofstream diameter(diameter_path);
    if (!diameter) {
      throw std::runtime_error("failed to open " + diameter_path);
    }
    diameter << std::setprecision(17);
    diameter << "x,signed_distance,force_x,expected_force_x\n";
    const PetscInt center_j =
        std::min<PetscInt>(grid.config().ny - 1,
                           std::max<PetscInt>(
                               0, static_cast<PetscInt>(cy / grid.config().dy)));
    const PetscScalar *force_values = nullptr;
    checkPetsc(VecGetArrayRead(force, &force_values),
               "VecGetArrayRead(force diameter)");
    try {
      DM dm = grid.velocityDM();
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
        const double s = x - cx;
        const double r = std::abs(s);
        const double fx =
            0.5 * PetscRealPart(readU(dm, force_values, i, center_j) +
                                readU(dm, force_values, i + 1, center_j));
        double expected_fx = 0.0;
        if (r > 1.0e-14) {
          const double expected_fr =
              -(1.0 / (32.0 * radius)) *
              sech4((r - radius) / (2.0 * std::sqrt(2.0) * Cn));
          expected_fx = expected_fr * (s / r);
        }
        diameter << x << ',' << s << ',' << fx << ',' << expected_fx << '\n';
      }
    } catch (...) {
      VecRestoreArrayRead(force, &force_values);
      throw;
    }
    checkPetsc(VecRestoreArrayRead(force, &force_values),
               "VecRestoreArrayRead(force diameter)");

    const std::string summary_path =
        (std::filesystem::path(output_dir) /
         ("summary_N" + std::to_string(n) + ".txt"))
            .string();
    std::ofstream summary(summary_path);
    if (!summary) {
      throw std::runtime_error("failed to open " + summary_path);
    }
    summary << std::setprecision(17)
            << "N " << n << '\n'
            << "radius " << radius << '\n'
            << "Cn " << Cn << '\n'
            << "sigma_theory " << sigma << '\n'
            << "laplace_jump_theory " << expected_jump << '\n'
            << "laplace_jump_from_force " << measured_jump << '\n'
            << "laplace_jump_relative_error " << jump_rel_error << '\n'
            << "radial_shape_l2_relative_error " << shape_l2_rel << '\n'
            << "tangential_to_radial_rms_ratio " << tangential_ratio << '\n'
            << "bulk_to_peak_force_ratio " << bulk_ratio << '\n'
            << "peak_radius " << peak_radius << '\n'
            << "peak_radius_error " << std::abs(peak_radius - radius) << '\n'
            << "profile " << profile_path << '\n'
            << "diameter_profile " << diameter_path << '\n';

    std::cout << std::setprecision(10)
              << "static droplet surface tension\n"
              << "  N=" << n << " radius=" << radius << " Cn=" << Cn
              << '\n'
              << "  sigma_theory=" << sigma
              << " laplace_theory=" << expected_jump
              << " laplace_from_force=" << measured_jump
              << " rel_error=" << jump_rel_error << '\n'
              << "  radial_shape_l2_rel=" << shape_l2_rel
              << " tangential_ratio=" << tangential_ratio
              << " bulk_ratio=" << bulk_ratio << '\n'
              << "  peak_radius=" << peak_radius
              << " peak_radius_error=" << std::abs(peak_radius - radius)
              << '\n'
              << "  wrote " << profile_path << '\n'
              << "  wrote " << diameter_path << '\n';

    VecDestroy(&force);
    VecDestroy(&mu);
    VecDestroy(&C);
  } catch (const std::exception &ex) {
    std::cerr << "benchmark_static_droplet_surface_tension failure: "
              << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}
