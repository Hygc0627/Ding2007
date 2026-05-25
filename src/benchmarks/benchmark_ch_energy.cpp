#include "Boundary.hpp"
#include "CHSolver.hpp"
#include "Grid.hpp"
#include "InterfaceBenchmarks.hpp"
#include "Operators.hpp"

#include <petscsys.h>
#include <petscvec.h>

#include <algorithm>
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

constexpr PetscReal pi = 3.141592653589793238462643383279502884;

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

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i,
                     PetscInt j) {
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

PetscScalar readV(DM dm, const PetscScalar *values, PetscInt i,
                  PetscInt face_j) {
  if (face_j == 0) {
    return readAt(dm, values, i, 0, DMSTAG_DOWN);
  }
  return readAt(dm, values, i, face_j - 1, DMSTAG_UP);
}

enum class CaseKind { Stripe, Droplet };

struct CaseConfig {
  std::string name;
  CaseKind kind = CaseKind::Stripe;
  bool periodic_y = false;
};

struct Sample {
  int step = 0;
  double time = 0.0;
  double dt = 0.0;
  double mass = 0.0;
  double mass_error_abs = 0.0;
  double mass_error_rel = 0.0;
  double free_energy = 0.0;
  double min_C = 0.0;
  double max_C = 0.0;
  ding2007::CHSolveInfo solve;
};

ding2007::Grid makeGrid(PetscInt n, bool periodic_y) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = periodic_y ? ding2007::BoundaryType::Periodic
                                 : ding2007::BoundaryType::ZeroNormalGradient;
  return ding2007::Grid(config, PETSC_COMM_WORLD);
}

ding2007::BoundaryConfig makeBoundary(bool periodic_y) {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::Periodic;
  boundary.scalarRight = ding2007::ScalarBCType::Periodic;
  boundary.velocityLeft = ding2007::VelocityBCType::Periodic;
  boundary.velocityRight = ding2007::VelocityBCType::Periodic;
  if (periodic_y) {
    boundary.scalarBottom = ding2007::ScalarBCType::Periodic;
    boundary.scalarTop = ding2007::ScalarBCType::Periodic;
    boundary.velocityBottom = ding2007::VelocityBCType::Periodic;
    boundary.velocityTop = ding2007::VelocityBCType::Periodic;
  } else {
    boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
    boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
    boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
    boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  }
  return boundary;
}

void copyCellValues(const ding2007::Grid &grid, Vec src, Vec dst) {
  const PetscScalar *src_values = nullptr;
  PetscScalar *dst_values = nullptr;
  checkPetsc(VecGetArrayRead(src, &src_values), "VecGetArrayRead(src)");
  try {
    checkPetsc(VecGetArray(dst, &dst_values), "VecGetArray(dst)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), dst_values, i, j,
                  readCell(grid.scalarDM(), src_values, i, j));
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

void addDropletPerturbation(const ding2007::Grid &grid, Vec C,
                            double amplitude) {
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(C)");
  try {
    const auto &config = grid.config();
    for (PetscInt j = 0; j < config.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * config.dy;
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * config.dx;
        const double perturb =
            amplitude * std::sin(2.0 * pi * x) * std::sin(2.0 * pi * y);
        writeCell(grid.scalarDM(), values, i, j,
                  readCell(grid.scalarDM(), values, i, j) + perturb);
      }
    }
  } catch (...) {
    VecRestoreArray(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(C)");
}

void initializeCase(const ding2007::Grid &grid, const CaseConfig &case_config,
                    double Cn, Vec C) {
  if (case_config.kind == CaseKind::Stripe) {
    ding2007::initializeTanhStripe(grid, C, 0.5, Cn, true);
  } else {
    ding2007::initializeTanhCircle(grid, C, 0.5, 0.5, 0.18, Cn, true);
    addDropletPerturbation(grid, C, 0.01);
  }
}

std::pair<double, double> minMaxCell(const ding2007::Grid &grid, Vec C) {
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(C)");
  double min_c = std::numeric_limits<double>::infinity();
  double max_c = -std::numeric_limits<double>::infinity();
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        const double c = PetscRealPart(readCell(grid.scalarDM(), values, i, j));
        min_c = std::min(min_c, c);
        max_c = std::max(max_c, c);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(C)");
  return {min_c, max_c};
}

double computeBulkPotential(double C) {
  return 0.25 * C * C * (1.0 - C) * (1.0 - C);
}

double computeFreeEnergy(const ding2007::Grid &grid,
                         const ding2007::BoundaryConfig &boundary, Vec C,
                         double Cn) {
  Vec gradx = grid.createVelocityLocal();
  Vec grady = grid.createVelocityLocal();
  checkPetsc(VecSet(gradx, 0.0), "VecSet(gradx)");
  checkPetsc(VecSet(grady, 0.0), "VecSet(grady)");
  ding2007::fillScalarGhosts(grid, boundary, C);
  ding2007::gradientCellToXFace(grid, C, gradx);
  ding2007::gradientCellToYFace(grid, C, grady);

  const auto &config = grid.config();
  double energy = 0.0;
  const PetscScalar *c_values = nullptr;
  const PetscScalar *gx_values = nullptr;
  const PetscScalar *gy_values = nullptr;
  checkPetsc(VecGetArrayRead(C, &c_values), "VecGetArrayRead(C)");
  try {
    checkPetsc(VecGetArrayRead(gradx, &gx_values), "VecGetArrayRead(gradx)");
    checkPetsc(VecGetArrayRead(grady, &gy_values), "VecGetArrayRead(grady)");
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double Cij =
            PetscRealPart(readCell(grid.scalarDM(), c_values, i, j));
        energy += computeBulkPotential(Cij) * config.dx * config.dy;
      }
    }
    const PetscInt x_faces = config.x_boundary == ding2007::BoundaryType::Periodic
                                 ? config.nx
                                 : config.nx + 1;
    const PetscInt y_faces = config.y_boundary == ding2007::BoundaryType::Periodic
                                 ? config.ny
                                 : config.ny + 1;
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt face_i = 0; face_i < x_faces; ++face_i) {
        const double gx =
            PetscRealPart(readU(grid.velocityDM(), gx_values, face_i, j));
        energy += 0.5 * Cn * Cn * gx * gx * config.dx * config.dy;
      }
    }
    for (PetscInt face_j = 0; face_j < y_faces; ++face_j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double gy =
            PetscRealPart(readV(grid.velocityDM(), gy_values, i, face_j));
        energy += 0.5 * Cn * Cn * gy * gy * config.dx * config.dy;
      }
    }
  } catch (...) {
    if (gy_values != nullptr) {
      VecRestoreArrayRead(grady, &gy_values);
    }
    if (gx_values != nullptr) {
      VecRestoreArrayRead(gradx, &gx_values);
    }
    VecRestoreArrayRead(C, &c_values);
    VecDestroy(&grady);
    VecDestroy(&gradx);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(grady, &gy_values), "VecRestoreArrayRead(grady)");
  checkPetsc(VecRestoreArrayRead(gradx, &gx_values), "VecRestoreArrayRead(gradx)");
  checkPetsc(VecRestoreArrayRead(C, &c_values), "VecRestoreArrayRead(C)");
  VecDestroy(&grady);
  VecDestroy(&gradx);
  return energy;
}

Sample makeSample(const ding2007::Grid &grid,
                  const ding2007::BoundaryConfig &boundary, Vec C, double Cn,
                  int step, double time, double dt, double initial_mass,
                  const ding2007::CHSolveInfo &info) {
  const double mass = ding2007::computeMass(grid, C);
  const double mass_error_abs = mass - initial_mass;
  const double mass_error_rel =
      initial_mass != 0.0 ? mass_error_abs / initial_mass : mass_error_abs;
  const auto [min_c, max_c] = minMaxCell(grid, C);
  Sample sample;
  sample.step = step;
  sample.time = time;
  sample.dt = dt;
  sample.mass = mass;
  sample.mass_error_abs = mass_error_abs;
  sample.mass_error_rel = mass_error_rel;
  sample.free_energy = computeFreeEnergy(grid, boundary, C, Cn);
  sample.min_C = min_c;
  sample.max_C = max_c;
  sample.solve = info;
  return sample;
}

void writeCsv(const std::filesystem::path &path,
              const std::vector<Sample> &samples) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path.string());
  }
  out << std::setprecision(17);
  out << "step,time,dt,mass,mass_error_abs,mass_error_rel,free_energy,"
         "min_C,max_C,ch_ksp_reason,ch_ksp_iterations,ch_ksp_residual\n";
  for (const Sample &sample : samples) {
    out << sample.step << ',' << sample.time << ',' << sample.dt << ','
        << sample.mass << ',' << sample.mass_error_abs << ','
        << sample.mass_error_rel << ',' << sample.free_energy << ','
        << sample.min_C << ',' << sample.max_C << ','
        << static_cast<int>(sample.solve.reason) << ','
        << sample.solve.iterations << ',' << sample.solve.residual_norm << '\n';
  }
}

std::vector<Sample> runCase(const CaseConfig &case_config, PetscInt n, int steps,
                            double dt, double Pe) {
  ding2007::Grid grid = makeGrid(n, case_config.periodic_y);
  ding2007::BoundaryConfig boundary = makeBoundary(case_config.periodic_y);
  ding2007::validateBoundaryConfig(grid, boundary);
  const double h = std::min(grid.config().dx, grid.config().dy);
  const double Cn = 2.0 * h;

  Vec C_nm1 = grid.createScalarLocal();
  Vec C_n = grid.createScalarLocal();
  Vec C_np1 = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  checkPetsc(VecSet(C_nm1, 0.0), "VecSet(C_nm1)");
  checkPetsc(VecSet(C_n, 0.0), "VecSet(C_n)");
  checkPetsc(VecSet(C_np1, 0.0), "VecSet(C_np1)");
  ding2007::setConstantVelocity(grid, velocity, 0.0, 0.0);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);

  initializeCase(grid, case_config, Cn, C_n);
  copyCellValues(grid, C_n, C_nm1);

  const double initial_mass = ding2007::computeMass(grid, C_n);
  std::vector<Sample> samples;
  samples.reserve(static_cast<std::size_t>(steps + 1));
  samples.push_back(makeSample(grid, boundary, C_n, Cn, 0, 0.0, dt,
                               initial_mass, {}));

  for (int step = 1; step <= steps; ++step) {
    ding2007::CHSolveInfo info;
    if (step == 1) {
      info = ding2007::solveCHStartupStep(grid, boundary, C_n, velocity, dt, Pe,
                                          Cn, C_np1);
    } else {
      info = ding2007::solveCHStep(grid, boundary, C_n, C_nm1, velocity,
                                   velocity, dt, Pe, Cn, C_np1);
    }
    copyCellValues(grid, C_n, C_nm1);
    copyCellValues(grid, C_np1, C_n);
    samples.push_back(makeSample(grid, boundary, C_n, Cn, step, step * dt, dt,
                                 initial_mass, info));
  }

  VecDestroy(&velocity);
  VecDestroy(&C_np1);
  VecDestroy(&C_n);
  VecDestroy(&C_nm1);
  return samples;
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
      throw std::runtime_error(
          "benchmark_ch_energy is single-core only; run with one MPI rank");
    }

    char output_dir_buffer[PETSC_MAX_PATH_LEN] =
        "artifacts/benchmarks/ch_energy";
    PetscBool output_set = PETSC_FALSE;
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-output_dir",
                                     output_dir_buffer,
                                     sizeof(output_dir_buffer), &output_set),
               "PetscOptionsGetString(-output_dir)");
    PetscInt steps = 20;
    checkPetsc(PetscOptionsGetInt(nullptr, nullptr, "-steps", &steps, nullptr),
               "PetscOptionsGetInt(-steps)");
    PetscReal dt = 5.0e-5;
    PetscReal Pe = 100.0;
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-dt", &dt, nullptr),
               "PetscOptionsGetReal(-dt)");
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-Pe", &Pe, nullptr),
               "PetscOptionsGetReal(-Pe)");
    if (steps < 0 || dt <= 0.0 || Pe <= 0.0) {
      throw std::invalid_argument("benchmark_ch_energy requires steps>=0, dt>0, Pe>0");
    }

    const std::filesystem::path output_dir(output_dir_buffer);
    const std::vector<CaseConfig> cases = {
        {"stripe", CaseKind::Stripe, false},
        {"droplet", CaseKind::Droplet, true},
    };
    const std::vector<PetscInt> grids = {64, 128};
    for (const CaseConfig &case_config : cases) {
      for (PetscInt n : grids) {
        std::vector<Sample> samples = runCase(case_config, n, steps, dt, Pe);
        const std::filesystem::path path =
            output_dir /
            ("ch_energy_" + case_config.name + "_N" + std::to_string(n) +
             ".csv");
        writeCsv(path, samples);
        const Sample &last = samples.back();
        std::cout << case_config.name << " N=" << n
                  << " steps=" << steps
                  << " mass_rel=" << last.mass_error_rel
                  << " E0=" << samples.front().free_energy
                  << " Efinal=" << last.free_energy
                  << " minC=" << last.min_C << " maxC=" << last.max_C
                  << " ch_iters=" << last.solve.iterations << '\n';
      }
    }
  } catch (const std::exception &ex) {
    std::cerr << "benchmark_ch_energy exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  ierr = PetscFinalize();
  return static_cast<int>(ierr);
}

