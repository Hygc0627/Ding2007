#include "Boundary.hpp"
#include "Grid.hpp"
#include "InterfaceBenchmarks.hpp"
#include "WENO5.hpp"

#include <petscsys.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double quiet_nan = std::numeric_limits<double>::quiet_NaN();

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

void copyCells(const ding2007::Grid &grid, Vec src, Vec dst) {
  const PetscScalar *s = nullptr;
  PetscScalar *d = nullptr;
  checkPetsc(VecGetArrayRead(src, &s), "VecGetArrayRead(copy src)");
  try {
    checkPetsc(VecGetArray(dst, &d), "VecGetArray(copy dst)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), d, i, j, readCell(grid.scalarDM(), s, i, j));
      }
    }
  } catch (...) {
    if (d != nullptr) {
      VecRestoreArray(dst, &d);
    }
    VecRestoreArrayRead(src, &s);
    throw;
  }
  checkPetsc(VecRestoreArray(dst, &d), "VecRestoreArray(copy dst)");
  checkPetsc(VecRestoreArrayRead(src, &s), "VecRestoreArrayRead(copy src)");
}

void axpbyCells(const ding2007::Grid &grid, double a, Vec x, double b, Vec y,
                Vec out) {
  const PetscScalar *xv = nullptr;
  const PetscScalar *yv = nullptr;
  PetscScalar *ov = nullptr;
  checkPetsc(VecGetArrayRead(x, &xv), "VecGetArrayRead(axpby x)");
  try {
    checkPetsc(VecGetArrayRead(y, &yv), "VecGetArrayRead(axpby y)");
    checkPetsc(VecGetArray(out, &ov), "VecGetArray(axpby out)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), ov, i, j,
                  a * readCell(grid.scalarDM(), xv, i, j) +
                      b * readCell(grid.scalarDM(), yv, i, j));
      }
    }
  } catch (...) {
    if (ov != nullptr) {
      VecRestoreArray(out, &ov);
    }
    if (yv != nullptr) {
      VecRestoreArrayRead(y, &yv);
    }
    VecRestoreArrayRead(x, &xv);
    throw;
  }
  checkPetsc(VecRestoreArray(out, &ov), "VecRestoreArray(axpby out)");
  checkPetsc(VecRestoreArrayRead(y, &yv), "VecRestoreArrayRead(axpby y)");
  checkPetsc(VecRestoreArrayRead(x, &xv), "VecRestoreArrayRead(axpby x)");
}

void addScaledCells(const ding2007::Grid &grid, Vec x, double scale, Vec rhs,
                    Vec out) {
  const PetscScalar *xv = nullptr;
  const PetscScalar *rv = nullptr;
  PetscScalar *ov = nullptr;
  checkPetsc(VecGetArrayRead(x, &xv), "VecGetArrayRead(add x)");
  try {
    checkPetsc(VecGetArrayRead(rhs, &rv), "VecGetArrayRead(add rhs)");
    checkPetsc(VecGetArray(out, &ov), "VecGetArray(add out)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), ov, i, j,
                  readCell(grid.scalarDM(), xv, i, j) +
                      scale * readCell(grid.scalarDM(), rv, i, j));
      }
    }
  } catch (...) {
    if (ov != nullptr) {
      VecRestoreArray(out, &ov);
    }
    if (rv != nullptr) {
      VecRestoreArrayRead(rhs, &rv);
    }
    VecRestoreArrayRead(x, &xv);
    throw;
  }
  checkPetsc(VecRestoreArray(out, &ov), "VecRestoreArray(add out)");
  checkPetsc(VecRestoreArrayRead(rhs, &rv), "VecRestoreArrayRead(add rhs)");
  checkPetsc(VecRestoreArrayRead(x, &xv), "VecRestoreArrayRead(add x)");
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

ding2007::BoundaryConfig wallBoundary() {
  ding2007::BoundaryConfig boundary;
  boundary.scalarLeft = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarRight = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarBottom = ding2007::ScalarBCType::NeumannZero;
  boundary.scalarTop = ding2007::ScalarBCType::NeumannZero;
  boundary.velocityLeft = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityRight = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityBottom = ding2007::VelocityBCType::FreeSlipNoPenetration;
  boundary.velocityTop = ding2007::VelocityBCType::FreeSlipNoPenetration;
  return boundary;
}

bool isWallCase(const std::string &case_name) { return case_name == "vortex"; }

ding2007::Grid makeGrid(PetscInt n, bool wall_case) {
  ding2007::GridConfig config;
  config.nx = n;
  config.ny = n;
  config.Lx = 1.0;
  config.Ly = 1.0;
  config.nghost = 3;
  config.x_boundary = wall_case ? ding2007::BoundaryType::ZeroNormalGradient
                                : ding2007::BoundaryType::Periodic;
  config.y_boundary = wall_case ? ding2007::BoundaryType::ZeroNormalGradient
                                : ding2007::BoundaryType::Periodic;
  return ding2007::Grid(config);
}

double rectangleSignedDistancePositiveInside(double x, double y, double xmin,
                                             double xmax, double ymin,
                                             double ymax) {
  const bool inside = x >= xmin && x <= xmax && y >= ymin && y <= ymax;
  if (inside) {
    return std::min({x - xmin, xmax - x, y - ymin, ymax - y});
  }
  const double dx = std::max({xmin - x, 0.0, x - xmax});
  const double dy = std::max({ymin - y, 0.0, y - ymax});
  return -std::sqrt(dx * dx + dy * dy);
}

void initializeZalesak(const ding2007::Grid &grid, Vec C, double Cn) {
  const double cx = 0.5;
  const double cy = 0.75;
  const double radius = 0.15;
  const double slot_width = 0.05;
  const double slot_length = 0.25;
  const double slot_xmin = cx - 0.5 * slot_width;
  const double slot_xmax = cx + 0.5 * slot_width;
  const double slot_ymin = cy - radius;
  const double slot_ymax = slot_ymin + slot_length;

  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(C, &values), "VecGetArray(zalesak)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
        const double disk =
            radius - std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
        const double slot = rectangleSignedDistancePositiveInside(
            x, y, slot_xmin, slot_xmax, slot_ymin, slot_ymax);
        const double phi = std::min(disk, -slot);
        const double c =
            0.5 + 0.5 * std::tanh(phi / (2.0 * std::sqrt(2.0) * Cn));
        writeCell(grid.scalarDM(), values, i, j, c);
      }
    }
  } catch (...) {
    VecRestoreArray(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArray(C, &values), "VecRestoreArray(zalesak)");
}

void initializeCase(const ding2007::Grid &grid, const std::string &case_name,
                    Vec C, double Cn) {
  if (case_name == "translation") {
    ding2007::initializeTanhCircle(grid, C, 0.35, 0.5, 0.15, Cn, true);
  } else if (case_name == "vortex") {
    ding2007::initializeTanhCircle(grid, C, 0.5, 0.75, 0.15, Cn, true);
  } else if (case_name == "zalesak") {
    initializeZalesak(grid, C, Cn);
  } else {
    throw std::invalid_argument("unknown case: " + case_name);
  }
}

double maxSpeed(const std::string &case_name) {
  if (case_name == "translation") {
    return 1.0;
  }
  if (case_name == "vortex") {
    return 2.0;
  }
  if (case_name == "zalesak") {
    return std::sqrt(2.0) * pi;
  }
  throw std::invalid_argument("unknown case for max speed: " + case_name);
}

void setVelocity(const ding2007::Grid &grid, const std::string &case_name,
                 Vec velocity, double t, double T) {
  if (case_name == "translation") {
    ding2007::setConstantVelocity(grid, velocity, 1.0, 0.0);
  } else if (case_name == "vortex") {
    ding2007::setVortexInBoxVelocity(grid, velocity, t, T);
  } else if (case_name == "zalesak") {
    ding2007::setSolidBodyRotationVelocity(grid, velocity, 0.5, 0.5,
                                           2.0 * pi);
  } else {
    throw std::invalid_argument("unknown velocity case: " + case_name);
  }
}

int computeSteps(double final_time, double h, double cfl, double speed,
                 double dt_override) {
  if (dt_override > 0.0) {
    return std::max(4, static_cast<int>(std::ceil(final_time / dt_override)));
  }
  const int raw = std::max(
      4, static_cast<int>(std::ceil(final_time * speed / (cfl * h))));
  return 4 * static_cast<int>(std::ceil(static_cast<double>(raw) / 4.0));
}

std::vector<int> outputSteps(int steps) {
  return {0, steps / 4, steps / 2, 3 * steps / 4, steps};
}

std::string snapshotName(int step, int steps) {
  if (step == 0) {
    return "C_t0.csv";
  }
  if (step == steps / 4) {
    return "C_t025.csv";
  }
  if (step == steps / 2) {
    return "C_t050.csv";
  }
  if (step == 3 * steps / 4) {
    return "C_t075.csv";
  }
  return "C_t100.csv";
}

void computeRhs(const ding2007::Grid &grid,
                const ding2007::BoundaryConfig &boundary,
                const std::string &case_name, Vec C, double t, double T,
                Vec velocity, Vec flux_x, Vec flux_y, Vec div_flux, Vec rhs) {
  setVelocity(grid, case_name, velocity, t, T);
  ding2007::fillPhaseGhostsForWENO(grid, boundary, C);
  ding2007::applyVelocityBoundary(grid, boundary, velocity);
  checkPetsc(VecSet(flux_x, 0.0), "VecSet(flux_x)");
  checkPetsc(VecSet(flux_y, 0.0), "VecSet(flux_y)");
  ding2007::computePhaseFluxWENO5(grid, C, velocity, flux_x, flux_y);
  ding2007::imposeNoPenetrationPhaseFlux(grid, boundary, flux_x, flux_y);
  ding2007::divergencePhaseFlux(grid, flux_x, flux_y, div_flux);

  const PetscScalar *div = nullptr;
  PetscScalar *r = nullptr;
  checkPetsc(VecGetArrayRead(div_flux, &div), "VecGetArrayRead(div)");
  try {
    checkPetsc(VecGetArray(rhs, &r), "VecGetArray(rhs)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        writeCell(grid.scalarDM(), r, i, j,
                  -readCell(grid.scalarDM(), div, i, j));
      }
    }
  } catch (...) {
    if (r != nullptr) {
      VecRestoreArray(rhs, &r);
    }
    VecRestoreArrayRead(div_flux, &div);
    throw;
  }
  checkPetsc(VecRestoreArray(rhs, &r), "VecRestoreArray(rhs)");
  checkPetsc(VecRestoreArrayRead(div_flux, &div), "VecRestoreArrayRead(div)");
}

struct Work {
  Vec velocity = nullptr;
  Vec flux_x = nullptr;
  Vec flux_y = nullptr;
  Vec div_flux = nullptr;
  Vec rhs = nullptr;
  Vec c0 = nullptr;
  Vec c1 = nullptr;
  Vec c2 = nullptr;
  Vec tmp = nullptr;
};

Work createWork(const ding2007::Grid &grid) {
  Work work;
  work.velocity = grid.createVelocityLocal();
  work.flux_x = grid.createVelocityLocal();
  work.flux_y = grid.createVelocityLocal();
  work.div_flux = grid.createScalarLocal();
  work.rhs = grid.createScalarLocal();
  work.c0 = grid.createScalarLocal();
  work.c1 = grid.createScalarLocal();
  work.c2 = grid.createScalarLocal();
  work.tmp = grid.createScalarLocal();
  return work;
}

void destroyWork(Work &work) {
  VecDestroy(&work.tmp);
  VecDestroy(&work.c2);
  VecDestroy(&work.c1);
  VecDestroy(&work.c0);
  VecDestroy(&work.rhs);
  VecDestroy(&work.div_flux);
  VecDestroy(&work.flux_y);
  VecDestroy(&work.flux_x);
  VecDestroy(&work.velocity);
}

void advanceSSPRK3(const ding2007::Grid &grid,
                   const ding2007::BoundaryConfig &boundary, Work &work,
                   const std::string &case_name, Vec C, double t, double dt,
                   double T) {
  copyCells(grid, C, work.c0);

  computeRhs(grid, boundary, case_name, work.c0, t, T, work.velocity,
             work.flux_x, work.flux_y, work.div_flux, work.rhs);
  addScaledCells(grid, work.c0, dt, work.rhs, work.c1);

  computeRhs(grid, boundary, case_name, work.c1, t + dt, T, work.velocity,
             work.flux_x, work.flux_y, work.div_flux, work.rhs);
  addScaledCells(grid, work.c1, dt, work.rhs, work.tmp);
  axpbyCells(grid, 0.75, work.c0, 0.25, work.tmp, work.c2);

  computeRhs(grid, boundary, case_name, work.c2, t + 0.5 * dt, T,
             work.velocity, work.flux_x, work.flux_y, work.div_flux, work.rhs);
  addScaledCells(grid, work.c2, dt, work.rhs, work.tmp);
  axpbyCells(grid, 1.0 / 3.0, work.c0, 2.0 / 3.0, work.tmp, C);
}

double minCell(const ding2007::Grid &grid, Vec C) {
  const PetscScalar *values = nullptr;
  double result = std::numeric_limits<double>::infinity();
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(min)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        result =
            std::min(result, PetscRealPart(readCell(grid.scalarDM(), values, i, j)));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(min)");
  return result;
}

double maxCell(const ding2007::Grid &grid, Vec C) {
  const PetscScalar *values = nullptr;
  double result = -std::numeric_limits<double>::infinity();
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(max)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        result =
            std::max(result, PetscRealPart(readCell(grid.scalarDM(), values, i, j)));
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(max)");
  return result;
}

double l1Difference(const ding2007::Grid &grid, Vec A, Vec B) {
  const PetscScalar *a = nullptr;
  const PetscScalar *b = nullptr;
  double sum = 0.0;
  checkPetsc(VecGetArrayRead(A, &a), "VecGetArrayRead(l1 A)");
  try {
    checkPetsc(VecGetArrayRead(B, &b), "VecGetArrayRead(l1 B)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        sum += std::abs(PetscRealPart(readCell(grid.scalarDM(), a, i, j) -
                                      readCell(grid.scalarDM(), b, i, j))) *
               grid.config().dx * grid.config().dy;
      }
    }
  } catch (...) {
    if (b != nullptr) {
      VecRestoreArrayRead(B, &b);
    }
    VecRestoreArrayRead(A, &a);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(B, &b), "VecRestoreArrayRead(l1 B)");
  checkPetsc(VecRestoreArrayRead(A, &a), "VecRestoreArrayRead(l1 A)");
  return sum;
}

double linfDifference(const ding2007::Grid &grid, Vec A, Vec B) {
  const PetscScalar *a = nullptr;
  const PetscScalar *b = nullptr;
  double result = 0.0;
  checkPetsc(VecGetArrayRead(A, &a), "VecGetArrayRead(linf A)");
  try {
    checkPetsc(VecGetArrayRead(B, &b), "VecGetArrayRead(linf B)");
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        result = std::max(
            result, std::abs(PetscRealPart(readCell(grid.scalarDM(), a, i, j) -
                                           readCell(grid.scalarDM(), b, i, j))));
      }
    }
  } catch (...) {
    if (b != nullptr) {
      VecRestoreArrayRead(B, &b);
    }
    VecRestoreArrayRead(A, &a);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(B, &b), "VecRestoreArrayRead(linf B)");
  checkPetsc(VecRestoreArrayRead(A, &a), "VecRestoreArrayRead(linf A)");
  return result;
}

double areaGreaterThanHalf(const ding2007::Grid &grid, Vec C) {
  const PetscScalar *values = nullptr;
  double area = 0.0;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(area)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        if (PetscRealPart(readCell(grid.scalarDM(), values, i, j)) > 0.5) {
          area += grid.config().dx * grid.config().dy;
        }
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(area)");
  return area;
}

double interfaceLengthProxy(const ding2007::Grid &grid, Vec C) {
  const PetscScalar *values = nullptr;
  double sum = 0.0;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(length)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        const double dcdx =
            (PetscRealPart(readCell(grid.scalarDM(), values, i + 1, j)) -
             PetscRealPart(readCell(grid.scalarDM(), values, i - 1, j))) /
            (2.0 * grid.config().dx);
        const double dcdy =
            (PetscRealPart(readCell(grid.scalarDM(), values, i, j + 1)) -
             PetscRealPart(readCell(grid.scalarDM(), values, i, j - 1))) /
            (2.0 * grid.config().dy);
        sum += std::sqrt(dcdx * dcdx + dcdy * dcdy) * grid.config().dx *
               grid.config().dy;
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(length)");
  return sum;
}

struct Row {
  std::string case_name;
  PetscInt n = 0;
  double h = 0.0;
  int step = 0;
  double time = 0.0;
  double dt = 0.0;
  int steps = 0;
  double Cn = 0.0;
  double Cn_over_h = 0.0;
  double initial_mass = 0.0;
  double total_mass = 0.0;
  double mass_error_abs = 0.0;
  double mass_error_rel = 0.0;
  double area_C_gt_0p5 = 0.0;
  double area_error_rel = 0.0;
  double center_x = 0.0;
  double center_y = 0.0;
  double min_C = 0.0;
  double max_C = 0.0;
  double l1_error = 0.0;
  double l2_error = 0.0;
  double linf_error = 0.0;
  double interface_length_proxy = 0.0;
};

Row makeRow(const ding2007::Grid &grid, const std::string &case_name, PetscInt n,
            int step, double time, double dt, int steps, double Cn, Vec C,
            Vec C0, double mass0, double area0) {
  const double mass = ding2007::computeBenchmarkMass(grid, C);
  const double mass_error = mass - mass0;
  const double area = areaGreaterThanHalf(grid, C);
  const ding2007::CenterOfMass center = ding2007::computeCenterOfMass(grid, C);
  Row row;
  row.case_name = case_name;
  row.n = n;
  row.h = grid.config().dx;
  row.step = step;
  row.time = time;
  row.dt = dt;
  row.steps = steps;
  row.Cn = Cn;
  row.Cn_over_h = Cn / grid.config().dx;
  row.initial_mass = mass0;
  row.total_mass = mass;
  row.mass_error_abs = std::abs(mass_error);
  row.mass_error_rel = mass0 != 0.0 ? std::abs(mass_error) / std::abs(mass0)
                                    : quiet_nan;
  row.area_C_gt_0p5 = area;
  row.area_error_rel = area0 != 0.0 ? (area - area0) / area0 : quiet_nan;
  row.center_x = center.x;
  row.center_y = center.y;
  row.min_C = minCell(grid, C);
  row.max_C = maxCell(grid, C);
  row.l1_error = l1Difference(grid, C, C0);
  row.l2_error = ding2007::computeL2Difference(grid, C, C0);
  row.linf_error = linfDifference(grid, C, C0);
  ding2007::fillScalarGhosts(grid, isWallCase(case_name) ? wallBoundary()
                                                         : periodicBoundary(),
                             C);
  row.interface_length_proxy = interfaceLengthProxy(grid, C);
  return row;
}

void writeFieldCsv(const ding2007::Grid &grid, Vec C,
                   const std::filesystem::path &path) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path.string());
  }
  out << std::setprecision(17);
  out << "i,j,x,y,C\n";
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(C, &values), "VecGetArrayRead(write field)");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * grid.config().dy;
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * grid.config().dx;
        out << i << ',' << j << ',' << x << ',' << y << ','
            << PetscRealPart(readCell(grid.scalarDM(), values, i, j)) << '\n';
      }
    }
  } catch (...) {
    VecRestoreArrayRead(C, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(C, &values), "VecRestoreArrayRead(write field)");
}

void writeRowsCsv(const std::filesystem::path &path,
                  const std::vector<Row> &rows) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open " + path.string());
  }
  out << std::setprecision(17);
  out << "case,N,h,step,time,dt,steps,Cn,Cn_over_h,initial_mass,total_mass,"
         "mass_error_abs,mass_error_rel,area_C_gt_0p5,area_error_rel,"
         "center_of_mass_x,center_of_mass_y,min_C,max_C,l1_error,l2_error,"
         "linf_error,interface_length_proxy\n";
  for (const Row &row : rows) {
    out << row.case_name << ',' << row.n << ',' << row.h << ',' << row.step
        << ',' << row.time << ',' << row.dt << ',' << row.steps << ','
        << row.Cn << ',' << row.Cn_over_h << ',' << row.initial_mass << ','
        << row.total_mass << ',' << row.mass_error_abs << ','
        << row.mass_error_rel << ',' << row.area_C_gt_0p5 << ','
        << row.area_error_rel << ',' << row.center_x << ',' << row.center_y
        << ',' << row.min_C << ',' << row.max_C << ',' << row.l1_error << ','
        << row.l2_error << ',' << row.linf_error << ','
        << row.interface_length_proxy << '\n';
  }
}

std::vector<PetscInt> parseIntList(const std::string &text) {
  std::vector<PetscInt> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      values.push_back(static_cast<PetscInt>(std::stoi(item)));
    }
  }
  if (values.empty()) {
    throw std::invalid_argument("empty N list");
  }
  return values;
}

std::vector<std::string> selectedCases(const std::string &requested) {
  if (requested == "all") {
    return {"translation", "vortex", "zalesak"};
  }
  if (requested == "translation" || requested == "vortex" ||
      requested == "zalesak") {
    return {requested};
  }
  throw std::invalid_argument("unknown case: " + requested);
}

std::vector<Row> runCase(const std::filesystem::path &output_dir,
                         const std::string &case_name, PetscInt n, double Cn,
                         double cfl, double dt_override, double vortex_T) {
  const bool wall_case = isWallCase(case_name);
  ding2007::Grid grid = makeGrid(n, wall_case);
  const ding2007::BoundaryConfig boundary =
      wall_case ? wallBoundary() : periodicBoundary();

  Vec C = grid.createScalarLocal();
  Vec C0 = grid.createScalarLocal();
  initializeCase(grid, case_name, C, Cn);
  copyCells(grid, C, C0);

  const double T = case_name == "vortex" ? vortex_T : 1.0;
  const int steps =
      computeSteps(T, grid.config().dx, cfl, maxSpeed(case_name), dt_override);
  const double dt = T / static_cast<double>(steps);
  const std::vector<int> outputs = outputSteps(steps);
  const double mass0 = ding2007::computeBenchmarkMass(grid, C0);
  const double area0 = areaGreaterThanHalf(grid, C0);
  const std::filesystem::path snapshot_dir =
      output_dir / case_name / ("N" + std::to_string(n)) / "snapshots";

  std::vector<Row> rows;
  Work work = createWork(grid);
  double time = 0.0;
  int next_output = 0;
  try {
    for (int step = 0; step <= steps; ++step) {
      if (next_output < static_cast<int>(outputs.size()) &&
          step == outputs[static_cast<std::size_t>(next_output)]) {
        writeFieldCsv(grid, C, snapshot_dir / snapshotName(step, steps));
        rows.push_back(makeRow(grid, case_name, n, step, time, dt, steps, Cn, C,
                               C0, mass0, area0));
        ++next_output;
      }
      if (step == steps) {
        break;
      }
      advanceSSPRK3(grid, boundary, work, case_name, C, time, dt, T);
      time += dt;
    }
  } catch (...) {
    destroyWork(work);
    VecDestroy(&C0);
    VecDestroy(&C);
    throw;
  }

  destroyWork(work);
  VecDestroy(&C0);
  VecDestroy(&C);
  return rows;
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
          "benchmark_ch_pure_advection is single-core only");
    }

    char output_buffer[PETSC_MAX_PATH_LEN] =
        "artifacts/benchmarks/ch_pure_advection";
    char case_buffer[128] = "all";
    char n_buffer[256] = "64,128";
    PetscReal Cn = 0.03;
    PetscReal cfl = 0.2;
    PetscReal dt_override = -1.0;
    PetscReal vortex_T = 4.0;
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-output_dir",
                                     output_buffer, sizeof(output_buffer),
                                     nullptr),
               "PetscOptionsGetString(-output_dir)");
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-case", case_buffer,
                                     sizeof(case_buffer), nullptr),
               "PetscOptionsGetString(-case)");
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-N", n_buffer,
                                     sizeof(n_buffer), nullptr),
               "PetscOptionsGetString(-N)");
    checkPetsc(PetscOptionsGetString(nullptr, nullptr, "-resolutions", n_buffer,
                                     sizeof(n_buffer), nullptr),
               "PetscOptionsGetString(-resolutions)");
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-Cn", &Cn, nullptr),
               "PetscOptionsGetReal(-Cn)");
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-cfl", &cfl, nullptr),
               "PetscOptionsGetReal(-cfl)");
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-dt", &dt_override,
                                   nullptr),
               "PetscOptionsGetReal(-dt)");
    checkPetsc(PetscOptionsGetReal(nullptr, nullptr, "-vortex_T", &vortex_T,
                                   nullptr),
               "PetscOptionsGetReal(-vortex_T)");
    if (!(Cn > 0.0) || !(cfl > 0.0) || !(vortex_T > 0.0)) {
      throw std::invalid_argument("Cn, cfl, and vortex_T must be positive");
    }

    const std::filesystem::path output_dir(output_buffer);
    std::vector<Row> summary;
    for (const PetscInt n : parseIntList(n_buffer)) {
      for (const std::string &case_name : selectedCases(case_buffer)) {
        std::vector<Row> rows =
            runCase(output_dir, case_name, n, Cn, cfl, dt_override, vortex_T);
        writeRowsCsv(output_dir / case_name /
                         (case_name + "_N" + std::to_string(n) + ".csv"),
                     rows);
        summary.insert(summary.end(), rows.begin(), rows.end());
        const Row &last = rows.back();
        std::cout << case_name << " N=" << n << " final_L2=" << last.l2_error
                  << " mass_rel=" << last.mass_error_rel << '\n';
      }
    }
    writeRowsCsv(output_dir / "ch_pure_advection_summary.csv", summary);
    std::cout << "wrote "
              << (output_dir / "ch_pure_advection_summary.csv").string()
              << '\n';
  } catch (const std::exception &ex) {
    std::cerr << "benchmark_ch_pure_advection exception: " << ex.what() << '\n';
    PetscFinalize();
    return 1;
  }

  PetscFinalize();
  return 0;
}
