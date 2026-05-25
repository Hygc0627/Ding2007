#include "VTKOutput.hpp"

#include "Operators.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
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

void checkPetsc(PetscErrorCode ierr, const std::string &operation) {
  checkPetsc(ierr, operation.c_str());
}

void checkSingleRank(DM dm) {
  MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
  int mpi_size = 0;
  const int ierr = MPI_Comm_size(comm, &mpi_size);
  if (ierr != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_size failed during VTK output");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("VTK output is currently single-core only");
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

PetscScalar readCell(DM dm, const PetscScalar *values, PetscInt i,
                     PetscInt j) {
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

PetscInt rowId(const GridConfig &config, PetscInt i, PetscInt j) {
  return j * config.nx + i;
}

void writeScalar(std::ofstream &out, const Grid &grid, Vec field,
                 const std::string &name) {
  out << "SCALARS " << name << " double 1\n";
  out << "LOOKUP_TABLE default\n";
  DM dm = grid.scalarDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(field, &values), "VecGetArrayRead(" + name + ")");
  try {
    for (PetscInt j = 0; j < grid.config().ny; ++j) {
      for (PetscInt i = 0; i < grid.config().nx; ++i) {
        out << PetscRealPart(readCell(dm, values, i, j)) << '\n';
      }
    }
  } catch (...) {
    VecRestoreArrayRead(field, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(field, &values),
             "VecRestoreArrayRead(" + name + ")");
}

} // namespace

CellCenteredVelocity computeCellCenteredVelocity(const Grid &grid,
                                                 Vec velocityFace) {
  checkSingleRank(grid.velocityDM());
  const GridConfig &config = grid.config();
  CellCenteredVelocity result;
  const std::size_t count =
      static_cast<std::size_t>(config.nx) * static_cast<std::size_t>(config.ny);
  result.u.assign(count, 0.0);
  result.v.assign(count, 0.0);
  result.speed.assign(count, 0.0);

  DM dm = grid.velocityDM();
  const PetscScalar *values = nullptr;
  checkPetsc(VecGetArrayRead(velocityFace, &values),
             "VecGetArrayRead(velocityFace)");
  try {
    for (PetscInt j = 0; j < config.ny; ++j) {
      for (PetscInt i = 0; i < config.nx; ++i) {
        const double u =
            0.5 * PetscRealPart(readU(dm, values, i, j) +
                                readU(dm, values, i + 1, j));
        const double v =
            0.5 * PetscRealPart(readV(dm, values, i, j) +
                                readV(dm, values, i, j + 1));
        const PetscInt row = rowId(config, i, j);
        result.u[row] = u;
        result.v[row] = v;
        result.speed[row] = std::sqrt(u * u + v * v);
      }
    }
  } catch (...) {
    VecRestoreArrayRead(velocityFace, &values);
    throw;
  }
  checkPetsc(VecRestoreArrayRead(velocityFace, &values),
             "VecRestoreArrayRead(velocityFace)");
  return result;
}

void writeVTKScalarAndVelocity(const Grid &grid, const std::string &filename,
                               Vec C, Vec pressure, Vec rho, Vec eta, Vec mu,
                               Vec velocity, Vec divU) {
  checkSingleRank(grid.scalarDM());
  const GridConfig &config = grid.config();
  const PetscInt npoints = config.nx * config.ny;
  const CellCenteredVelocity velocity_cc =
      computeCellCenteredVelocity(grid, velocity);

  std::ofstream out(filename);
  if (!out) {
    throw std::runtime_error("failed to open VTK file " + filename);
  }
  out << std::setprecision(17);
  out << "# vtk DataFile Version 3.0\n";
  out << "Ding 2007 CHNS cell-centered fields\n";
  out << "ASCII\n";
  out << "DATASET STRUCTURED_GRID\n";
  out << "DIMENSIONS " << config.nx << ' ' << config.ny << " 1\n";
  out << "POINTS " << npoints << " double\n";
  for (PetscInt j = 0; j < config.ny; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * config.dy;
    for (PetscInt i = 0; i < config.nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * config.dx;
      out << x << ' ' << y << " 0\n";
    }
  }

  out << "POINT_DATA " << npoints << '\n';
  writeScalar(out, grid, C, "C");
  writeScalar(out, grid, pressure, "pressure");
  writeScalar(out, grid, rho, "rho");
  writeScalar(out, grid, eta, "eta");
  writeScalar(out, grid, mu, "mu");
  writeScalar(out, grid, divU, "divU");

  out << "SCALARS speed double 1\n";
  out << "LOOKUP_TABLE default\n";
  for (double value : velocity_cc.speed) {
    out << value << '\n';
  }

  out << "VECTORS velocity double\n";
  for (std::size_t row = 0; row < velocity_cc.u.size(); ++row) {
    out << velocity_cc.u[row] << ' ' << velocity_cc.v[row] << " 0\n";
  }
}

void writeVTKForCHNSState(const Grid &grid, CHNSState &state,
                          const std::string &filename) {
  Vec divU = grid.createScalarLocal();
  try {
    divergenceFaceToCell(grid, state.u_n, divU);
    writeVTKScalarAndVelocity(grid, filename, state.C_n, state.pressure,
                              state.rho_mid, state.eta_mid, state.mu_mid,
                              state.u_n, divU);
  } catch (...) {
    VecDestroy(&divU);
    throw;
  }
  checkPetsc(VecDestroy(&divU), "VecDestroy(divU)");
}

} // namespace ding2007
