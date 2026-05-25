#include "Grid.hpp"
#include "VTKOutput.hpp"

#include <petscsys.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void checkPetsc(PetscErrorCode ierr, const char *operation) {
  if (ierr != PETSC_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed");
  }
}

void expect(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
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

void writeAt(DM dm, PetscScalar *values, PetscInt i, PetscInt j,
             DMStagStencilLocation location, PetscScalar value) {
  values[localIndex(dm, i, j, location)] = value;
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

ding2007::Grid makeGrid() {
  ding2007::GridConfig config;
  config.nx = 4;
  config.ny = 3;
  config.Lx = 1.0;
  config.Ly = 0.75;
  config.nghost = 3;
  config.x_boundary = ding2007::BoundaryType::Periodic;
  config.y_boundary = ding2007::BoundaryType::Periodic;
  return ding2007::Grid(config);
}

void fillScalar(const ding2007::Grid &grid, Vec field, double base) {
  DM dm = grid.scalarDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecGetArray(field, &values), "VecGetArray(scalar)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeCell(dm, values, i, j, base + 0.1 * i + 0.01 * j);
    }
  }
  checkPetsc(VecRestoreArray(field, &values), "VecRestoreArray(scalar)");
}

void fillVelocity(const ding2007::Grid &grid, Vec velocity) {
  DM dm = grid.velocityDM();
  PetscScalar *values = nullptr;
  checkPetsc(VecSet(velocity, 0.0), "VecSet(velocity)");
  checkPetsc(VecGetArray(velocity, &values), "VecGetArray(velocity)");
  for (PetscInt j = 0; j < grid.config().ny; ++j) {
    for (PetscInt face_i = 0; face_i <= grid.config().nx; ++face_i) {
      writeU(dm, values, face_i, j, 1.0 + 0.1 * face_i);
    }
  }
  for (PetscInt face_j = 0; face_j <= grid.config().ny; ++face_j) {
    for (PetscInt i = 0; i < grid.config().nx; ++i) {
      writeV(dm, values, i, face_j, -0.5 + 0.05 * face_j);
    }
  }
  checkPetsc(VecRestoreArray(velocity, &values), "VecRestoreArray(velocity)");
}

std::string readFile(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open " + path);
  }
  std::ostringstream contents;
  contents << in.rdbuf();
  return contents.str();
}

void testBasicVTKFileCreation() {
  std::filesystem::create_directories("Testing/vtk_output");
  ding2007::Grid grid = makeGrid();
  Vec C = grid.createScalarLocal();
  Vec pressure = grid.createScalarLocal();
  Vec rho = grid.createScalarLocal();
  Vec eta = grid.createScalarLocal();
  Vec mu = grid.createScalarLocal();
  Vec divU = grid.createScalarLocal();
  Vec velocity = grid.createVelocityLocal();
  fillScalar(grid, C, 0.2);
  fillScalar(grid, pressure, 1.0);
  fillScalar(grid, rho, 2.0);
  fillScalar(grid, eta, 3.0);
  fillScalar(grid, mu, 4.0);
  fillScalar(grid, divU, 5.0);
  fillVelocity(grid, velocity);

  const std::string path = "Testing/vtk_output/basic.vtk";
  ding2007::writeVTKScalarAndVelocity(grid, path, C, pressure, rho, eta, mu,
                                      velocity, divU);
  expect(std::filesystem::exists(path), "VTK file was not created");
  expect(std::filesystem::file_size(path) > 0, "VTK file is empty");
  const std::string text = readFile(path);
  expect(text.find("# vtk DataFile") != std::string::npos,
         "VTK header missing");
  expect(text.find("SCALARS C") != std::string::npos, "C scalar missing");
  expect(text.find("SCALARS pressure") != std::string::npos,
         "pressure scalar missing");
  expect(text.find("SCALARS rho") != std::string::npos, "rho scalar missing");
  expect(text.find("SCALARS eta") != std::string::npos, "eta scalar missing");
  expect(text.find("SCALARS mu") != std::string::npos, "mu scalar missing");
  expect(text.find("SCALARS divU") != std::string::npos, "divU scalar missing");
  expect(text.find("VECTORS velocity") != std::string::npos,
         "velocity vector missing");

  VecDestroy(&velocity);
  VecDestroy(&divU);
  VecDestroy(&mu);
  VecDestroy(&eta);
  VecDestroy(&rho);
  VecDestroy(&pressure);
  VecDestroy(&C);
}

void testDriverSmokeVTK() {
  const std::string dir = "Testing/vtk_driver";
  std::filesystem::create_directories("Testing");
  const std::string command =
      "./ding2007_solver -chns_nx 6 -chns_ny 6 -chns_steps 1 "
      "-chns_output_interval 1 -chns_output_dir " +
      dir +
      " -chns_initial smooth -chns_velocity zero -chns_surface_tension false "
      "-chns_output_format both -chns_write_vtk true -chns_vtk_prefix chns";
  const int status = std::system(command.c_str());
  expect(status == 0, "driver VTK smoke command failed");
  const std::string vtk0 = dir + "/chns_000000.vtk";
  const std::string vtk1 = dir + "/chns_000001.vtk";
  expect(std::filesystem::exists(vtk0), "initial VTK file missing");
  expect(std::filesystem::exists(vtk1), "step VTK file missing");
  expect(std::filesystem::file_size(vtk1) > 0, "step VTK file is empty");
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
      throw std::runtime_error("test_vtk_output requires one MPI rank");
    }
    testBasicVTKFileCreation();
    testDriverSmokeVTK();
  } catch (const std::exception &ex) {
    PetscFinalize();
    std::cerr << "test_vtk_output failure: " << ex.what() << '\n';
    return 1;
  }
  PetscFinalize();
  return 0;
}
