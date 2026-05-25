#include "RestartIO.hpp"

#include <petscviewer.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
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

void checkSingleRank(DM dm) {
  MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
  int mpi_size = 0;
  const int ierr = MPI_Comm_size(comm, &mpi_size);
  if (ierr != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_size failed during restart I/O");
  }
  if (mpi_size != 1) {
    throw std::runtime_error("Restart I/O is currently single-core only");
  }
}

std::string pathJoin(const std::string &dir, const std::string &name) {
  return (std::filesystem::path(dir) / name).string();
}

void writeVecBinary(Vec vec, const std::string &path) {
  PetscViewer viewer = nullptr;
  checkPetsc(PetscViewerBinaryOpen(PETSC_COMM_SELF, path.c_str(),
                                   FILE_MODE_WRITE, &viewer),
             "PetscViewerBinaryOpen(write)");
  try {
    checkPetsc(VecView(vec, viewer), "VecView");
  } catch (...) {
    PetscViewerDestroy(&viewer);
    throw;
  }
  checkPetsc(PetscViewerDestroy(&viewer), "PetscViewerDestroy(write)");
}

void readVecBinary(Vec vec, const std::string &path) {
  PetscViewer viewer = nullptr;
  checkPetsc(PetscViewerBinaryOpen(PETSC_COMM_SELF, path.c_str(),
                                   FILE_MODE_READ, &viewer),
             "PetscViewerBinaryOpen(read)");
  try {
    checkPetsc(VecLoad(vec, viewer), "VecLoad");
  } catch (...) {
    PetscViewerDestroy(&viewer);
    throw;
  }
  checkPetsc(PetscViewerDestroy(&viewer), "PetscViewerDestroy(read)");
}

bool parseBool(const std::string &value) {
  return value == "1" || value == "true" || value == "True";
}

bool closeEnough(double a, double b) {
  const double scale = std::max({1.0, std::abs(a), std::abs(b)});
  return std::abs(a - b) <= 1.0e-12 * scale;
}

void requireClose(double actual, double expected, const char *name) {
  if (!closeEnough(actual, expected)) {
    std::ostringstream message;
    message << "checkpoint " << name << " mismatch: checkpoint=" << actual
            << " requested=" << expected;
    throw std::runtime_error(message.str());
  }
}

const char *surfaceTensionTimeCenteringName(SurfaceTensionTimeCentering mode) {
  switch (mode) {
  case SurfaceTensionTimeCentering::EndpointAverage:
    return "endpoint_average";
  case SurfaceTensionTimeCentering::MidpointPhase:
    return "midpoint_phase";
  }
  return "unknown";
}

const char *momentumConvectionSchemeName(MomentumConvectionScheme scheme) {
  switch (scheme) {
  case MomentumConvectionScheme::Central:
    return "central";
  case MomentumConvectionScheme::WENO5:
    return "weno5";
  case MomentumConvectionScheme::QUICK1:
    return "quick1";
  }
  return "unknown";
}

SurfaceTensionTimeCentering
parseSurfaceTensionTimeCentering(const std::string &value) {
  if (value == "endpoint_average" || value == "endpoint") {
    return SurfaceTensionTimeCentering::EndpointAverage;
  }
  if (value == "midpoint_phase" || value == "midpoint") {
    return SurfaceTensionTimeCentering::MidpointPhase;
  }
  throw std::runtime_error("unsupported surface tension time-centering mode: " +
                           value);
}

void validateMomentumFormMetadata(const std::string &value) {
  if (value == "nonconservative" || value == "non_conservative" ||
      value == "advective" || value == "ding") {
    return;
  }
  throw std::runtime_error(
      "unsupported checkpoint momentum form after conservative form removal: " +
      value);
}

MomentumConvectionScheme parseMomentumConvectionScheme(const std::string &value) {
  if (value == "central" || value == "centered" || value == "center") {
    return MomentumConvectionScheme::Central;
  }
  if (value == "weno5" || value == "weno" || value == "weno5_js") {
    return MomentumConvectionScheme::WENO5;
  }
  if (value == "quick1" || value == "quick") {
    return MomentumConvectionScheme::QUICK1;
  }
  throw std::runtime_error("unsupported momentum convection scheme: " + value);
}

} // namespace

void writeCheckpoint(const Grid &grid, const CHNSParams &params,
                     const CHNSState &state, int step, double time,
                     const std::string &dir) {
  checkSingleRank(grid.scalarDM());
  std::filesystem::create_directories(dir);

  std::ofstream meta(pathJoin(dir, "meta.txt"));
  if (!meta) {
    throw std::runtime_error("failed to open checkpoint metadata in " + dir);
  }
  meta << std::setprecision(17);
  meta << "format ding2007_restart_v1\n";
  meta << "step " << step << '\n';
  meta << "time " << time << '\n';
  meta << "dt_current " << params.dt << '\n';
  meta << "nx " << grid.config().nx << '\n';
  meta << "ny " << grid.config().ny << '\n';
  meta << "Lx " << grid.config().Lx << '\n';
  meta << "Ly " << grid.config().Ly << '\n';
  meta << "Re " << params.Re << '\n';
  meta << "Pe " << params.Pe << '\n';
  meta << "Cn " << params.Cn << '\n';
  meta << "rhoRatio " << params.rhoRatio << '\n';
  meta << "muRatio " << params.muRatio << '\n';
  meta << "surfaceTensionScale " << params.surfaceTensionScale << '\n';
  meta << "surfaceTensionTimeCentering "
       << surfaceTensionTimeCenteringName(params.surfaceTensionTimeCentering)
       << '\n';
  meta << "momentumForm nonconservative\n";
  meta << "momentumConvectionScheme "
       << momentumConvectionSchemeName(params.momentumConvectionScheme)
       << '\n';
  meta << "profilePreservation "
       << (params.enableProfilePreservation ? 1 : 0) << '\n';
  meta << "profilePreservationDtauFactor "
       << params.profilePreservationDtauFactor << '\n';
  meta << "profilePreservationTolerance "
       << params.profilePreservationTolerance << '\n';
  meta << "profilePreservationMaxIterations "
       << params.profilePreservationMaxIterations << '\n';
  meta << "profilePreservationZeta "
       << params.profilePreservationZeta << '\n';
  meta << "boundaryMode " << params.boundaryMode << '\n';
  meta << "firstStep " << (params.firstStep ? 1 : 0) << '\n';
  meta.close();

  writeVecBinary(state.C_nm1, pathJoin(dir, "C_nm1.bin"));
  writeVecBinary(state.C_n, pathJoin(dir, "C_n.bin"));
  writeVecBinary(state.u_nm1, pathJoin(dir, "u_nm1.bin"));
  writeVecBinary(state.u_n, pathJoin(dir, "u_n.bin"));
  writeVecBinary(state.pressure, pathJoin(dir, "pressure.bin"));
}

RestartMetadata readCheckpointMetadata(const std::string &dir) {
  std::ifstream meta(pathJoin(dir, "meta.txt"));
  if (!meta) {
    throw std::runtime_error("failed to open checkpoint metadata in " + dir);
  }

  RestartMetadata metadata;
  std::string key;
  std::string value;
  while (meta >> key >> value) {
    if (key == "format") {
      if (value != "ding2007_restart_v1") {
        throw std::runtime_error("unsupported checkpoint format: " + value);
      }
    } else if (key == "step") {
      metadata.step = std::stoi(value);
    } else if (key == "time") {
      metadata.time = std::stod(value);
    } else if (key == "dt_current") {
      metadata.dt_current = std::stod(value);
    } else if (key == "nx") {
      metadata.nx = static_cast<PetscInt>(std::stoll(value));
    } else if (key == "ny") {
      metadata.ny = static_cast<PetscInt>(std::stoll(value));
    } else if (key == "Lx") {
      metadata.Lx = std::stod(value);
    } else if (key == "Ly") {
      metadata.Ly = std::stod(value);
    } else if (key == "Re") {
      metadata.Re = std::stod(value);
    } else if (key == "Pe") {
      metadata.Pe = std::stod(value);
    } else if (key == "Cn") {
      metadata.Cn = std::stod(value);
    } else if (key == "rhoRatio") {
      metadata.rhoRatio = std::stod(value);
    } else if (key == "muRatio") {
      metadata.muRatio = std::stod(value);
    } else if (key == "surfaceTensionScale") {
      metadata.surfaceTensionScale = std::stod(value);
    } else if (key == "surfaceTensionTimeCentering") {
      metadata.surfaceTensionTimeCentering =
          parseSurfaceTensionTimeCentering(value);
    } else if (key == "momentumForm" || key == "momentumConvectionForm") {
      validateMomentumFormMetadata(value);
    } else if (key == "momentumConvectionScheme" ||
               key == "momentumScheme") {
      metadata.momentumConvectionScheme = parseMomentumConvectionScheme(value);
    } else if (key == "profilePreservation") {
      metadata.enableProfilePreservation = parseBool(value);
    } else if (key == "profilePreservationDtauFactor") {
      metadata.profilePreservationDtauFactor = std::stod(value);
    } else if (key == "profilePreservationTolerance") {
      metadata.profilePreservationTolerance = std::stod(value);
    } else if (key == "profilePreservationMaxIterations") {
      metadata.profilePreservationMaxIterations = std::stoi(value);
    } else if (key == "profilePreservationZeta") {
      metadata.profilePreservationZeta = std::stod(value);
    } else if (key == "boundaryMode") {
      metadata.boundaryMode = value;
    } else if (key == "firstStep") {
      metadata.firstStep = parseBool(value);
    }
  }
  return metadata;
}

void validateCheckpointCompatibility(const Grid &grid, const CHNSParams &params,
                                     const RestartMetadata &metadata) {
  if (metadata.nx != grid.config().nx || metadata.ny != grid.config().ny) {
    throw std::runtime_error("checkpoint grid size mismatch");
  }
  requireClose(metadata.Lx, grid.config().Lx, "Lx");
  requireClose(metadata.Ly, grid.config().Ly, "Ly");
  requireClose(metadata.Re, params.Re, "Re");
  requireClose(metadata.Pe, params.Pe, "Pe");
  requireClose(metadata.Cn, params.Cn, "Cn");
  requireClose(metadata.rhoRatio, params.rhoRatio, "rhoRatio");
  requireClose(metadata.muRatio, params.muRatio, "muRatio");
  requireClose(metadata.surfaceTensionScale, params.surfaceTensionScale,
               "surfaceTensionScale");
  if (metadata.surfaceTensionTimeCentering !=
      params.surfaceTensionTimeCentering) {
    throw std::runtime_error(
        "checkpoint surface tension time-centering mismatch: checkpoint=" +
        std::string(surfaceTensionTimeCenteringName(
            metadata.surfaceTensionTimeCentering)) +
        " requested=" +
        surfaceTensionTimeCenteringName(params.surfaceTensionTimeCentering));
  }
  if (metadata.momentumConvectionScheme != params.momentumConvectionScheme) {
    throw std::runtime_error(
        "checkpoint momentum convection scheme mismatch: checkpoint=" +
        std::string(momentumConvectionSchemeName(
            metadata.momentumConvectionScheme)) +
        " requested=" +
        momentumConvectionSchemeName(params.momentumConvectionScheme));
  }
  if (metadata.enableProfilePreservation !=
      params.enableProfilePreservation) {
    throw std::runtime_error(
        "checkpoint profile preservation mismatch: checkpoint=" +
        std::string(metadata.enableProfilePreservation ? "on" : "off") +
        " requested=" +
        (params.enableProfilePreservation ? "on" : "off"));
  }
  requireClose(metadata.profilePreservationDtauFactor,
               params.profilePreservationDtauFactor,
               "profilePreservationDtauFactor");
  requireClose(metadata.profilePreservationTolerance,
               params.profilePreservationTolerance,
               "profilePreservationTolerance");
  if (metadata.profilePreservationMaxIterations !=
      params.profilePreservationMaxIterations) {
    throw std::runtime_error(
        "checkpoint profilePreservationMaxIterations mismatch");
  }
  requireClose(metadata.profilePreservationZeta,
               params.profilePreservationZeta,
               "profilePreservationZeta");
  if (metadata.boundaryMode != params.boundaryMode) {
    throw std::runtime_error("checkpoint boundary mode mismatch: checkpoint=" +
                             metadata.boundaryMode +
                             " requested=" + params.boundaryMode);
  }
}

void readCheckpoint(const Grid &grid, CHNSParams &params, CHNSState &state,
                    int &step, double &time, const std::string &dir) {
  checkSingleRank(grid.scalarDM());
  const RestartMetadata metadata = readCheckpointMetadata(dir);
  validateCheckpointCompatibility(grid, params, metadata);

  readVecBinary(state.C_nm1, pathJoin(dir, "C_nm1.bin"));
  readVecBinary(state.C_n, pathJoin(dir, "C_n.bin"));
  readVecBinary(state.u_nm1, pathJoin(dir, "u_nm1.bin"));
  readVecBinary(state.u_n, pathJoin(dir, "u_n.bin"));
  readVecBinary(state.pressure, pathJoin(dir, "pressure.bin"));

  step = metadata.step;
  time = metadata.time;
  params.dt = metadata.dt_current;
  params.firstStep = metadata.firstStep;
}

} // namespace ding2007
