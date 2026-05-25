#pragma once

#include "CHSolver.hpp"
#include "Grid.hpp"
#include "MomentumPredictor.hpp"
#include "Projection.hpp"

#include <petscvec.h>

#include <string>

namespace ding2007 {

enum class SurfaceTensionTimeCentering {
  EndpointAverage,
  MidpointPhase,
};

struct CHNSParams {
  double dt = 1.0e-3;
  double Re = 1.0;
  double Pe = 1.0;
  double Cn = 1.0e-2;
  double rhoRatio = 1.0;
  double muRatio = 1.0;
  double surfaceTensionScale = 1.0;
  SurfaceTensionTimeCentering surfaceTensionTimeCentering =
      SurfaceTensionTimeCentering::EndpointAverage;
  MomentumConvectionScheme momentumConvectionScheme =
      MomentumConvectionScheme::Central;
  std::string boundaryMode = "periodic";
  double bodyForceFr = 1.0;
  double bodyForceU = 0.0;
  double bodyForceV = 0.0;
  double profilePreservationDtauFactor = 0.01;
  double profilePreservationTolerance = 1.0;
  int profilePreservationMaxIterations = 5;
  double profilePreservationZeta = 1.0e-16;
  bool firstStep = true;
  bool enableSurfaceTension = true;
  bool enableBodyForce = false;
  bool enableProfilePreservation = false;
};

struct CHNSState {
  Vec C_nm1 = nullptr;
  Vec C_n = nullptr;
  Vec C_np1 = nullptr;
  Vec u_nm1 = nullptr;
  Vec u_n = nullptr;
  Vec u_star = nullptr;
  Vec u_np1 = nullptr;
  Vec pressure = nullptr;
  Vec C_mid = nullptr;
  Vec rho_mid = nullptr;
  Vec eta_mid = nullptr;
  Vec mu_mid = nullptr;
  Vec force_mid = nullptr;
  Vec body_force = nullptr;
};

struct CHNSDiagnostics {
  double mass_C_before = 0.0;
  double mass_C_after = 0.0;
  double mass_error = 0.0;
  double min_C = 0.0;
  double max_C = 0.0;
  double max_div_u_before_projection = 0.0;
  double max_div_u_after_projection = 0.0;
  double kinetic_energy_before = 0.0;
  double kinetic_energy_after = 0.0;
  int profile_preservation_iterations = 0;
  double profile_preservation_residual = 0.0;
  double mass_C_after_profile = 0.0;
  KSPConvergedReason ch_ksp_reason = KSP_CONVERGED_ITERATING;
  PetscInt ch_iterations = 0;
  PetscReal ch_residual = 0.0;
  KSPConvergedReason momentum_ksp_reason = KSP_CONVERGED_ITERATING;
  PetscInt momentum_iterations = 0;
  PetscReal momentum_residual = 0.0;
  KSPConvergedReason projection_ksp_reason = KSP_CONVERGED_ITERATING;
  PetscInt projection_iterations = 0;
  PetscReal projection_residual = 0.0;
  double timing_total_seconds = 0.0;
  double timing_initial_diagnostics_seconds = 0.0;
  double timing_work_copy_seconds = 0.0;
  double timing_ch_seconds = 0.0;
  double timing_phase_material_seconds = 0.0;
  double timing_surface_tension_seconds = 0.0;
  double timing_body_force_seconds = 0.0;
  double timing_kinetic_before_seconds = 0.0;
  double timing_momentum_seconds = 0.0;
  double timing_divergence_before_seconds = 0.0;
  double timing_projection_seconds = 0.0;
  double timing_divergence_after_seconds = 0.0;
  double timing_kinetic_after_seconds = 0.0;
  double timing_final_diagnostics_seconds = 0.0;
};

void initializeCHNSState(const Grid &grid, CHNSState &state);

void destroyCHNSState(CHNSState &state);

// Runs one Ding 2007 CHNS step into the output/intermediate Vecs stored in
// state. This function intentionally does not rotate time levels: C_nm1, C_n,
// u_nm1, and u_n remain inspectable after the call.
void stepCHNS(const Grid &grid, const BoundaryConfig &boundary,
              const CHNSParams &params, CHNSState &state,
              CHNSDiagnostics &diag);

// Explicit time-level rotation after a successful step:
// C_nm1 <- C_n, C_n <- C_np1, u_nm1 <- u_n, u_n <- u_np1.
void rotateCHNSState(const Grid &grid, CHNSState &state);

void setZeroBodyForce(const Grid &grid, Vec bodyForceLocal);

void initializeVelocityHistoryForStartup(const Grid &grid, CHNSState &state);

} // namespace ding2007
