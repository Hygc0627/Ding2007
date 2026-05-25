#pragma once

#include "Grid.hpp"

#include <petscsys.h>
#include <petscvec.h>

namespace ding2007 {

enum class BoundarySide {
  Left,
  Right,
  Bottom,
  Top
};

enum class ScalarBCType {
  Periodic,
  NeumannZero,
  Dirichlet,
  SymmetryEven
};

enum class VelocityBCType {
  Periodic,
  FreeSlipNoPenetration,
  NoSlipNoPenetration,
  SymmetryAxis
};

struct BoundaryConfig {
  ScalarBCType scalarLeft = ScalarBCType::Periodic;
  ScalarBCType scalarRight = ScalarBCType::Periodic;
  ScalarBCType scalarBottom = ScalarBCType::Periodic;
  ScalarBCType scalarTop = ScalarBCType::Periodic;

  VelocityBCType velocityLeft = VelocityBCType::Periodic;
  VelocityBCType velocityRight = VelocityBCType::Periodic;
  VelocityBCType velocityBottom = VelocityBCType::Periodic;
  VelocityBCType velocityTop = VelocityBCType::Periodic;

  PetscScalar scalarDirichletLeft = 0.0;
  PetscScalar scalarDirichletRight = 0.0;
  PetscScalar scalarDirichletBottom = 0.0;
  PetscScalar scalarDirichletTop = 0.0;

  // Backward-compatible uniform moving-wall values.
  PetscScalar wallVelocityU = 0.0;
  PetscScalar wallVelocityV = 0.0;

  // Side-specific moving-wall values. For horizontal walls, U is tangential;
  // for vertical walls, V is tangential.
  PetscScalar wallVelocityULeft = 0.0;
  PetscScalar wallVelocityURight = 0.0;
  PetscScalar wallVelocityUBottom = 0.0;
  PetscScalar wallVelocityUTop = 0.0;
  PetscScalar wallVelocityVLeft = 0.0;
  PetscScalar wallVelocityVRight = 0.0;
  PetscScalar wallVelocityVBottom = 0.0;
  PetscScalar wallVelocityVTop = 0.0;
};

void validateBoundaryConfig(const Grid &grid, const BoundaryConfig &boundary);

void fillScalarGhosts(const Grid &grid, const BoundaryConfig &boundary,
                      Vec scalarLocal);

void fillPhaseGhostsForWENO(const Grid &grid, const BoundaryConfig &boundary,
                            Vec CLocal);

void fillChemicalPotentialGhosts(const Grid &grid,
                                 const BoundaryConfig &boundary, Vec muLocal);

void applyVelocityBoundary(const Grid &grid, const BoundaryConfig &boundary,
                           Vec velocityLocal);

// fluxX and fluxY use the velocity DM face layout. fluxX stores x-face fluxes
// on u locations, and fluxY stores y-face fluxes on v locations.
void imposeNoPenetrationPhaseFlux(const Grid &grid,
                                  const BoundaryConfig &boundary, Vec fluxX,
                                  Vec fluxY);

PetscScalar noPenetrationPhaseNormalFlux(BoundarySide side,
                                         PetscScalar boundaryNormalVelocity,
                                         PetscScalar phaseFaceValue);

} // namespace ding2007
