cmake_minimum_required(VERSION 3.16)

project(Ding2007PhaseFieldSolver
  VERSION 0.1.0
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
pkg_check_modules(PETSC REQUIRED IMPORTED_TARGET PETSc)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

find_library(PETSC_MPI_LIBRARY
  NAMES mpi
  HINTS ${PETSC_LIBRARY_DIRS}
  NO_DEFAULT_PATH
)

if(NOT PETSC_MPI_LIBRARY)
  message(FATAL_ERROR
    "Could not find libmpi in PETSc library directories: ${PETSC_LIBRARY_DIRS}")
endif()

add_library(ding2007_core
  src/Boundary.cpp
  src/CHResidual.cpp
  src/CHSolver.cpp
  src/CHNSTimeStepper.cpp
  src/Grid.cpp
  src/InterfaceBenchmarks.cpp
  src/MaterialProperties.cpp
  src/MomentumConvection.cpp
  src/MomentumPredictor.cpp
  src/Operators.cpp
  src/ProfilePreservation.cpp
  src/Projection.cpp
  src/RestartIO.cpp
  src/SurfaceTension.cpp
  src/StokesProjectionStep.cpp
  src/TimeStepControl.cpp
  src/VariablePoisson.cpp
  src/VTKOutput.cpp
  src/WENO5.cpp
)

target_include_directories(ding2007_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(ding2007_core
  PUBLIC
    PkgConfig::PETSC
    PkgConfig::FFTW3
    ${PETSC_MPI_LIBRARY}
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(ding2007_core PUBLIC
    -Wl,--allow-shlib-undefined
    -Wl,--disable-new-dtags
  )
endif()

target_compile_features(ding2007_core PUBLIC cxx_std_17)
set_target_properties(ding2007_core PROPERTIES
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(ding2007_solver
  src/main.cpp
)

target_link_libraries(ding2007_solver
  PRIVATE
    ding2007_core
)

target_compile_features(ding2007_solver PRIVATE cxx_std_17)
set_target_properties(ding2007_solver PROPERTIES
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(benchmark_operator_mms
  src/benchmarks/benchmark_operator_mms.cpp
)

target_link_libraries(benchmark_operator_mms
  PRIVATE
    ding2007_core
)

target_compile_features(benchmark_operator_mms PRIVATE cxx_std_17)
set_target_properties(benchmark_operator_mms PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(benchmark_ch_energy
  src/benchmarks/benchmark_ch_energy.cpp
)

target_link_libraries(benchmark_ch_energy
  PRIVATE
    ding2007_core
)

target_compile_features(benchmark_ch_energy PRIVATE cxx_std_17)
set_target_properties(benchmark_ch_energy PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(benchmark_ch_pure_advection
  src/benchmarks/benchmark_ch_pure_advection.cpp
)

target_link_libraries(benchmark_ch_pure_advection
  PRIVATE
    ding2007_core
)

target_compile_features(benchmark_ch_pure_advection PRIVATE cxx_std_17)
set_target_properties(benchmark_ch_pure_advection PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(benchmark_static_droplet_surface_tension
  src/benchmarks/benchmark_static_droplet_surface_tension.cpp
)

target_link_libraries(benchmark_static_droplet_surface_tension
  PRIVATE
    ding2007_core
)

target_compile_features(benchmark_static_droplet_surface_tension PRIVATE cxx_std_17)
set_target_properties(benchmark_static_droplet_surface_tension PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_executable(benchmark_taylor_green
  src/benchmarks/benchmark_taylor_green.cpp
)

target_link_libraries(benchmark_taylor_green
  PRIVATE
    ding2007_core
)

target_compile_features(benchmark_taylor_green PRIVATE cxx_std_17)
set_target_properties(benchmark_taylor_green PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

enable_testing()

add_test(NAME test_solver_driver
  COMMAND ding2007_solver
    -chns_nx 6
    -chns_ny 6
    -chns_steps 2
    -chns_output_interval 1
    -chns_output_dir Testing/chns_solver_smoke
    -chns_initial smooth
    -chns_velocity zero
    -chns_surface_tension false
    -chns_dt 1.0e-4
    -chns_Re 10.0
    -chns_Pe 20.0
)

add_executable(test_timestep_control
  tests/test_timestep_control.cpp
)

target_link_libraries(test_timestep_control
  PRIVATE
    ding2007_core
)

set_target_properties(test_timestep_control PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_timestep_control COMMAND test_timestep_control)

add_executable(test_vtk_output
  tests/test_vtk_output.cpp
)

target_link_libraries(test_vtk_output
  PRIVATE
    ding2007_core
)

set_target_properties(test_vtk_output PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_vtk_output COMMAND test_vtk_output)

add_executable(test_restart
  tests/test_restart.cpp
)

target_link_libraries(test_restart
  PRIVATE
    ding2007_core
)

set_target_properties(test_restart PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_restart COMMAND test_restart)

add_executable(test_grid
  tests/test_grid.cpp
)

target_link_libraries(test_grid
  PRIVATE
    ding2007_core
)

set_target_properties(test_grid PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_grid COMMAND test_grid)

add_executable(test_boundary
  tests/test_boundary.cpp
)

target_link_libraries(test_boundary
  PRIVATE
    ding2007_core
)

set_target_properties(test_boundary PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_boundary COMMAND test_boundary)

add_executable(test_operators
  tests/test_operators.cpp
)

target_link_libraries(test_operators
  PRIVATE
    ding2007_core
)

set_target_properties(test_operators PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_operators COMMAND test_operators)

add_executable(test_weno5
  tests/test_weno5.cpp
)

target_link_libraries(test_weno5
  PRIVATE
    ding2007_core
)

set_target_properties(test_weno5 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_weno5 COMMAND test_weno5)

add_executable(test_phase_flux
  tests/test_phase_flux.cpp
)

target_link_libraries(test_phase_flux
  PRIVATE
    ding2007_core
)

set_target_properties(test_phase_flux PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_phase_flux COMMAND test_phase_flux)

add_executable(test_profile_preservation
  tests/test_profile_preservation.cpp
)

target_link_libraries(test_profile_preservation
  PRIVATE
    ding2007_core
)

set_target_properties(test_profile_preservation PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_profile_preservation COMMAND test_profile_preservation)

add_executable(test_variable_poisson
  tests/test_variable_poisson.cpp
)

target_link_libraries(test_variable_poisson
  PRIVATE
    ding2007_core
)

set_target_properties(test_variable_poisson PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_variable_poisson COMMAND test_variable_poisson)

add_executable(test_material_properties
  tests/test_material_properties.cpp
)

target_link_libraries(test_material_properties
  PRIVATE
    ding2007_core
)

set_target_properties(test_material_properties PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_material_properties COMMAND test_material_properties)

add_executable(test_projection
  tests/test_projection.cpp
)

target_link_libraries(test_projection
  PRIVATE
    ding2007_core
)

set_target_properties(test_projection PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_projection COMMAND test_projection)

add_executable(test_surface_tension
  tests/test_surface_tension.cpp
)

target_link_libraries(test_surface_tension
  PRIVATE
    ding2007_core
)

set_target_properties(test_surface_tension PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_surface_tension COMMAND test_surface_tension)

add_executable(test_momentum_predictor
  tests/test_momentum_predictor.cpp
)

target_link_libraries(test_momentum_predictor
  PRIVATE
    ding2007_core
)

set_target_properties(test_momentum_predictor PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_momentum_predictor COMMAND test_momentum_predictor)

add_executable(test_stokes_projection_step
  tests/test_stokes_projection_step.cpp
)

target_link_libraries(test_stokes_projection_step
  PRIVATE
    ding2007_core
)

set_target_properties(test_stokes_projection_step PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_stokes_projection_step COMMAND test_stokes_projection_step)

add_executable(test_momentum_convection
  tests/test_momentum_convection.cpp
)

target_link_libraries(test_momentum_convection
  PRIVATE
    ding2007_core
)

set_target_properties(test_momentum_convection PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_momentum_convection COMMAND test_momentum_convection)

add_executable(test_full_momentum_predictor
  tests/test_full_momentum_predictor.cpp
)

target_link_libraries(test_full_momentum_predictor
  PRIVATE
    ding2007_core
)

set_target_properties(test_full_momentum_predictor PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_full_momentum_predictor COMMAND test_full_momentum_predictor)

add_executable(test_chns_timestep
  tests/test_chns_timestep.cpp
)

target_link_libraries(test_chns_timestep
  PRIVATE
    ding2007_core
)

set_target_properties(test_chns_timestep PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_chns_timestep COMMAND test_chns_timestep)

add_executable(test_ch_residual
  tests/test_ch_residual.cpp
)

target_link_libraries(test_ch_residual
  PRIVATE
    ding2007_core
)

set_target_properties(test_ch_residual PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_ch_residual COMMAND test_ch_residual)

add_executable(test_ch_solver
  tests/test_ch_solver.cpp
)

target_link_libraries(test_ch_solver
  PRIVATE
    ding2007_core
)

set_target_properties(test_ch_solver PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
  BUILD_RPATH "${PETSC_LIBRARY_DIRS}"
)

add_test(NAME test_ch_solver COMMAND test_ch_solver)
