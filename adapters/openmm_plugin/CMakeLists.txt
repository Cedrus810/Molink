# Retired OpenMM MOLINK skeleton. Active implementation: projects/openmm-kokkos.
# Original build definitions below are retained only for historical reference.
cmake_minimum_required(VERSION 3.18)
message(FATAL_ERROR
    "This MOLINKForce skeleton is retired. Build projects/openmm-kokkos instead "
    "(see docs/MERGE_KOKKOS_PLAN.md and experiments/2026-10-30_M2_validation/README.md). "
    "Do not build or install this incompatible same-name Force alongside that implementation.")
project(openmm_molink LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_POSITION_INDEPENDENT_CODE ON)

find_package(OpenMM REQUIRED HINTS ${OPENMM_DIR} $ENV{OPENMM_DIR})

add_library(molinkplugin SHARED
    openmm/MOLINKForce.cpp
    # TODO(Phase 1): split Force/ForceImpl into separate files, add
    # ReferenceKernels.cpp and platforms/cuda/CudaMOLINKKernels.cpp.
)
target_include_directories(molinkplugin PRIVATE
    ${OpenMM_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../sdk/include)
target_link_libraries(molinkplugin PRIVATE OpenMM)

install(TARGETS molinkplugin LIBRARY DESTINATION lib/plugins)
install(FILES openmm/MOLINKForce.h openmm/MOLINKForceImpl.h DESTINATION include)
