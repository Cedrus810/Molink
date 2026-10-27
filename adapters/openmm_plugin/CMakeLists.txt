# OpenMM MOLINK plugin (Tier 0) — SKELETON.
# Build on a machine with OpenMM installed:
#   cmake -DOPENMM_DIR=/path/to/openmm -DCMAKE_INSTALL_PREFIX=$OPENMM_DIR ..
cmake_minimum_required(VERSION 3.18)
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
