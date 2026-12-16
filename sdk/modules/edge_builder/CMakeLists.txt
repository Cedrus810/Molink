# edge_builder module (docs/MODULE_DATAFLOW_DESIGN.md §8): shared edge list for several ML modules of one
# MOLINKForce("abi.module") (P4); CUDA only.
cmake_minimum_required(VERSION 3.18)
project(edge_builder_molink CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(molink_edge_builder SHARED edge_builder.cu)
target_include_directories(molink_edge_builder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
# Shared cudart so the module and the MOLINKForce plugin load the same libcudart (openmm_dev's 12.9), as Tool S.
set_target_properties(molink_edge_builder PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_STANDARD 17
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(molink_edge_builder PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
