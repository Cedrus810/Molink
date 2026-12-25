# buffer_stats module (docs/DESIGN_2026-12-23_BUFFER_STATS.md): statistics of a shared buffer, accumulated on the GPU; CUDA only.
cmake_minimum_required(VERSION 3.18)
project(buffer_stats_molink CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(molink_buffer_stats SHARED buffer_stats.cu)
target_include_directories(molink_buffer_stats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
# Shared cudart, as edge_builder: the module and the MOLINKForce plugin load the same libcudart.
set_target_properties(molink_buffer_stats PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_STANDARD 17
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(molink_buffer_stats PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
