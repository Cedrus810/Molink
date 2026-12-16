# dataflow_probe example module (docs/MODULE_DATAFLOW_DESIGN.md §5): acceptance module of shared buffers between modules of
# MOLINKForce("abi.module") (P3.1 / P3.2); CUDA only, built on GPU nodes.
cmake_minimum_required(VERSION 3.18)
project(dataflow_probe_molink CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(molink_dataflow_probe_cuda SHARED dataflow_probe_cuda.cu)
target_include_directories(molink_dataflow_probe_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
# Shared cudart so the module and the MOLINKForce plugin load the same libcudart (openmm_dev's 12.9), as Tool S.
set_target_properties(molink_dataflow_probe_cuda PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_STANDARD 17
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(molink_dataflow_probe_cuda PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
