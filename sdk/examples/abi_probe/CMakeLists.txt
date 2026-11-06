# abi_probe example module (docs/ABI_MODULE_LOADER_DESIGN.md §4 step 3): acceptance module of the generic loader
# MOLINKForce("abi.module"); CUDA only, built on GPU nodes.
cmake_minimum_required(VERSION 3.18)
project(abi_probe_molink CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(molink_abi_probe_cuda SHARED abi_probe_cuda.cu)
target_include_directories(molink_abi_probe_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
# Shared cudart so the module and the MOLINKForce plugin load the same libcudart (openmm_dev's 12.9), as Tool S.
set_target_properties(molink_abi_probe_cuda PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_STANDARD 17
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(molink_abi_probe_cuda PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
