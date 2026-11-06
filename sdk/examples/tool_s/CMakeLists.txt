# Tool S example module — CPU target compiles on the dev node (no CUDA needed);
# the CUDA target is built on GPU nodes only.
cmake_minimum_required(VERSION 3.18)
project(tool_s_molink CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_POSITION_INDEPENDENT_CODE ON)

add_library(molink_tool_s_cpu SHARED tool_s_cpu.cpp)
target_include_directories(molink_tool_s_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_compile_options(molink_tool_s_cpu PRIVATE -Wall -Wextra)

# The numpy oracle in reference.py is the authoritative physics-gate check
# for now; a C++ validation binary comes with the Phase 1 harness.

if(MOLINK_WITH_CUDA)
    enable_language(CUDA)
    add_library(molink_tool_s_cuda SHARED tool_s_cuda.cu)
    target_include_directories(molink_tool_s_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    # 75 2080 Ti, 86 3090, 89 Ada 40xx, 120 RTX 5090/5080. Shared cudart so the module and the MOLINKForce
    # plugin load the same libcudart (openmm_dev's 12.9) into one process.
    set_target_properties(molink_tool_s_cuda PROPERTIES
        CUDA_ARCHITECTURES "75;86;89;120"
        CUDA_STANDARD 17
        CUDA_RUNTIME_LIBRARY Shared)
    if(DEFINED ENV{CONDA_PREFIX})
        set_target_properties(molink_tool_s_cuda PROPERTIES
            BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
    endif()
endif()
