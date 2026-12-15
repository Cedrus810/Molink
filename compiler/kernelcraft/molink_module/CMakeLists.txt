# libkernelcraft_module.so:KERNELCRAFT 力区域计划的 MOLINK C ABI 模块(abi.module)
# (M-D 第一段第 2 步;docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.2)。
#
# KERNELCRAFT 的 kernel 源码直接编进本模块(不链接 libkernelcraft_v0.so):
# - CUDA runtime 用共享库,与 MOLINKForce 插件装同一份 libcudart(同 sdk/examples/abi_probe;openmm_dev 的 12.9),
#   模块在 OpenMM context 为当前时被调用;
# - 一个 .so 多个架构(75;86;89;120),KC_ARCH = 0(kc_compiled_arch 只用于 libkernelcraft_v0 的架构核对)。
#   cmake -S compiler/kernelcraft/molink_module -B build/kc_module -DCMAKE_CUDA_COMPILER=$OPENMM_DIR/bin/nvcc ...
cmake_minimum_required(VERSION 3.18)
project(kernelcraft_molink_module CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(KC ${CMAKE_CURRENT_SOURCE_DIR}/../backends/cuda/kernels)

add_library(kernelcraft_module SHARED
    kc_molink_module.cu
    ${KC}/kc_runtime.cu ${KC}/forces.cu ${KC}/cv.cu ${KC}/rmsd.cu ${KC}/table_bias.cu ${KC}/vv.cu ${KC}/executor.cu ${KC}/templates.cu)
target_include_directories(kernelcraft_module PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../sdk/include ${KC})
target_compile_definitions(kernelcraft_module PRIVATE KC_ARCH=0)
target_compile_options(kernelcraft_module PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
set_target_properties(kernelcraft_module PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(kernelcraft_module PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
