# KERNELCRAFT V0 CUDA 后端(批次 3;01 A-3 离线预编译、A-7 架构可配置)。
#
# 一个架构一份 .so(用户 2026-11-13:"75 一直编译到120 （一人一份）"):
#   cmake -S compiler/kernelcraft -B build/kernelcraft/sm_75 \
#         -DCMAKE_CUDA_ARCHITECTURES=75-real -DKC_ARCH=75
# 一键四架构:compiler/kernelcraft/tools/build_cuda.sh
# 产物只落 build/(D-1 零安装);不开 fast-math(RFC §20)。
cmake_minimum_required(VERSION 3.24)
project(kernelcraft_v0 LANGUAGES CXX CUDA)

if(NOT DEFINED KC_ARCH)
  message(FATAL_ERROR "须指定 -DKC_ARCH=<75|86|89|120> 与 -DCMAKE_CUDA_ARCHITECTURES=<arch>-real")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

add_library(kernelcraft_v0 SHARED
  backends/cuda/kernels/kc_runtime.cu
  backends/cuda/kernels/forces.cu
  backends/cuda/kernels/cv.cu
  backends/cuda/kernels/rmsd.cu
  backends/cuda/kernels/table_bias.cu
  backends/cuda/kernels/vv.cu
  backends/cuda/kernels/executor.cu
  backends/cuda/kernels/templates.cu
)
set_target_properties(kernelcraft_v0 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(kernelcraft_v0 PRIVATE KC_ARCH=${KC_ARCH})
target_compile_options(kernelcraft_v0 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
