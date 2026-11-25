#!/bin/bash
# 任务 7:对 OpenMM 8.6.1(openmm_8.6_dev,只读)编 MOLINKForce 插件 + Python 包装,源码不改。181 只用 CPU,-j8。
# 8.6 环境里没有 nvcc / conda 编译器 / CUDA 头文件:编译器、Kokkos(sm_75)、CUDA 头文件与 libcuda stub 用 openmm_dev 的(只读)。
set -euo pipefail
ROOT=/home/ruigengji/molink
SNAP=$ROOT/projects/openmm-kokkos
E86=/home/ruigengji/miniforge3/envs/openmm_8.6_dev
DEV=/home/ruigengji/miniforge3/envs/openmm_dev
STAMP="$(date +%Y%m%dT%H%M%S)"
B="$SNAP/build/mb86-$STAMP"
LOG="$ROOT/experiments/2026-11-25_jaxmlp_base/build_mb86_$STAMP"; mkdir -p "$LOG"
set +u; source "$SNAP/env.sh"; set -u
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$DEV/bin/x86_64-conda-linux-gnu-c++" -DOPENMM_DIR="$E86" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_PYTHON=ON \
    -DCUDA_INCLUDE_DIR="$DEV/targets/x86_64-linux/include" -DCUDA_DRIVER_LIBRARY="$DEV/targets/x86_64-linux/lib/stubs/libcuda.so" \
    -DMOLINK_PYTHON_INCLUDE="$E86/include/python3.14" \
    -DMOLINK_NUMPY_INCLUDE="$E86/lib/python3.14/site-packages/numpy/_core/include" \
    -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so" > "$LOG/configure.log" 2>&1
cmake --build "$B/cuda" --parallel 8 --target OpenMMMOLINKCuda _molinkforce > "$LOG/build.log" 2>&1
echo "built $B"
