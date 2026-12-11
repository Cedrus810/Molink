#!/bin/bash
# KERNELCRAFT ABI 14(三斜盒 + 设备守卫回读)构建:配置同 abi13(experiments/2026-12-08_kc_torsion_cse)
set -euo pipefail
cd /home/ruigengji/molink
E=experiments/2026-12-09_kc_host_boundary
for a in 75 86 120; do
  cmake -S compiler/kernelcraft -B build/kernelcraft-abi14/sm_$a -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DKC_ARCH=$a -DCMAKE_CUDA_ARCHITECTURES=$a-real > $E/build_kc_sm$a.log 2>&1
  cmake --build build/kernelcraft-abi14/sm_$a -j 8 >> $E/build_kc_sm$a.log 2>&1
done
OD=/home/ruigengji/miniforge3/envs/openmm_dev
CONDA_PREFIX=$OD cmake -S compiler/kernelcraft/molink_module -B build/kc_module-abi14 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$OD/bin/nvcc -DCMAKE_CXX_COMPILER=$OD/bin/x86_64-conda-linux-gnu-c++ \
  -DCMAKE_CUDA_HOST_COMPILER=$OD/bin/x86_64-conda-linux-gnu-c++ > $E/build_module.log 2>&1
CONDA_PREFIX=$OD cmake --build build/kc_module-abi14 -j 8 >> $E/build_module.log 2>&1
echo done
