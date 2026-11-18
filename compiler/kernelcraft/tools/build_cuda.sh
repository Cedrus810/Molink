#!/usr/bin/env bash
# KERNELCRAFT V0 CUDA 后端:一个架构一份 .so → build/kernelcraft/sm_<arch>/libkernelcraft_v0.so
# 用法(仓库根目录):compiler/kernelcraft/tools/build_cuda.sh
#   ARCHS="75 86 89 120"(默认)  NVCC=/opt/cuda/bin/nvcc(默认)  JOBS=8(默认)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SRC="$ROOT/compiler/kernelcraft"
NVCC="${NVCC:-/opt/cuda/bin/nvcc}"
ARCHS="${ARCHS:-75 86 89 120}"
JOBS="${JOBS:-8}"

for a in $ARCHS; do
  B="$ROOT/build/kernelcraft/sm_$a"
  cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$NVCC" \
        -DCMAKE_CUDA_ARCHITECTURES="${a}-real" -DKC_ARCH="$a"
  cmake --build "$B" -j "$JOBS"
  echo "built: $B/libkernelcraft_v0.so"
done
