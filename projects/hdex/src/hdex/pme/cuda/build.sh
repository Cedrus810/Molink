#!/usr/bin/env bash
# Build the Cross-PME module into $1 (default: projects/hdex/build/cross_pme). Uses openmm_dev's nvcc / host compiler,
# links openmm_dev's libcufft.so.11 with the matching header from the conda package cache (read only).
set -eo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$SRC/../../../../build/cross_pme}"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
mkdir -p "$OUT"
export CONDA_PREFIX=$ENV
cmake -S "$SRC" -B "$OUT" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$ENV/bin/nvcc -DCMAKE_CXX_COMPILER=$ENV/bin/x86_64-conda-linux-gnu-c++ \
  -DCMAKE_CUDA_HOST_COMPILER=$ENV/bin/x86_64-conda-linux-gnu-c++ \
  -DCUFFT_INCLUDE=/home/ruigengji/miniforge3/pkgs/libcufft-dev-11.4.1.4-hecca717_1/targets/x86_64-linux/include \
  -DCUFFT_LIBRARY=$ENV/lib/libcufft.so.11 > "$OUT/cmake.log" 2>&1
cmake --build "$OUT" -j 16 > "$OUT/build.log" 2>&1
ls -la "$OUT/libhdex_cross_pme.so"
