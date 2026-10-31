#!/bin/bash
# M1 (docs/MERGE_KOKKOS_PLAN.md §3): build the openmm-kokkos snapshot inside molink
# against the ORIGINAL project's Kokkos install, then rerun test_kokkos_force_cuda once.
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev          # activate.d hooks reference unset vars: no set -u before this
set -euo pipefail
SNAP=/home/ruigengji/molink/projects/openmm-kokkos
OUT=/home/ruigengji/molink/experiments/2026-10-29_M1_kokkos_snapshot
KOKKOS=/home/ruigengji/openmm_kokkos/third_party/kokkos-install-cuda-sm75
export OPENMM_DIR=$CONDA_PREFIX
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
BUILD=$SNAP/build-k01/cuda-plugin
cmake -S $SNAP/cuda-plugin -B $BUILD -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++ \
  -DOPENMM_DIR=$OPENMM_DIR -DKOKKOS_CUDA_DIR=$KOKKOS > $OUT/configure.log 2>&1
cmake --build $BUILD -j 16 > $OUT/build.log 2>&1
cd $BUILD
CUDA_VISIBLE_DEVICES=0 ./test_kokkos_force_cuda > $OUT/test_kokkos_force_cuda.txt 2>&1
echo "test exit=$?" >> $OUT/test_kokkos_force_cuda.txt
