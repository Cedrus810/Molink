#!/bin/bash
# Kokkos 5.2.2 CUDA install for sm_89 (RTX 4090 / Ada 40 series), user 2026-11-04: "是的顺手编。。。".
# Same options as third_party/kokkos-install-cuda-sm75 (KokkosConfigCommon.cmake: devices SERIAL;CUDA, C++20, Release,
# static libraries, defaults otherwise), only the arch differs: Kokkos_ARCH_ADA89 (kokkos_arch.cmake: sm_89).
# Project-local only: source third_party/kokkos-5.2.2 (from the project's tarball), build third_party/kokkos-build-cuda-sm89,
# install third_party/kokkos-install-cuda-sm89. openmm_dev is used (nvcc 12.9, conda g++ 14.3), not modified.
# Resumable: rerun reuses the build directory and only compiles what is missing.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SNAP=/home/ruigengji/molink/projects/openmm-kokkos
SRC="$SNAP/third_party/kokkos-5.2.2"
BLD="$SNAP/third_party/kokkos-build-cuda-sm89"
INST="$SNAP/third_party/kokkos-install-cuda-sm89"
JOBS="${KK_JOBS:-16}"
set +u; source "$SNAP/env.sh"; set -u
export NVCC_WRAPPER_DEFAULT_COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
log() { echo "[$(date -Is)] $*"; }
log "start on $(hostname); nvcc $(nvcc --version | tail -1); host compiler $NVCC_WRAPPER_DEFAULT_COMPILER; jobs $JOBS"
# The source is extracted by the sm_120 build (build_kokkos.sh); wait until it reports the extraction finished,
# so this build never configures from a half-extracted tree.
until grep -q 'extracted source\|configured' "$HERE/console.log"; do sleep 10; done
log "source ready (sm_120 build extracted it)"
cmake -S "$SRC" -B "$BLD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_CXX_COMPILER="$SRC/bin/nvcc_wrapper" -DCMAKE_INSTALL_PREFIX="$INST" \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_ADA89=ON > "$HERE/sm89_configure.log" 2>&1
log "configured"
cmake --build "$BLD" --parallel "$JOBS" > "$HERE/sm89_build.log" 2>&1
log "built"
cmake --install "$BLD" > "$HERE/sm89_install.log" 2>&1
log "installed to $INST"
grep -h -E 'set\(Kokkos_(DEVICES|OPTIONS|ARCH|CXX_STANDARD|CXX_COMPILER_VERSION)' "$INST"/lib*/cmake/Kokkos/KokkosConfigCommon.cmake
log "done"
