#!/bin/bash
# MOLINK CUDA plugin built against the new Kokkos installs (docs/HANDOFF_2026-11-04.md §4 step 1;
# user 2026-11-04: "把各种设备都给 编了", "是的顺手编。。。").
# Same cmake line as experiments/2026-11-03_abi_module_loader/run_loader.sh, only KOKKOS_CUDA_DIR differs.
# Build only, no tests: 181 has a 2080 Ti (sm_75), it cannot run sm_120 / sm_89 code.
# The abi_probe / tool_s example modules are NOT rebuilt here (their CUDA_ARCHITECTURES are fixed to 75;86;89 in
# their CMakeLists; changing that is a file edit to ask the user about first).
# Usage: build_plugins.sh <arch>   (arch = sm120 | sm89). Resumable: rerunning reuses build/arch-<arch>-<TAG>.
set -euo pipefail
ARCH="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
KK="$SNAP/third_party/kokkos-install-cuda-$ARCH"
TAG="${MA_TAG:-20261104}"
B="$SNAP/build/arch-$ARCH-$TAG"
JOBS="${MA_JOBS:-16}"
LOG="$HERE/logs/$ARCH"; mkdir -p "$LOG"
log() { echo "[$(date -Is)] $*"; }
set +u; source "$SNAP/env.sh"; set -u
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
log "start $ARCH on $(hostname); kokkos=$KK; build=$B; jobs=$JOBS"
grep -h -E 'set\(Kokkos_(DEVICES|ARCH|CXX_STANDARD)' "$KK"/lib*/cmake/Kokkos/KokkosConfigCommon.cmake
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$KK" -DMOLINK_PYTHON=ON \
    -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so" > "$LOG/cuda_configure.log" 2>&1
log "configured"
cmake --build "$B/cuda" --parallel "$JOBS" --target _molinkforce test_abi_module_cuda test_molink_serialization_cuda \
    exp_abi_module_cuda test_molink_globals_cuda test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda \
    > "$LOG/cuda_build.log" 2>&1
log "built"
# which GPU code is embedded in the plugin (expect sm_120 / sm_89 ELF from the Kokkos-compiled sources)
CUOBJ="$OPENMM_DIR/bin/cuobjdump"
if [[ -x "$CUOBJ" ]]; then
    "$CUOBJ" --list-elf "$B/cuda/plugins/libOpenMMMOLINKCuda.so" 2>&1 | sort | uniq -c | sed 's/^/elf: /' || true
    "$CUOBJ" --list-ptx "$B/cuda/plugins/libOpenMMMOLINKCuda.so" 2>&1 | sort | uniq -c | sed 's/^/ptx: /' || true
else
    log "no cuobjdump at $CUOBJ"
fi
ls -l "$B/cuda/plugins/" "$B/cuda/python/" 2>&1 | grep -E '\.so|python' || true
log "done"
