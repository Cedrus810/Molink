#!/bin/bash
# Example C ABI modules (abi_probe, tool_s CUDA) rebuilt after adding 120 to their CUDA_ARCHITECTURES
# (user 2026-11-05: "可以 120 就是 5090的啊"). Output next to the sm_120 plugin build, so a fulda run can use
# build/arch-sm120-<TAG>/{cuda,abi_probe,tool_s} together. The shared $ROOT/build/tool_s is NOT overwritten.
# Same cmake options as run_loader.sh (abi_probe) and $ROOT/build/tool_s/CMakeCache.txt (tool_s). Build only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
TAG="${MA_TAG:-20261104}"
B="$SNAP/build/arch-sm120-$TAG"
JOBS="${MA_JOBS:-16}"
LOG="$HERE/logs/modules"; mkdir -p "$LOG"
log() { echo "[$(date -Is)] $*"; }
set +u; source "$SNAP/env.sh"; set -u
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
log "start on $(hostname); build=$B"
cmake -S "$ROOT/sdk/examples/abi_probe" -B "$B/abi_probe" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$LOG/probe_configure.log" 2>&1
cmake --build "$B/abi_probe" --parallel "$JOBS" > "$LOG/probe_build.log" 2>&1
log "abi_probe built"
cmake -S "$ROOT/sdk/examples/tool_s" -B "$B/tool_s" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DMOLINK_WITH_CUDA=ON \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$LOG/tools_configure.log" 2>&1
cmake --build "$B/tool_s" --parallel "$JOBS" > "$LOG/tools_build.log" 2>&1
log "tool_s built"
for so in "$B/abi_probe/libmolink_abi_probe_cuda.so" "$B/tool_s/libmolink_tool_s_cuda.so"; do
    echo "== $so"
    "$OPENMM_DIR/bin/cuobjdump" --list-elf "$so" 2>&1 | sed 's/^/elf: /' || true
    "$OPENMM_DIR/bin/cuobjdump" --list-ptx "$so" 2>&1 | sed 's/^/ptx: /' || true
done
log "done"
