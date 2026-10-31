#!/bin/bash
# M3 (docs/MERGE_KOKKOS_PLAN.md §3.2): build the Tool S CUDA module and the MOLINKForce plugin,
# run test_tool_s_cuda, and rerun the M2 tests (CUDA + Reference) as regression.
# Each invocation writes fresh results under runs/<stamp>/ and builds under build/m3-<stamp>/.
# Kokkos comes from the molink copy (projects/openmm-kokkos/third_party). No installs, no shim.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${M3_GPU:-0}"
JOBS="${M3_JOBS:-4}"
[[ "${LD_PRELOAD:-}" != *primary_ctx_shim* ]] || { echo "ABORT: run without the primary-context shim" >&2; exit 1; }
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]] || { echo "ABORT: GPU $GPU is busy" >&2; return 1; }
}
check_gpu_idle

set +u
source "$SNAP/env.sh"          # activates openmm_dev; activation hooks reference unset variables
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
B="$SNAP/build/m3-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "tool_s_build=$TOOLS_BUILD"; echo "jobs=$JOBS"; nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

# 1. Tool S CUDA module (sdk/examples/tool_s)
cmake -S "$ROOT/sdk/examples/tool_s" -B "$TOOLS_BUILD" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DMOLINK_WITH_CUDA=ON -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/tool_s_configure.log" 2>&1
cmake --build "$TOOLS_BUILD" --parallel "$JOBS" > "$OUT/tool_s_build.log" 2>&1
ldd "$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/tool_s_ldd.txt"

# 2. MOLINKForce CUDA plugin + tests
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target test_tool_s_cuda test_kokkos_force_cuda > "$OUT/cuda_build.log" 2>&1

# 3. Reference (host) regression: MOLINKForce.{h,cpp} changed
cmake -S "$SNAP" -B "$B/host" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_HOST_DIR="$SNAP/third_party/kokkos-install-host" > "$OUT/host_configure.log" 2>&1
cmake --build "$B/host" --parallel "$JOBS" --target test_kokkos_force test_plugin_load > "$OUT/host_build.log" 2>&1

run_test() {  # dir name
    local rc=0
    (cd "$1" && "./$2") > "$OUT/$2.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$2.txt"
}
run_test "$B/host" test_kokkos_force
run_test "$B/host" test_plugin_load
check_gpu_idle
GPU_UUID="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
run_test "$B/cuda" test_tool_s_cuda
run_test "$B/cuda" test_kokkos_force_cuda

# 4. Regression comparisons (full text incl. error values; M2 logs already use MOLINK names)
M2="$ROOT/experiments/2026-10-30_M2_validation/runs"
{
  for pair in "cuda.SVf6gjaF/test_kokkos_force_cuda" "host.UJ1UWrQE/test_kokkos_force" "host.UJ1UWrQE/test_plugin_load"; do
    name="$(basename "$pair")"
    n="$(diff <(grep -v '^test exit' "$M2/$pair.txt") <(grep -v '^test exit' "$OUT/$name.txt") | grep -c '^<' || true)"
    echo "$name vs M2: $n differing lines"
  done
  for t in test_tool_s_cuda test_kokkos_force_cuda test_kokkos_force test_plugin_load; do
    echo "$t: $(grep -c '\[PASS\]' "$OUT/$t.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$t.txt" || true) FAIL, $(tail -1 "$OUT/$t.txt")"
  done
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
