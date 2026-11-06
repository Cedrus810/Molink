#!/bin/bash
# Tool S periodic support (docs/MERGE_KOKKOS_PLAN.md §3.4): abi.tool_s gathers unwrapped coordinates
# (posq - posCellOffsets*box). Builds plugin + tests and runs the CUDA tests; host code only changed comments.
# Regression: test_kokkos_force_cuda and test_m4_plan_cuda vs the M4 run; test_tool_s_cuda vs M4 (new lines added).
# Each invocation writes fresh results under runs/<stamp>/ and builds under build/pbc-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${PBC_GPU:-0}"
JOBS="${PBC_JOBS:-4}"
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
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT/plans"
B="$SNAP/build/pbc-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "tool_s_build=$TOOLS_BUILD"; echo "jobs=$JOBS"; nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

# 1. Tool S CUDA module (unchanged since M3; rebuilt so the run is self-contained)
cmake -S "$ROOT/sdk/examples/tool_s" -B "$TOOLS_BUILD" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DMOLINK_WITH_CUDA=ON -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/tool_s_configure.log" 2>&1
cmake --build "$TOOLS_BUILD" --parallel "$JOBS" > "$OUT/tool_s_build.log" 2>&1

# 2. MOLINKForce CUDA plugin + tests + task exporter
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" \
    --target molink_backend_tasks test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda > "$OUT/cuda_build.log" 2>&1

# 3. Plans (needed by test_m4_plan_cuda): backend task declarations -> MOLINK IR -> legality + single-stream scheduler -> order
for backend in abi.tool_s kokkos.restraint; do
    "$B/cuda/molink_backend_tasks" "$backend" > "$OUT/plans/$backend.graph.json"
    (cd "$ROOT" && python -m molink.cli plan plugin "$OUT/plans/$backend.graph.json" --out "$OUT/plans/$backend") \
        > "$OUT/plans/$backend.plan.log" 2>&1
    cp "$OUT/plans/$backend/order.txt" "$OUT/plans/$backend.order.txt"
done

run_test() {  # dir name
    local rc=0
    (cd "$1" && "./$2") > "$OUT/$2.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$2.txt"
}
check_gpu_idle
GPU_UUID="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$OUT/plans"
run_test "$B/cuda" test_m4_plan_cuda
run_test "$B/cuda" test_tool_s_cuda
run_test "$B/cuda" test_kokkos_force_cuda

# 4. Regression against the M4 run (full text incl. error values)
M4="$ROOT/experiments/2026-11-02_M4_plan/runs/20261102T125638"
{
  for t in test_tool_s_cuda test_kokkos_force_cuda test_m4_plan_cuda; do
    removed="$(diff <(grep -v '^test exit' "$M4/$t.txt") <(grep -v '^test exit' "$OUT/$t.txt") | grep '^<' || true)"
    echo "$t vs M4: $(printf '%s' "$removed" | grep -c . || true) line(s) of M4 output missing or changed"
    printf '%s
' "$removed" | sed '/^$/d'
  done
  for t in test_tool_s_cuda test_kokkos_force_cuda test_m4_plan_cuda; do
    echo "$t: $(grep -c '\[PASS\]' "$OUT/$t.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$t.txt" || true) FAIL, $(tail -n 1 "$OUT/$t.txt")"
  done
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
