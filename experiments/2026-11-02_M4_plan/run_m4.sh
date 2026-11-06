#!/bin/bash
# M4 (docs/MERGE_KOKKOS_PLAN.md §3.3): MOLINK IR describes the MOLINKForce backend tasks, the MOLINK
# scheduler emits a single-stream order, and the plugin executes it. Builds plugin + tests, generates the
# plans with `molink plan plugin`, runs test_m4_plan_cuda, and reruns the M3 tests as regression.
# Each invocation writes fresh results under runs/<stamp>/ and builds under build/m4-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${M4_GPU:-0}"
JOBS="${M4_JOBS:-4}"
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
B="$SNAP/build/m4-$STAMP"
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

# 3. Reference (host) regression: MOLINKForce.{h,cpp} and the Reference kernel changed
cmake -S "$SNAP" -B "$B/host" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_HOST_DIR="$SNAP/third_party/kokkos-install-host" > "$OUT/host_configure.log" 2>&1
cmake --build "$B/host" --parallel "$JOBS" --target test_kokkos_force test_plugin_load > "$OUT/host_build.log" 2>&1

# 4. Plans: backend task declarations -> MOLINK IR -> legality + single-stream scheduler -> order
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
run_test "$B/host" test_kokkos_force
run_test "$B/host" test_plugin_load
check_gpu_idle
GPU_UUID="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$OUT/plans"
run_test "$B/cuda" test_m4_plan_cuda
run_test "$B/cuda" test_tool_s_cuda
run_test "$B/cuda" test_kokkos_force_cuda

# 5. Regression comparisons against M3 (full text incl. error values)
M3="$ROOT/experiments/2026-11-01_M3_tool_s/runs/20261101T055334"
{
  for t in test_tool_s_cuda test_kokkos_force_cuda test_kokkos_force test_plugin_load; do
    n="$(diff <(grep -v '^test exit' "$M3/$t.txt") <(grep -v '^test exit' "$OUT/$t.txt") | grep -c '^<' || true)"
    echo "$t vs M3: $n differing lines"
  done
  for t in test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda test_kokkos_force test_plugin_load; do
    echo "$t: $(grep -c '\[PASS\]' "$OUT/$t.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$t.txt" || true) FAIL, $(tail -1 "$OUT/$t.txt")"
  done
  grep -h 'plan OK\|scheduler time' "$OUT"/plans/*.plan.log
  grep '\[INFO\]' "$OUT/test_m4_plan_cuda.txt" || true
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
