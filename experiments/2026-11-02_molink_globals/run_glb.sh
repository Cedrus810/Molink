#!/bin/bash
# MOLINKForce global parameters (kokkos.restraint slot "scale"), smoke: build, new test, regressions.
# Regressions are compared full-text with the restraint run that passed just before (runs/20261102T153619):
# with no global parameter bound the restraint must be bitwise unchanged. No benchmark.
# GPU checks wait for an idle GPU (up to 30 min). Fresh runs/<stamp>/ and build/glb-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${GLB_GPU:-0}"
JOBS="${GLB_JOBS:-8}"
PREV="$ROOT/experiments/2026-11-02_restraint_openmm_ctx/runs/20261102T153619"   # all tests, previous run
[[ "${LD_PRELOAD:-}" != *primary_ctx_shim* ]] || { echo "ABORT: run without the primary-context shim" >&2; exit 1; }
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]]
}
wait_gpu_idle() {
    local i
    for i in $(seq 1 60); do check_gpu_idle && return 0; sleep 30; done
    echo "ABORT: GPU $GPU busy for 30 min" >&2; return 1
}
set +u
source "$SNAP/env.sh"
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
B="$SNAP/build/glb-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"   # Tool S module unchanged; reuse the existing build
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "prev=$PREV"; nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target test_molink_globals_cuda test_m4_plan_cuda test_tool_s_cuda \
    test_kokkos_force_cuda > "$OUT/cuda_build.log" 2>&1
cmake -S "$SNAP" -B "$B/host" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_HOST_DIR="$SNAP/third_party/kokkos-install-host" > "$OUT/host_configure.log" 2>&1
cmake --build "$B/host" --parallel "$JOBS" --target test_kokkos_force test_plugin_load > "$OUT/host_build.log" 2>&1

run_test() {  # dir name outfile [args]
    local rc=0 d="$1" t="$2" o="$3"; shift 3
    (cd "$d" && OPENMM_KOKKOS_PLUGIN_DIR="$d/plugins" "./$t" "$@") > "$OUT/$o.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$o.txt"
}
run_test "$B/host" test_kokkos_force test_kokkos_force
run_test "$B/host" test_plugin_load test_plugin_load
wait_gpu_idle
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$PREV/plans"   # task declarations unchanged; reuse the plans of the previous run
run_test "$B/cuda" test_molink_globals_cuda test_molink_globals_cuda
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_native
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_kokkos kokkos
run_test "$B/cuda" test_tool_s_cuda test_tool_s_cuda
run_test "$B/cuda" test_m4_plan_cuda test_m4_plan_cuda

{
  cmp() {  # label prev new
    local n
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$2") <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$3") | grep -c '^[<>]' || true)"
    echo "$1: $n differing lines (timing / path lines excluded)"
  }
  for f in test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    cmp "$f vs prev" "$PREV/$f.txt" "$OUT/$f.txt"
  done
  for f in test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    echo "$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt")"
  done
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
