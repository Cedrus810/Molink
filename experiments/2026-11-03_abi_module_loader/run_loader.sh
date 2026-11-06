#!/bin/bash
# Smoke of the generic C ABI loader (docs/ABI_MODULE_LOADER_DESIGN.md): build the abi_probe module, the plugin with the
# SWIG Python wrapper, then
#   test_abi_module_cuda       abi_probe through MOLINKForce("abi.module"), all six standard buffers
#   exp_abi_module_cuda        openmm-ES φ/ψ module with the new create JSON (compatibility; numbers vs 2026-11-02 run)
#   smoke_molinkforce.py       the same from Python (SWIG)
#   regressions                full-text vs the 2026-11-02 abi_module run
# No benchmark. GPU checks wait for an idle GPU (up to 30 min). Fresh runs/<stamp>/ and build/ldr-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${LDR_GPU:-0}"
JOBS="${LDR_JOBS:-8}"
PREV="${LDR_PREV:-$ROOT/experiments/2026-11-02_abi_module/runs/20261102T191917}"   # comparison run
ESMOD="${LDR_ESMOD:-/home/ruigengji/openmm-ES/experiments/2026-11-02_molink_abi_torsion/libost_torsion_umbrella.so}"
DHFR="$SNAP/benchmarks/systems/dhfr_explicit"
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
B="$SNAP/build/ldr-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "prev=$PREV"; ls -l --time-style=full-iso "$ESMOD";
  nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$ROOT/sdk/examples/abi_probe" -B "$B/abi_probe" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/probe_configure.log" 2>&1
cmake --build "$B/abi_probe" --parallel "$JOBS" > "$OUT/probe_build.log" 2>&1
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_PYTHON=ON \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target _molinkforce test_abi_module_cuda test_molink_serialization_cuda exp_abi_module_cuda \
    test_molink_globals_cuda test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda > "$OUT/cuda_build.log" 2>&1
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
export MOLINK_M4_ORDER_DIR="$ROOT/experiments/2026-11-02_restraint_openmm_ctx/runs/20261102T153619/plans"
export MOLINK_ABI_MODULE_LIB="$ESMOD"
export MOLINK_ABI_PROBE_LIB="$B/abi_probe/libmolink_abi_probe_cuda.so"
run_test "$B/cuda" test_abi_module_cuda test_abi_module_cuda
run_test "$B/cuda" test_molink_serialization_cuda test_molink_serialization_cuda
run_test "$B/cuda" exp_abi_module_cuda exp_abi_module_cuda "$DHFR"
rc=0
(cd "$B/cuda" && PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
    python "$SNAP/python/smoke_molinkforce.py" "$DHFR") > "$OUT/smoke_molinkforce.txt" 2>&1 || rc=$?
printf 'test exit=%s\n' "$rc" >> "$OUT/smoke_molinkforce.txt"
run_test "$B/cuda" test_molink_globals_cuda test_molink_globals_cuda
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_native
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_kokkos kokkos
run_test "$B/cuda" test_tool_s_cuda test_tool_s_cuda
run_test "$B/cuda" test_m4_plan_cuda test_m4_plan_cuda

{
  cmp() {  # label prev new
    local n
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin\|^manifest=\|^config=' "$2") \
              <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin\|^manifest=\|^config=' "$3") | grep -c '^[<>]' || true)"
    echo "$1: $n differing lines (timing / path / config lines excluded)"
  }
  for f in test_abi_module_cuda test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load exp_abi_module_cuda; do
    [[ -f "$PREV/$f.txt" ]] && cmp "$f vs prev" "$PREV/$f.txt" "$OUT/$f.txt"
  done
  echo "exp_abi_module_cuda [INFO] lines vs prev (numbers must match: same plugin path, same inputs):"
  diff <(grep '\[INFO\]' "$PREV/exp_abi_module_cuda.txt") <(grep '\[INFO\]' "$OUT/exp_abi_module_cuda.txt") && echo "  identical"
  for f in test_abi_module_cuda test_molink_serialization_cuda smoke_molinkforce test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    echo "$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt")"
  done
  cat "$OUT/smoke_molinkforce.txt"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
