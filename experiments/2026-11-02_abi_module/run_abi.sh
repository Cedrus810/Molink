#!/bin/bash
# Experiment (docs/MERGE_KOKKOS_PLAN.md §3.9): openmm-ES's φ/ψ umbrella C ABI module run end-to-end through
# MOLINKForce("abi.module") in OpenMM's own context. Build, regressions (full-text vs the globals run), the experiment
# program (parity vs CustomTorsionForce, mid-run parameter change), DHFR mixed per-step cost base / ctf / abi_module
# (5 alternating rounds). Reports numbers only. GPU checks wait for an idle GPU (up to 30 min).
# The module .so is used in place from the openmm-ES experiment directory (read-only, dlopen).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${ABI_GPU:-0}"
JOBS="${ABI_JOBS:-8}"
PREV="$ROOT/experiments/2026-11-02_molink_globals/runs/20261102T162125"   # all tests, previous run
MODULE="/home/ruigengji/openmm-ES/experiments/2026-11-02_molink_abi_torsion/libost_torsion_umbrella.so"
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
B="$SNAP/build/abi-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "prev=$PREV"; ls -l --time-style=full-iso "$MODULE";
  nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target exp_abi_module_cuda bench_kokkos_force test_molink_globals_cuda \
    test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda > "$OUT/cuda_build.log" 2>&1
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
export MOLINK_ABI_MODULE_LIB="$MODULE"
run_test "$B/cuda" test_molink_globals_cuda test_molink_globals_cuda
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_native
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_kokkos kokkos
run_test "$B/cuda" test_tool_s_cuda test_tool_s_cuda
run_test "$B/cuda" test_m4_plan_cuda test_m4_plan_cuda
run_test "$B/cuda" exp_abi_module_cuda exp_abi_module_cuda "$SNAP/benchmarks/systems/dhfr_explicit"

cd "$SNAP"
bench() {  # label variant
    OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" "$B/cuda/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed "$2" 2000 1 500 \
        2>&1 | grep '^BENCH' | sed "s/^BENCH/BENCH label=$1/" >> "$OUT/bench.txt"
}
for round in 1 2 3 4 5; do
    wait_gpu_idle
    bench base base
    bench ctf ctf
    bench abi_module abi_module
done

{
  cmp() {  # label prev new
    local n
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$2") <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$3") | grep -c '^[<>]' || true)"
    echo "$1: $n differing lines (timing / path lines excluded)"
  }
  for f in test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    cmp "$f vs prev" "$PREV/$f.txt" "$OUT/$f.txt"
  done
  for f in test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    echo "$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt")"
  done
  cat "$OUT/exp_abi_module_cuda.txt"
  python -I - "$OUT/bench.txt" <<'PY'
import re, statistics, sys
rows = {}
for line in open(sys.argv[1]):
    m = re.search(r"label=(\S+).*us_per_step_median=([\d.]+)", line)
    rows.setdefault(m.group(1), []).append(float(m.group(2)))
base = statistics.median(rows["base"])
for k, v in rows.items():
    med = statistics.median(v)
    print(f"{k:12s} us/step median {med:8.2f} (min {min(v):.2f} max {max(v):.2f}, n={len(v)})  extra vs base {med - base:+8.2f}")
PY
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
