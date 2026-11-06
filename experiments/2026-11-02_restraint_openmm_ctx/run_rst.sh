#!/bin/bash
# kokkos.restraint native_cuda variant in OpenMM's own context + lazy Kokkos init (docs/MERGE_KOKKOS_PLAN.md §3.6).
# Builds, runs both restraint variants (native_cuda default, kokkos portable) and the other CUDA / Reference tests,
# compares every log with the previous run, then DHFR mixed per-step cost (5 alternating rounds) and nsys.
# GPU checks wait for an idle GPU (up to 30 min) instead of aborting. Fresh runs/<stamp>/ and build/rst-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${RST_GPU:-0}"
JOBS="${RST_JOBS:-4}"
PREV="$ROOT/experiments/2026-11-02_tool_s_openmm_ctx/runs/20261102T151911"   # CUDA tests, previous run
M3="$ROOT/experiments/2026-11-01_M3_tool_s/runs/20261101T055334"             # Reference tests, last run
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
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT/plans"
B="$SNAP/build/rst-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
BEFORE_BUILD="$SNAP/build/ctx-20261102T151911/cuda"   # restraint still Kokkos-bridged there
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; echo "before=$BEFORE_BUILD"; nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$ROOT/sdk/examples/tool_s" -B "$TOOLS_BUILD" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DMOLINK_WITH_CUDA=ON -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/tool_s_configure.log" 2>&1
cmake --build "$TOOLS_BUILD" --parallel "$JOBS" > "$OUT/tool_s_build.log" 2>&1
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target molink_backend_tasks test_m4_plan_cuda test_tool_s_cuda \
    test_kokkos_force_cuda bench_kokkos_force > "$OUT/cuda_build.log" 2>&1
cmake -S "$SNAP" -B "$B/host" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_HOST_DIR="$SNAP/third_party/kokkos-install-host" > "$OUT/host_configure.log" 2>&1
cmake --build "$B/host" --parallel "$JOBS" --target test_kokkos_force test_plugin_load > "$OUT/host_build.log" 2>&1

for backend in abi.tool_s kokkos.restraint; do
    "$B/cuda/molink_backend_tasks" "$backend" > "$OUT/plans/$backend.graph.json"
    (cd "$ROOT" && python -m molink.cli plan plugin "$OUT/plans/$backend.graph.json" --out "$OUT/plans/$backend") \
        > "$OUT/plans/$backend.plan.log" 2>&1
    cp "$OUT/plans/$backend/order.txt" "$OUT/plans/$backend.order.txt"
done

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
export MOLINK_M4_ORDER_DIR="$OUT/plans"
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_native              # default variant
run_test "$B/cuda" test_kokkos_force_cuda test_kokkos_force_cuda_kokkos kokkos       # portable variant
run_test "$B/cuda" test_tool_s_cuda test_tool_s_cuda
run_test "$B/cuda" test_m4_plan_cuda test_m4_plan_cuda

cd "$SNAP"
bench() {  # label build variant
    OPENMM_KOKKOS_PLUGIN_DIR="$2/plugins" "$2/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed "$3" 2000 1 500 \
        2>&1 | grep '^BENCH' | sed "s/^BENCH/BENCH label=$1/" >> "$OUT/bench.txt"
}
for round in 1 2 3 4 5; do
    wait_gpu_idle
    bench base "$B/cuda" base
    bench restraint_before "$BEFORE_BUILD" kokkos
    bench restraint_kokkos_variant "$B/cuda" kokkos_bridged
    bench restraint_native "$B/cuda" kokkos
    bench cef "$B/cuda" cef
    bench tool_s "$B/cuda" tool_s
done
wait_gpu_idle
for v in kokkos tool_s; do
    OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" nsys profile --trace=cuda --force-overwrite=true -o "$OUT/dhfr_mixed_$v" \
        "$B/cuda/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed "$v" 500 1 100 > "$OUT/dhfr_mixed_$v.log" 2>&1
    nsys export --type sqlite --force-overwrite=true -o "$OUT/dhfr_mixed_$v.sqlite" "$OUT/dhfr_mixed_$v.nsys-rep" \
        > "$OUT/dhfr_mixed_$v.export.log" 2>&1 || true
    sqlite3 "$OUT/dhfr_mixed_$v.sqlite" "select contextId, count(*) from CUPTI_ACTIVITY_KIND_KERNEL group by contextId;" \
        > "$OUT/contexts_$v.txt" 2>&1 || true
done

{
  cmp() {  # label prev new
    local n
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$2") <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin' "$3") | grep -c '^[<>]' || true)"
    echo "$1: $n differing lines (timing / path lines excluded)"
  }
  cmp "test_kokkos_force_cuda native vs prev" "$PREV/test_kokkos_force_cuda.txt" "$OUT/test_kokkos_force_cuda_native.txt"
  cmp "test_kokkos_force_cuda kokkos vs prev" "$PREV/test_kokkos_force_cuda.txt" "$OUT/test_kokkos_force_cuda_kokkos.txt"
  cmp "test_tool_s_cuda vs prev" "$PREV/test_tool_s_cuda.txt" "$OUT/test_tool_s_cuda.txt"
  cmp "test_m4_plan_cuda vs prev" "$PREV/test_m4_plan_cuda.txt" "$OUT/test_m4_plan_cuda.txt"
  cmp "test_kokkos_force (Reference) vs M3" "$M3/test_kokkos_force.txt" "$OUT/test_kokkos_force.txt"
  cmp "test_plugin_load (Reference) vs M3" "$M3/test_plugin_load.txt" "$OUT/test_plugin_load.txt"
  for f in test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda test_kokkos_force test_plugin_load; do
    echo "$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt")"
  done
  grep '\[INFO\]' "$OUT/test_m4_plan_cuda.txt" || true
  python -I - "$OUT/bench.txt" <<'PY'
import re, statistics, sys
rows = {}
for line in open(sys.argv[1]):
    m = re.search(r"label=(\S+).*us_per_step_median=([\d.]+)", line)
    rows.setdefault(m.group(1), []).append(float(m.group(2)))
base = statistics.median(rows["base"])
for k, v in rows.items():
    med = statistics.median(v)
    print(f"{k:26s} us/step median {med:8.2f} (min {min(v):.2f} max {max(v):.2f}, n={len(v)})  extra vs base {med - base:+8.2f}")
PY
  for v in kokkos tool_s; do echo "nsys $v kernel contexts (contextId count):"; cat "$OUT/contexts_$v.txt"; done
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
