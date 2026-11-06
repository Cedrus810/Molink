#!/bin/bash
# Tool S in OpenMM's own context (docs/MERGE_KOKKOS_PLAN.md §3.5): rebuild, regression tests, and the per-step cost
# before / after on DHFR mixed. "before" = the bench binary of experiments/2026-11-02_tool_s_nsys (Kokkos gather /
# scatter in the primary context, event bridge); "after" = this build. before / after / base / cef alternate per round.
# Each invocation writes fresh results under runs/<stamp>/ and builds under build/ctx-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${CTX_GPU:-0}"
JOBS="${CTX_JOBS:-4}"
BEFORE_BUILD="$SNAP/build/nsys-20261102T140743/cuda"
[[ "${LD_PRELOAD:-}" != *primary_ctx_shim* ]] || { echo "ABORT: run without the primary-context shim" >&2; exit 1; }
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]] || { echo "ABORT: GPU $GPU is busy" >&2; return 1; }
}
check_gpu_idle
[[ -x "$BEFORE_BUILD/bench_kokkos_force" ]] || { echo "ABORT: missing $BEFORE_BUILD/bench_kokkos_force" >&2; exit 1; }
set +u
source "$SNAP/env.sh"
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT/plans"
B="$SNAP/build/ctx-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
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

for backend in abi.tool_s kokkos.restraint; do
    "$B/cuda/molink_backend_tasks" "$backend" > "$OUT/plans/$backend.graph.json"
    (cd "$ROOT" && python -m molink.cli plan plugin "$OUT/plans/$backend.graph.json" --out "$OUT/plans/$backend") \
        > "$OUT/plans/$backend.plan.log" 2>&1
    cp "$OUT/plans/$backend/order.txt" "$OUT/plans/$backend.order.txt"
done

check_gpu_idle
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$OUT/plans"
run_test() { local rc=0; (cd "$1" && OPENMM_KOKKOS_PLUGIN_DIR="$1/plugins" "./$2") > "$OUT/$2.txt" 2>&1 || rc=$?; printf 'test exit=%s\n' "$rc" >> "$OUT/$2.txt"; }
run_test "$B/cuda" test_tool_s_cuda
run_test "$B/cuda" test_kokkos_force_cuda
run_test "$B/cuda" test_m4_plan_cuda

# Per-step cost, DHFR mixed: 5 rounds, each round runs base / before / after / cef once (2000 steps, 1 rep, 500 warm-up).
cd "$SNAP"
bench() {  # label build variant
    OPENMM_KOKKOS_PLUGIN_DIR="$2/plugins" "$2/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed "$3" 2000 1 500 \
        2>&1 | grep '^BENCH' | sed "s/^BENCH/BENCH label=$1/" >> "$OUT/bench.txt"
}
for round in 1 2 3 4 5; do
    check_gpu_idle
    bench base "$B/cuda" base
    bench tool_s_before "$BEFORE_BUILD" tool_s
    bench tool_s_after "$B/cuda" tool_s
    bench cef "$B/cuda" cef
done

# nsys of the new path (same protocol as experiments/2026-11-02_tool_s_nsys)
OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" nsys profile --trace=cuda --force-overwrite=true -o "$OUT/dhfr_mixed_tool_s" \
    "$B/cuda/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed tool_s 500 1 100 > "$OUT/dhfr_mixed_tool_s.log" 2>&1
nsys stats --report cuda_gpu_mem_size_sum,cuda_gpu_kern_sum --format csv "$OUT/dhfr_mixed_tool_s.nsys-rep" \
    > "$OUT/dhfr_mixed_tool_s_stats.csv" 2>&1
python -I "$HERE/analyze_ctx.py" "$OUT/dhfr_mixed_tool_s.sqlite" > "$OUT/gaps.txt" 2>&1 || true

PBC="$ROOT/experiments/2026-11-02_tool_s_pbc/runs/20261102T135950"
{
  for t in test_tool_s_cuda test_kokkos_force_cuda test_m4_plan_cuda; do
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir' "$PBC/$t.txt") <(grep -v '^test exit\|\[INFO\]\|order dir' "$OUT/$t.txt") | grep -c '^[<>]' || true)"
    echo "$t vs pbc run (excluding timing / path lines): $n differing lines"
    echo "$t: $(grep -c '\[PASS\]' "$OUT/$t.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$t.txt" || true) FAIL, $(tail -n 1 "$OUT/$t.txt")"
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
    print(f"{k:14s} us/step median {med:8.2f} (min {min(v):.2f} max {max(v):.2f}, n={len(v)})  extra vs base {med - base:+8.2f}")
PY
  cat "$OUT/gaps.txt"
  grep 'CUDA mem' "$OUT/dhfr_mixed_tool_s_stats.csv" || true
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
