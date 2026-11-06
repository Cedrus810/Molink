#!/bin/bash
# fulda (RTX 5090): native sm_120 build vs the sm_75+PTX (JIT) build (docs/HANDOFF_2026-11-04.md §4 step 3).
#   0) wait until NFS answers and the 5090 is idle (fulda NFS can hang; other users run long jobs there);
#   1) the full MOLINKForce test suite from the native build, compared with the JIT run on fulda
#      (experiments/2026-11-04_fulda_5090/runs/20261104T165730) by PASS / FAIL counts; full-text diffs for information;
#   2) performance overview (experiments/2026-11-03_perf_overview/perf_overview.py, same parameters as 11-04),
#      alternating native, JIT, native, JIT so drift between the two builds shows up.
# Not resumable (short; rerun from scratch). Output: runs/<stamp>/ next to this script.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
BN="$SNAP/build/arch-sm120-20261104"           # native: plugin + abi_probe + tool_s with sm_120
BJ="$SNAP/build/ldr-20261104T163859"           # JIT: plugin sm_75 + PTX, abi_probe sm_75
PREV="$ROOT/experiments/2026-11-04_fulda_5090/runs/20261104T165730"
ESMOD=/home/ruigengji/openmm-ES/experiments/2026-11-03_molink_abi_align/libost_torsion_umbrella.so
WAIT_MAX_MIN="${NAT_WAIT_MAX_MIN:-720}"
log() { echo "[$(date -Is)] $*"; }

# 0) NFS probe and idle wait (before anything touches NFS heavily)
for i in $(seq 1 30); do timeout 20 stat "$SNAP/env.sh" > /dev/null && break; log "NFS not answering ($i)"; sleep 60; done
timeout 20 stat "$SNAP/env.sh" > /dev/null || { log "ABORT: NFS"; exit 1; }
gpu_idle() {
    local p u
    p="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    u="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${p//[[:space:]]/}" && "${u//[[:space:]]/}" == 0 ]]
}
for i in $(seq 1 "$WAIT_MAX_MIN"); do gpu_idle && break; (( i % 30 == 1 )) && log "GPU busy, waiting ($i min)"; sleep 60; done
gpu_idle || { log "ABORT: GPU busy for $WAIT_MAX_MIN min"; exit 1; }
log "GPU idle, starting"

STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
set +u; source "$SNAP/env.sh"; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
{ date -Is; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  uptime; echo "native=$BN"; echo "jit=$BJ"; echo "prev=$PREV"; ls -l --time-style=full-iso "$ESMOD"; } > "$OUT/run.txt"

# 1) tests, native build
export MOLINK_TOOL_S_CUDA_LIB="$BN/tool_s/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$ROOT/experiments/2026-11-02_restraint_openmm_ctx/runs/20261102T153619/plans"
export MOLINK_ABI_MODULE_LIB="$ESMOD"
export MOLINK_ABI_PROBE_LIB="$BN/abi_probe/libmolink_abi_probe_cuda.so"
run_test() {  # name outfile [args]
    local rc=0 t="$1" o="$2"; shift 2
    (cd "$BN/cuda" && OPENMM_KOKKOS_PLUGIN_DIR="$BN/cuda/plugins" "./$t" "$@") > "$OUT/$o.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$o.txt"
}
run_test test_abi_module_cuda test_abi_module_cuda
run_test test_molink_serialization_cuda test_molink_serialization_cuda
run_test exp_abi_module_cuda exp_abi_module_cuda "$SNAP/benchmarks/systems/dhfr_explicit"
rc=0
(cd "$BN/cuda" && PYTHONPATH="$BN/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$BN/cuda/plugins" \
    python "$SNAP/python/smoke_molinkforce.py" "$SNAP/benchmarks/systems/dhfr_explicit") > "$OUT/smoke_molinkforce.txt" 2>&1 || rc=$?
printf 'test exit=%s\n' "$rc" >> "$OUT/smoke_molinkforce.txt"
run_test test_molink_globals_cuda test_molink_globals_cuda
run_test test_kokkos_force_cuda test_kokkos_force_cuda_native
run_test test_kokkos_force_cuda test_kokkos_force_cuda_kokkos kokkos
run_test test_tool_s_cuda test_tool_s_cuda
run_test test_m4_plan_cuda test_m4_plan_cuda
{
  for f in test_abi_module_cuda test_molink_serialization_cuda smoke_molinkforce test_molink_globals_cuda test_kokkos_force_cuda_native test_kokkos_force_cuda_kokkos test_tool_s_cuda test_m4_plan_cuda; do
    n="$(diff <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin\|molinkforce from\|failed for' "$PREV/$f.txt") \
              <(grep -v '^test exit\|\[INFO\]\|order dir\|Reference plugin\|molinkforce from\|failed for' "$OUT/$f.txt") | grep -c '^[<>]' || true)"
    echo "$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt") | $n lines differ from JIT run (information)"
  done
  grep '\[INFO\]' "$OUT/exp_abi_module_cuda.txt" || true
} > "$OUT/summary.txt"

# 2) performance, alternating builds
for tag in native1 jit1 native2 jit2; do
    case "$tag" in native*) B="$BN" ;; *) B="$BJ" ;; esac
    mkdir -p "$OUT/perf_$tag"
    log "perf $tag ($B)"
    (export PYTHONPATH="$B/cuda/python:/home/ruigengji/openmm-ES/src" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
         MOLINK_ABI_PROBE_LIB="$B/abi_probe/libmolink_abi_probe_cuda.so"
     python "$ROOT/experiments/2026-11-03_perf_overview/perf_overview.py" --out "$OUT/perf_$tag" --rounds 10 --steps 2000 \
         --warmup 500 --reps 50 > "$OUT/perf_$tag/console.log" 2>&1)
    { echo "== perf $tag"; grep -E 'median|update|DONE' "$OUT/perf_$tag/perf_overview.log"; } >> "$OUT/summary.txt"
done
log "done"
