#!/bin/bash
# Finish the GPU part of an interrupted run_m4.sh (it aborted on its second GPU idle check):
# reuse that run's build (build/m4-<stamp>) and plans (runs/<stamp>/plans), run the CUDA tests, write summary.
# Usage: run_m4_gpu.sh <stamp>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
STAMP="$1"; GPU="${M4_GPU:-0}"
OUT="$HERE/runs/$STAMP"; B="$SNAP/build/m4-$STAMP"; TOOLS_BUILD="$ROOT/build/tool_s"
[[ -x "$B/cuda/test_m4_plan_cuda" && -f "$OUT/plans/abi.tool_s.order.txt" ]] || { echo "ABORT: no build/plans for $STAMP" >&2; exit 1; }
processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
[[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]] || { echo "ABORT: GPU $GPU is busy" >&2; exit 1; }
set +u; source "$SNAP/env.sh"; set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
export MOLINK_M4_ORDER_DIR="$OUT/plans"
echo "gpu part started $(date -Is)" >> "$OUT/run.txt"
run_test() { local rc=0; (cd "$1" && "./$2") > "$OUT/$2.txt" 2>&1 || rc=$?; printf 'test exit=%s\n' "$rc" >> "$OUT/$2.txt"; }
run_test "$B/cuda" test_m4_plan_cuda
run_test "$B/cuda" test_tool_s_cuda
run_test "$B/cuda" test_kokkos_force_cuda
M3="$ROOT/experiments/2026-11-01_M3_tool_s/runs/20261101T055334"
{
  for t in test_tool_s_cuda test_kokkos_force_cuda test_kokkos_force test_plugin_load; do
    n="$(diff <(grep -v '^test exit' "$M3/$t.txt") <(grep -v '^test exit' "$OUT/$t.txt") | grep -c '^<' || true)"
    echo "$t vs M3: $n differing lines"
  done
  for t in test_m4_plan_cuda test_tool_s_cuda test_kokkos_force_cuda test_kokkos_force test_plugin_load; do
    echo "$t: $(grep -c '\[PASS\]' "$OUT/$t.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$t.txt" || true) FAIL, $(tail -n 1 "$OUT/$t.txt")"
  done
  grep -h 'plan OK\|scheduler time' "$OUT"/plans/*.plan.log
  grep '\[INFO\]' "$OUT/test_m4_plan_cuda.txt" || true
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
