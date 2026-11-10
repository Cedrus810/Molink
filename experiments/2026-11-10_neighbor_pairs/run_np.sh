#!/bin/bash
# Smoke of the neighbor list for abi.module (docs/NEIGHBOR_LIST_DESIGN.md §3 steps 1-3; user 2026-11-10 "可以开工"):
# build abi_probe (pair term) and the plugin (sm_75, as run_loader.sh), then
#   test_neighbor_pairs_cuda        neighbor list vs brute force inside the probe, bitwise
#   test_abi_module_cuda            regression (compared by PASS / FAIL with experiments/2026-11-03_abi_module_loader/runs/20261104T163859)
#   test_molink_serialization_cuda  regression
#   smoke_molinkforce.py            regression (SWIG wrapper rebuilt)
# GPU checks wait for an idle GPU (up to 30 min). Not resumable (short). Fresh runs/<stamp>/ and build/np-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${NP_GPU:-0}"
JOBS="${NP_JOBS:-16}"
PREV="$ROOT/experiments/2026-11-03_abi_module_loader/runs/20261104T163859"
ESMOD=/home/ruigengji/openmm-ES/experiments/2026-11-03_molink_abi_align/libost_torsion_umbrella.so
DHFR="$SNAP/benchmarks/systems/dhfr_explicit"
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
set +u; source "$SNAP/env.sh"; set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
B="$SNAP/build/np-$STAMP"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; echo "build=$B"; echo "prev=$PREV";
  nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$ROOT/sdk/examples/abi_probe" -B "$B/abi_probe" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/probe_configure.log" 2>&1
cmake --build "$B/abi_probe" --parallel "$JOBS" > "$OUT/probe_build.log" 2>&1
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_PYTHON=ON \
    -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target _molinkforce test_neighbor_pairs_cuda test_abi_module_cuda \
    test_molink_serialization_cuda > "$OUT/cuda_build.log" 2>&1
echo "[$(date -Is)] built" >> "$OUT/run.txt"

run_test() {  # name outfile [args]
    local rc=0 t="$1" o="$2"; shift 2
    (cd "$B/cuda" && OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" "./$t" "$@") > "$OUT/$o.txt" 2>&1 || rc=$?
    printf 'test exit=%s\n' "$rc" >> "$OUT/$o.txt"
}
wait_gpu_idle
echo "[$(date -Is)] gpu idle, testing" >> "$OUT/run.txt"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export MOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so"
export MOLINK_ABI_MODULE_LIB="$ESMOD"
export MOLINK_ABI_PROBE_LIB="$B/abi_probe/libmolink_abi_probe_cuda.so"
run_test test_neighbor_pairs_cuda test_neighbor_pairs_cuda
run_test test_abi_module_cuda test_abi_module_cuda
run_test test_molink_serialization_cuda test_molink_serialization_cuda
rc=0
(cd "$B/cuda" && PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" \
    python "$SNAP/python/smoke_molinkforce.py" "$DHFR") > "$OUT/smoke_molinkforce.txt" 2>&1 || rc=$?
printf 'test exit=%s\n' "$rc" >> "$OUT/smoke_molinkforce.txt"
{
  for f in test_neighbor_pairs_cuda test_abi_module_cuda test_molink_serialization_cuda smoke_molinkforce; do
    line="$f: $(grep -c '\[PASS\]' "$OUT/$f.txt") PASS, $(grep -c '\[FAIL\]' "$OUT/$f.txt" || true) FAIL, $(tail -n 1 "$OUT/$f.txt")"
    if [[ -f "$PREV/$f.txt" ]]; then
      line="$line | prev: $(grep -c '\[PASS\]' "$PREV/$f.txt") PASS, $(grep -c '\[FAIL\]' "$PREV/$f.txt" || true) FAIL"
    fi
    echo "$line"
  done
} > "$OUT/summary.txt"
echo "[$(date -Is)] done" >> "$OUT/run.txt"
