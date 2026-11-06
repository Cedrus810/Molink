#!/bin/bash
# Tool S zero-copy check (M3 leftover, docs/MERGE_KOKKOS_PLAN.md §3.2): nsys GPU copy counts on DHFR mixed,
# base vs + MOLINKForce("abi.tool_s"), same protocol as P1-4 (projects/openmm-kokkos/results/P1-4/CONCLUSIONS.md §2):
# 100 warm-up + 500 timed steps. A per-step copy on the force path would add >= 600 copies.
# Each invocation writes fresh results under runs/<stamp>/ and builds under build/nsys-<stamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SNAP="$ROOT/projects/openmm-kokkos"
GPU="${NSYS_GPU:-0}"
JOBS="${NSYS_JOBS:-4}"
[[ "${LD_PRELOAD:-}" != *primary_ctx_shim* ]] || { echo "ABORT: run without the primary-context shim" >&2; exit 1; }
check_gpu_idle() {
    local processes utilization
    processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)"
    utilization="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
    [[ -z "${processes//[[:space:]]/}" && "${utilization//[[:space:]]/}" == 0 ]] || { echo "ABORT: GPU $GPU is busy" >&2; return 1; }
}
check_gpu_idle
set +u
source "$SNAP/env.sh"
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OPENMM_PLUGIN_DIR="$OPENMM_DIR/lib/plugins"
COMPILER="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="$HERE/runs/$STAMP"; mkdir -p "$OUT"
B="$SNAP/build/nsys-$STAMP"
TOOLS_BUILD="$ROOT/build/tool_s"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; echo "build=$B"; nsys --version; nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version --format=csv,noheader; } > "$OUT/run.txt"

cmake -S "$ROOT/sdk/examples/tool_s" -B "$TOOLS_BUILD" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DMOLINK_WITH_CUDA=ON -DCMAKE_CXX_COMPILER="$COMPILER" -DCMAKE_CUDA_HOST_COMPILER="$COMPILER" \
    -DCMAKE_CUDA_COMPILER="$OPENMM_DIR/bin/nvcc" > "$OUT/tool_s_configure.log" 2>&1
cmake --build "$TOOLS_BUILD" --parallel "$JOBS" > "$OUT/tool_s_build.log" 2>&1
cmake -S "$SNAP/cuda-plugin" -B "$B/cuda" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$COMPILER" -DOPENMM_DIR="$OPENMM_DIR" \
    -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" \
    -DMOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so" > "$OUT/cuda_configure.log" 2>&1
cmake --build "$B/cuda" --parallel "$JOBS" --target bench_kokkos_force > "$OUT/cuda_build.log" 2>&1

check_gpu_idle
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_TOOL_S_CUDA_LIB="$TOOLS_BUILD/libmolink_tool_s_cuda.so"
cd "$SNAP"
for variant in base tool_s; do
    nsys profile --trace=cuda --force-overwrite=true -o "$OUT/dhfr_mixed_${variant}" \
        "$B/cuda/bench_kokkos_force" benchmarks/systems/dhfr_explicit mixed "$variant" 500 1 100 > "$OUT/dhfr_mixed_${variant}.log" 2>&1
    nsys stats --report cuda_gpu_mem_size_sum,cuda_gpu_kern_sum --format csv \
        "$OUT/dhfr_mixed_${variant}.nsys-rep" > "$OUT/dhfr_mixed_${variant}_stats.csv" 2>&1
done
{
  for variant in base tool_s; do
    echo "== $variant"; grep '^BENCH' "$OUT/dhfr_mixed_${variant}.log" || true
    grep 'CUDA mem' "$OUT/dhfr_mixed_${variant}_stats.csv" || true
    grep -i 'tool_s\|harmonic\|reduce_energy' "$OUT/dhfr_mixed_${variant}_stats.csv" | cut -c1-200 || true
  done
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
